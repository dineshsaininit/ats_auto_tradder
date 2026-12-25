"""Qlib-style cross-sectional ranking test (walk-forward, past-only training).

   python tests/rank_test.py [horizon=20] [top=5]

Instead of "will this stock go up?" (mostly a bet on the whole market) it asks "which stocks will beat the
others over the next H days?" - the setup Microsoft Qlib uses (Alpha158-style features, LightGBM, Rank IC).
  * features rank-normalised across the 49 stocks each day (robust to price level / volatility regime)
  * label: forward H-day return minus that day's average of all stocks (relative return)
  * expanding walk-forward: retrain every 63 trading days on rows whose outcome was already known (purge = H)
  * metric: daily Rank IC (Spearman of score vs realised relative return), ICIR, and a paper portfolio
    rebalanced every H days into the top-K stocks, ₹3,800 each, delivery charges on every change
  * honest baselines on the same days: hold all stocks equally, 12-1 momentum, low volatility, 1-month reversal
Report: tests/rank_test_report.txt.  Caveat: today's NIFTY 50 members only (survivorship bias flatters long-only)."""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import strategies as stg  # noqa: E402

H = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 5
AMOUNT = 3800.0


def per_stock(sym, bars):
    df = pd.DataFrame(bars, columns=["t", "o", "h", "l", "c", "v"])
    df["date"] = pd.to_datetime(df["t"], unit="s").dt.normalize()
    df = df.drop_duplicates("date").set_index("date")
    o, h, l, c, v = df["o"], df["h"], df["l"], df["c"], df["v"].replace(0, np.nan)
    r1 = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for k in (5, 10, 20, 60, 120, 250):                    # momentum / reversal at several speeds
        f[f"roc{k}"] = c.pct_change(k)
    f["mom12_1"] = c.shift(21) / c.shift(252) - 1          # classic 12-1 momentum
    for k in (5, 20, 60):
        f[f"ma{k}"] = c / c.rolling(k).mean() - 1
        f[f"std{k}"] = r1.rolling(k).std()                 # volatility (low-vol factor)
        f[f"max{k}"] = c / h.rolling(k).max() - 1
        f[f"min{k}"] = c / l.rolling(k).min() - 1
        f[f"vma{k}"] = v / v.rolling(k).mean()
        f[f"corr{k}"] = c.rolling(k).corr(np.log(v))       # price-volume correlation (Alpha158 CORR)
        f[f"rsv{k}"] = (c - l.rolling(k).min()) / (h.rolling(k).max() - l.rolling(k).min() + 1e-12)
    f["kmid"] = (c - o) / o
    f["klen"] = (h - l) / o
    f["kup"] = (h - np.maximum(o, c)) / o
    f["klow"] = (np.minimum(o, c) - l) / o
    f["skew60"] = r1.rolling(60).skew()
    f["turn20"] = (v * c).rolling(20).mean()
    f["fwd"] = c.shift(-H) / o.shift(-1) - 1               # buy next open, hold H days
    f["entry"] = o.shift(-1)
    f["sym"] = sym
    return f


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def main():
    t0 = time.time()
    hist = pickle.loads((ROOT / "data" / "history_1D.pkl").read_bytes())
    raw = pd.concat([per_stock(s, b) for s, b in hist.items()]).dropna(subset=["roc250", "mom12_1"])
    raw = raw[raw.groupby(level=0)["sym"].transform("count") >= 30]       # days with most stocks present
    feats = [c for c in raw.columns if c not in ("fwd", "entry", "sym")]
    X = raw[feats].groupby(level=0).rank(pct=True)                          # cross-sectional rank-normalise
    y_rel = raw["fwd"] - raw.groupby(level=0)["fwd"].transform("mean")
    lab = y_rel.groupby(level=0).rank(pct=True)
    dates = sorted(raw.index.unique())
    pos = {d: i for i, d in enumerate(dates)}
    first = int(len(dates) * 0.35)
    import lightgbm as lgb
    prm = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.6,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, verbose=-1, seed=11)
    score = np.full(len(raw), np.nan)
    for b0 in range(first, len(dates) - H - 1, 63):
        cutoff = dates[b0 - H - 1]
        trm = (raw.index <= cutoff) & raw["fwd"].notna().values
        m = lgb.train(prm, lgb.Dataset(X.values[trm], lab.values[trm]), 300)
        blk = (raw.index >= dates[b0]) & (raw.index < dates[min(len(dates) - 1, b0 + 63)])
        score[blk] = m.predict(X.values[blk])
        print(f"  block from {dates[b0].date()}: trained on {trm.sum()} rows", flush=True)
    keep = ~np.isnan(score) & raw["fwd"].notna().values
    test = raw[keep].copy()
    test["score"] = score[keep]
    test["mom"] = test["mom12_1"]
    test["lowvol"] = -test["std60"]
    test["rev"] = -test["roc20"]
    test["rel"] = test["fwd"] - test.groupby(level=0)["fwd"].transform("mean")

    def ic(col):
        v = test.groupby(level=0).apply(lambda g: spearman(g[col], g["rel"]) if len(g) > 10 else np.nan).dropna()
        return v.mean(), v.mean() / v.std() if v.std() else 0, (v > 0).mean()

    def portfolio(col):
        """Rebalance every H days into the top-K by `col`; charges only on names that change."""
        days = sorted(test.index.unique())[::H]
        held, rets, mkt = set(), [], []
        for d in days:
            g = test.loc[d]
            pick = set(g.sort_values(col, ascending=False)["sym"].head(TOP))
            r = []
            for _, row in g[g["sym"].isin(pick)].iterrows():
                px = float(row["entry"])
                q = max(1, int(AMOUNT / px))
                cost = 0.0
                if row["sym"] not in held:
                    cost += stg.charges("EQ", "DELIVERY", "BUY", q, px) / (q * px)
                    cost += stg.charges("EQ", "DELIVERY", "SELL", q, px * (1 + row["fwd"])) / (q * px)   # its eventual exit
                r.append(float(row["fwd"]) - cost)
            held = pick
            rets.append(np.mean(r))
            mkt.append(float(g["fwd"].mean()))
        rets, mkt = np.array(rets), np.array(mkt)
        yrs = len(rets) * H / 250
        cagr = (np.prod(1 + rets) ** (1 / yrs) - 1) if yrs > 0 else 0
        mcagr = (np.prod(1 + mkt) ** (1 / yrs) - 1) if yrs > 0 else 0
        return cagr, mcagr, (rets > mkt).mean(), len(rets)

    lines = [f"RANK TEST (Qlib-style) - horizon {H} days, top {TOP}, {time.time() - t0:.0f}s",
             f"walk-forward test period {test.index.min().date()} .. {test.index.max().date()}, {test['sym'].nunique()} stocks", "",
             f"{'signal':<26}{'Rank IC':>9}{'ICIR':>7}{'IC>0 days':>11}{'top-K CAGR':>12}{'equal-weight':>14}{'beat mkt':>10}"]
    for name, col in (("LightGBM ranker (model)", "score"), ("12-1 momentum", "mom"), ("low volatility", "lowvol"),
                      ("1-month reversal", "rev")):
        a, b, c = ic(col)
        cg, mc, bt, n = portfolio(col)
        lines.append(f"{name:<26}{a:>9.3f}{b:>7.2f}{100 * c:>10.0f}%{100 * cg:>11.1f}%{100 * mc:>13.1f}%{100 * bt:>9.0f}%")
    lines += ["", "Rank IC: 0 = no skill; Qlib's published LightGBM/Alpha158 benchmark is about 0.04-0.05 (on China A-shares).",
              f"CAGR after delivery charges at ₹{AMOUNT:.0f} per stock, rebalanced every {H} trading days.",
              "Survivorship bias: only today's NIFTY 50 members, so every long-only number here is flattered."]
    text = "\n".join(lines)
    (ROOT / "tests" / f"rank_test_report_{H}d.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
