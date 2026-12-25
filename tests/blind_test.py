"""Blind market test with learning from feedback (walk-forward online learning).

   python tests/blind_test.py [points=40] [horizon_days=5] [seed=1]

How it works - nothing from the future ever leaks in:
  * pick N random dates from the last ~7 years of daily NIFTY 50 data (data/history_1D.pkl),
    then go through them in time order (a later date may never teach an earlier one)
  * at each date T the model is retrained only on rows whose full outcome was known before T
    (feature date + horizon < T: the "purge"), then predicts for every stock: up or down over the next H days
  * the real outcome is revealed, scored, and becomes training data for the next dates
    -> the model learns from every mistake, like a trader reviewing a journal
  * scored against honest baselines: "always up" (markets drift up) and simple momentum
  * also a paper trade each date: buy the 5 stocks it likes most, ₹3,800 each, delivery charges
Results go to tests/blind_test_report.txt."""
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import strategies as stg  # noqa: E402

POINTS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
H = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
AMOUNT = 3800.0


def rsi(c, n):
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def frame(sym, bars):
    df = pd.DataFrame(bars, columns=["t", "o", "h", "l", "c", "v"])
    df["date"] = pd.to_datetime(df["t"], unit="s").dt.normalize()
    df = df.drop_duplicates("date").set_index("date")
    c, h, l, v = df["c"], df["h"], df["l"], df["v"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f = pd.DataFrame(index=df.index)
    for k in (1, 3, 5, 10, 20, 60, 120):
        f[f"ret{k}"] = c.pct_change(k)
    for n in (10, 20, 50, 200):
        f[f"sma{n}_atr"] = (c - c.rolling(n).mean()) / atr
    f["rsi14"], f["rsi2"] = rsi(c, 14), rsi(c, 2)
    f["atr_pct"] = atr / c
    f["vol_ratio"] = v / v.rolling(20).mean()
    f["pos55"] = (c - l.rolling(55).min()) / (h.rolling(55).max() - l.rolling(55).min())
    f["pos252"] = (c - l.rolling(252).min()) / (h.rolling(252).max() - l.rolling(252).min())
    f["gap"] = df["o"] / c.shift() - 1
    f["range_atr"] = (h - l) / atr
    f["wday"] = df.index.dayofweek
    f["fwd"] = c.shift(-H) / df["o"].shift(-1) - 1        # buy next open, sell at close H days later
    f["entry"] = df["o"].shift(-1)
    f["sym"] = sym
    return f


def main():
    t0 = time.time()
    hist = pickle.loads((ROOT / "data" / "history_1D.pkl").read_bytes())
    data = pd.concat([frame(s, b) for s, b in hist.items()])
    # market context: equal-weight average of all stocks, and each stock's strength vs it
    mkt = data.groupby(level=0)[["ret1", "ret5", "ret20", "ret60"]].mean().add_prefix("mkt_")
    data = data.join(mkt)
    for k in (5, 20, 60):
        data[f"rs{k}"] = data[f"ret{k}"] - data[f"mkt_ret{k}"]
    data = data.dropna(subset=["sma200_atr", "ret120", "pos252"])
    feats = [c for c in data.columns if c not in ("fwd", "entry", "sym")]
    dates = sorted(data.index.unique())
    start = dates[int(len(dates) * 0.3)]                 # first ~3 years are only ever training data
    known = [d for d in dates if d >= start and d < dates[-H - 2]]
    random.seed(SEED)
    picks = sorted(random.sample(known, min(POINTS, len(known))))

    import lightgbm as lgb
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=SEED)
    pos = {d: i for i, d in enumerate(dates)}
    log, rows = [], []
    for n, T in enumerate(picks, 1):
        cutoff = dates[pos[T] - H - 1]                    # outcome of every training row was known before T
        tr = data[(data.index <= cutoff) & data["fwd"].notna()]
        te = data[(data.index == T) & data["fwd"].notna()]
        if len(te) < 10:
            continue
        m = lgb.train(prm, lgb.Dataset(tr[feats].values, (tr["fwd"] > 0).astype(int).values), 250)
        p = m.predict(te[feats].values)
        actual_up = (te["fwd"].values > 0)
        pred_up = p >= 0.5
        acc = float((pred_up == actual_up).mean())
        base_up = float(actual_up.mean())                 # "always say up" accuracy
        mom_up = te["ret20"].values > 0                   # simple momentum guess
        acc_mom = float((mom_up == actual_up).mean())
        top = np.argsort(-p)[:5]
        net = []
        for j in top:
            px = float(te["entry"].values[j])
            q = max(1, int(AMOUNT / px))
            out = px * (1 + float(te["fwd"].values[j]))
            ch = stg.charges("EQ", "DELIVERY", "BUY", q, px) + stg.charges("EQ", "DELIVERY", "SELL", q, out)
            net.append(float(te["fwd"].values[j]) - ch / (q * px))
        picks_ret, mkt_ret = float(np.mean(net)), float(te["fwd"].mean())
        rows.append(dict(date=T.date(), train_rows=len(tr), acc=acc, always_up=base_up, momentum=acc_mom,
                         top5_net=picks_ret, market=mkt_ret, conf=float(np.mean(np.abs(p - 0.5)))))
        log.append(f"{n:3d}. {T.date()}  trained on {len(tr):6d} rows | accuracy {100 * acc:5.1f}%  (always-up {100 * base_up:5.1f}%, "
                   f"momentum {100 * acc_mom:5.1f}%) | top-5 picks {100 * picks_ret:+6.2f}% vs market {100 * mkt_ret:+6.2f}% "
                   f"over {H}d")
        print(log[-1], flush=True)

    R = pd.DataFrame(rows)
    half = len(R) // 2
    lines = [f"BLIND TEST - {len(R)} random dates, horizon {H} trading days, seed {SEED}, {time.time() - t0:.0f}s",
             f"data: {len(hist)} NIFTY 50 stocks, daily, {dates[0].date()} .. {dates[-1].date()}", "",
             "Each date: model sees only the past, predicts up/down for every stock, then learns the real result.", ""]
    lines += log
    lines += ["", "SUMMARY",
              f"  model accuracy           {100 * R.acc.mean():5.1f}%",
              f"  'always up' accuracy     {100 * R.always_up.mean():5.1f}%   (the bar to beat: markets mostly go up)",
              f"  momentum guess accuracy  {100 * R.momentum.mean():5.1f}%",
              f"  dates model beat always-up: {int((R.acc > R.always_up).sum())} of {len(R)}",
              f"  learning check: accuracy first half {100 * R.acc[:half].mean():.1f}%  ->  second half {100 * R.acc[half:].mean():.1f}%",
              f"  paper trade, top-5 picks each date (₹{AMOUNT:.0f} each, after delivery charges): avg {100 * R.top5_net.mean():+.2f}% per {H}d",
              f"  market (all stocks, no charges) same dates:                         avg {100 * R.market.mean():+.2f}% per {H}d",
              f"  top-5 beat the market on {int((R.top5_net > R.market).sum())} of {len(R)} dates",
              "", "Honest reading: up/down prediction near 50-55% is normal even for professionals; what matters is whether",
              "the picks beat simply holding the market AFTER charges, consistently, on dates the model never saw."]
    text = "\n".join(lines)
    (ROOT / "tests" / "blind_test_report.txt").write_text(text, encoding="utf-8")
    print("\n".join(lines[-14:]))


if __name__ == "__main__":
    main()
