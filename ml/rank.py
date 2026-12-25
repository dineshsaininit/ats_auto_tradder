"""Quarterly portfolio picker (Qlib-style cross-sectional ranker + 1-month reversal).

Walk-forward test (tests/rank_test.py, 2021-2026, NIFTY 50, after delivery charges, rebalanced every 60 trading
days): ranker Rank IC 0.044, 1-month reversal Rank IC 0.061 (20.2%/yr vs 17.9% holding all 49) - modest, one
period, survivorship-biased. Picks are a Demo idea list, not advice.

   python ml/rank.py   -> trains on all daily history and saves models/rank_60d.txt + rank_meta.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "models"
H = 60


def per_stock(sym, bars, horizon=H):
    df = pd.DataFrame(bars, columns=["t", "o", "h", "l", "c", "v"])
    df["date"] = pd.to_datetime(df["t"] + 19800, unit="s").dt.normalize()   # IST calendar day
    df = df.drop_duplicates("date").set_index("date")
    o, h, l, c, v = df["o"], df["h"], df["l"], df["c"], df["v"].replace(0, np.nan)
    r1 = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for k in (5, 10, 20, 60, 120, 250):
        f[f"roc{k}"] = c.pct_change(k)
    f["mom12_1"] = c.shift(21) / c.shift(252) - 1
    for k in (5, 20, 60):
        f[f"ma{k}"] = c / c.rolling(k).mean() - 1
        f[f"std{k}"] = r1.rolling(k).std()
        f[f"max{k}"] = c / h.rolling(k).max() - 1
        f[f"min{k}"] = c / l.rolling(k).min() - 1
        f[f"vma{k}"] = v / v.rolling(k).mean()
        f[f"corr{k}"] = c.rolling(k).corr(np.log(v))
        f[f"rsv{k}"] = (c - l.rolling(k).min()) / (h.rolling(k).max() - l.rolling(k).min() + 1e-12)
    f["kmid"] = (c - o) / o
    f["klen"] = (h - l) / o
    f["kup"] = (h - np.maximum(o, c)) / o
    f["klow"] = (np.minimum(o, c) - l) / o
    f["skew60"] = r1.rolling(60).skew()
    f["turn20"] = (v * c).rolling(20).mean()
    f["fwd"] = c.shift(-horizon) / o.shift(-1) - 1
    f["close"] = c
    f["sym"] = sym
    return f


FEATS = None


def _frame(hist):
    raw = pd.concat([per_stock(s, b) for s, b in hist.items() if len(b) > 260]).dropna(subset=["roc250", "mom12_1"])
    feats = [c for c in raw.columns if c not in ("fwd", "close", "sym")]
    X = raw[feats].groupby(level=0).rank(pct=True)
    return raw, X, feats


def train(hist):
    import lightgbm as lgb
    raw, X, feats = _frame(hist)
    ok = raw["fwd"].notna().values
    rel = raw["fwd"] - raw.groupby(level=0)["fwd"].transform("mean")
    lab = rel.groupby(level=0).rank(pct=True)
    prm = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.6,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, verbose=-1, seed=11)
    m = lgb.train(prm, lgb.Dataset(X.values[ok], lab.values[ok]), 300)
    DIR.mkdir(exist_ok=True)
    m.save_model(str(DIR / "rank_60d.txt"))
    (DIR / "rank_meta.json").write_text(json.dumps({"features": feats, "horizon": H, "trained": int(time.time()),
                                                    "rows": int(ok.sum())}, indent=1), encoding="utf-8")
    return m


def picks(hist, top=5):
    """hist: {symbol: daily bars} -> ranked list for the latest common day."""
    import lightgbm as lgb
    meta = json.loads((DIR / "rank_meta.json").read_text(encoding="utf-8"))
    m = lgb.Booster(model_file=str(DIR / "rank_60d.txt"))
    raw, X, feats = _frame(hist)
    last = raw.index.max()
    g, gx = raw.loc[[last]], X.loc[[last]]
    model = m.predict(gx[meta["features"]].values)
    rev = (-g["roc20"]).rank(pct=True).values               # fell most over the last month = highest
    combo = 0.5 * pd.Series(model).rank(pct=True).values + 0.5 * rev
    out = pd.DataFrame({"symbol": g["sym"].values, "close": g["close"].values, "ret20": g["roc20"].values,
                        "model": model, "reversal": rev, "score": combo}).sort_values("score", ascending=False)
    rows = [{"symbol": r.symbol, "close": round(float(r.close), 2), "ret20_pct": round(100 * float(r.ret20), 1),
             "score": round(float(r.score), 3), "model_rank": round(float(pd.Series(model).rank(pct=True)[i]), 2)}
            for i, r in zip(out.index, out.itertuples())]
    return {"date": str(last.date()), "horizon_days": H, "top": rows[:top], "all": rows,
            "note": "Rebalance every ~3 months. Walk-forward 2021-26: modest edge, survivorship-biased; Demo first."}


if __name__ == "__main__":
    import pickle
    hist = pickle.loads((ROOT / "data" / "history_1D.pkl").read_bytes())
    train(hist)
    p = picks(hist)
    print(p["date"], [(r["symbol"], r["ret20_pct"]) for r in p["top"]])
