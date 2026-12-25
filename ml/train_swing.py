"""Learned filter for Swing trend mode (Turtle breakouts on daily candles).
   python ml/train_swing.py   ->  models/swing_win.txt, swing_r.txt, swing_meta.json  (only if it helps on unseen years)

Every Turtle trade the live rules would have taken on 10 years of NIFTY 50 daily data (one position per stock at
a time, ₹3,800, delivery charges, stop trailing at the 20-day low) is replayed; the model learns which breakouts
paid. Walk-forward: train on the older 70% of time, test on the newer 30%. Saved only if filtering by the model
beat taking every breakout on the test years."""
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import strategies as stg  # noqa: E402
from ml import model as M  # noqa: E402

P = dict(stg.DEFAULTS, swing=True, allow_short=False, news=None, bias=M.BIAS_IDS)
AMOUNT = 3800.0


def trades_for(args):
    sym, bars = args
    S = stg.Series(bars, intraday=False)
    out, i = [], 230
    slip = 0.0003
    while i < S.n - 2:
        sig = stg.evaluate(S, i, P)
        if sig.get("signal") != "BUY":
            i += 1
            continue
        entry = S.o[i + 1] * (1 + slip)
        stop = sig["stop"]
        if entry <= stop:
            i += 1
            continue
        risk = entry - stop
        qty = max(1, int(AMOUNT / entry))
        exit_px, j = None, i + 1
        while j < S.n:
            if S.l[j] <= stop:
                exit_px = min(S.o[j], stop)
                break
            if j + 1 < S.n and stg.exit_check(S, j, 1, P):
                exit_px, j = S.o[j + 1], j + 1
                break
            stop = max(stop, stg.swing_stop(S, j))
            j += 1
        if exit_px is None:
            break                                   # still open at the end of the data
        exit_px *= (1 - slip)
        ch = stg.charges("EQ", "DELIVERY", "BUY", qty, entry) + stg.charges("EQ", "DELIVERY", "SELL", qty, exit_px)
        pnl = (exit_px - entry) * qty - ch
        f = M.features(S, i, sig)
        f.update(_sym=sym, _t=S.t[i], _pnl=pnl, _r=pnl / (risk * qty), _ret=pnl / (entry * qty), _win=int(pnl > 0),
                 _hold=j - i)
        out.append(f)
        i = j + 1
    return out


def stats(rows, label):
    if not rows:
        return f"{label:<40}    0 trades"
    n = len(rows)
    return (f"{label:<40} {n:4d} trades  win {100 * sum(r['_win'] for r in rows) / n:5.1f}%  "
            f"avg {100 * sum(r['_ret'] for r in rows) / n:+5.2f}% per trade  total ₹{sum(r['_pnl'] for r in rows):,.0f}")


def main():
    from concurrent.futures import ProcessPoolExecutor
    import lightgbm as lgb
    import numpy as np
    from sklearn.metrics import roc_auc_score
    hist = pickle.loads((ROOT / "data" / "history_1D.pkl").read_bytes())
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as ex:
        for part in ex.map(trades_for, list(hist.items())):
            rows += part
    rows.sort(key=lambda r: r["_t"])
    feats = [k for k in rows[0] if not k.startswith("_")]
    cut = rows[int(len(rows) * 0.7)]["_t"]
    tr = [r for r in rows if r["_t"] < cut - 60 * 86400]       # purge: train trades closed before the test years
    te = [r for r in rows if r["_t"] >= cut]
    X = lambda rs: np.array([[r[c] for c in feats] for r in rs], dtype=float)
    y = lambda rs: np.array([r["_win"] for r in rs])
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=25, feature_fraction=0.6,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=3)
    m = lgb.train(prm, lgb.Dataset(X(tr), y(tr)), 200)
    p = m.predict(X(te))
    for r, a in zip(te, p):
        r["_p"] = float(a)
    auc = roc_auc_score(y(te), p) if len(set(y(te))) > 1 else 0.5
    med = float(np.median(p))
    rep = [f"SWING (Turtle) model - {len(rows)} trades replayed in {time.time() - t0:.0f}s; train {len(tr)}, test {len(te)} (newest 30%)",
           f"test AUC {auc:.3f} (0.5 = coin flip)", "",
           stats(tr, "train years: every breakout"),
           stats(te, "test years: every breakout"),
           stats([r for r in te if r["_p"] >= med], "test: model's better half"),
           stats([r for r in te if r["_p"] < med], "test: model's worse half"),
           stats([r for r in te if r["_p"] >= float(np.quantile(p, 0.67))], "test: model's best third")]
    best_half = [r for r in te if r["_p"] >= med]
    gain = (sum(r["_ret"] for r in best_half) / max(1, len(best_half))) - (sum(r["_ret"] for r in te) / max(1, len(te)))
    useful = auc > 0.55 and gain > 0.003
    rep.append("")
    rep.append(f"verdict: {'USEFUL - saved as a filter' if useful else 'NOT reliably better than taking every breakout - not saved'}"
               f" (better half beats all trades by {100 * gain:+.2f}% per trade)")
    text = "\n".join(rep)
    print(text)
    (ROOT / "tests" / "swing_model_report.txt").write_text(text, encoding="utf-8")
    if useful:
        fm = lgb.train(prm, lgb.Dataset(X(rows), y(rows)), 200)
        mr = lgb.train(dict(prm, objective="huber", alpha=1.0), lgb.Dataset(X(rows), np.clip([r["_r"] for r in rows], -3, 15)), 200)
        fm.save_model(str(M.DIR / "swing_win.txt"))
        mr.save_model(str(M.DIR / "swing_r.txt"))
        (M.DIR / "swing_meta.json").write_text(json.dumps({"features": feats, "tf": "1D", "kind": "swing", "test_auc": round(auc, 3),
                                                           "threshold": med, "trades": len(rows), "report": text}, indent=1),
                                               encoding="utf-8")
        print("saved models/swing_*.txt")


if __name__ == "__main__":
    main()
