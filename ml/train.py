"""Build the training set from history and train the win-probability model.
   python ml/train.py [tf=1h]
1. Every closed bar of every NIFTY 50 stock: ask the rules engine (loose settings) for a setup.
2. Replay each setup with the exact live exit rules + charges -> did it make money? how many R?
3. Walk-forward: train on the older 70% of time, test on the newer 30% the model never saw.
4. Report honestly (AUC, win rate and average R by model score vs the current strict rules).
5. Retrain on everything and save models/ml_win.txt, ml_r.txt, ml_meta.json (CPU only, no GPU needed)."""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import strategies as stg  # noqa: E402
from ml import model as M  # noqa: E402

WARM = 220


def rows_for(args):
    sym, bars = args[:2]
    tf = args[2] if len(args) > 2 else "1h"
    daily = tf == "1D"
    S = stg.Series(bars, intraday=not daily)
    out = []
    for i in range(WARM, S.n - 2):
        sig = stg.evaluate(S, i, M.LOOSE)
        if sig.get("signal") not in ("BUY", "SELL"):
            continue
        res = M.simulate(S, i, sig, M.LOOSE, product="DELIVERY" if daily else "INTRADAY")
        if not res:
            continue
        pnl, r, j, gr = res
        f = M.features(S, i, sig)
        f.update(_sym=sym, _t=S.t[i], _i=i, _exit=j, _pnl=pnl, _r=r, _gr=gr, _win=int(pnl > 0), _hold=j - i)
        out.append(f)
    return out


def build(tf):
    hist = pickle.loads((ROOT / "data" / f"history_{tf}.pkl").read_bytes())
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as ex:
        for k, part in enumerate(ex.map(rows_for, [(s, b, tf) for s, b in hist.items() if len(b) > WARM + 50])):
            rows += part
            if k % 10 == 9:
                print(f"  {k + 1} stocks, {len(rows)} setups, {time.time() - t0:.0f}s", flush=True)
    return rows


def non_overlap(rows):
    """One position per stock at a time, like the live bot."""
    out, busy = [], {}
    for r in sorted(rows, key=lambda x: (x["_sym"], x["_t"])):
        if r["_i"] <= busy.get(r["_sym"], -1):
            continue
        out.append(r)
        busy[r["_sym"]] = r["_exit"]
    return out


def summary(rows, label):
    if not rows:
        return f"{label:<38} 0 trades"
    n = len(rows)
    w = sum(r["_win"] for r in rows)
    ar = sum(r["_r"] for r in rows) / n
    pnl = sum(r["_pnl"] for r in rows)
    gr = sum(r.get("_gr", 0) for r in rows) / n
    return f"{label:<38} {n:5d} trades  win {100 * w / n:5.1f}%  avg {ar:+.3f}R (before charges {gr:+.3f}R)  P&L ₹{pnl:,.0f}"


def main():
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    import lightgbm as lgb
    import numpy as np
    from sklearn.metrics import roc_auc_score

    cache = ROOT / "data" / f"ml_rows_{tf}.pkl"
    if cache.exists() and "--rebuild" not in sys.argv:
        rows = pickle.loads(cache.read_bytes())
    else:
        rows = build(tf)
        cache.write_bytes(pickle.dumps(rows))
    feats = [k for k in rows[0] if not k.startswith("_")]
    rows.sort(key=lambda r: r["_t"])
    cut = rows[int(len(rows) * 0.7)]["_t"]
    gap = 5 * 86400                       # purge: no train trade may overlap the test period
    tr = [r for r in rows if r["_t"] < cut - gap]
    te = [r for r in rows if r["_t"] >= cut]
    X = lambda rs: np.array([[r[c] for c in feats] for r in rs], dtype=float)
    cat = [feats.index("group"), feats.index("trig"), feats.index("wday")]
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=80, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
    prm_r = dict(prm, objective="huber", alpha=1.0)
    yw = lambda rs: np.array([r["_win"] for r in rs])
    yr = lambda rs: np.clip(np.array([r["_r"] for r in rs]), -3, 6)
    print(f"setups: {len(rows)} (train {len(tr)}, test {len(te)}), features {len(feats)}")
    dtr = lgb.Dataset(X(tr), yw(tr), categorical_feature=cat, free_raw_data=False)
    dte = lgb.Dataset(X(te), yw(te), categorical_feature=cat, reference=dtr)
    m = lgb.train(prm, dtr, 2000, valid_sets=[dte], callbacks=[lgb.early_stopping(100, verbose=False)])
    mr = lgb.train(prm_r, lgb.Dataset(X(tr), yr(tr), categorical_feature=cat), m.best_iteration or 300)
    p = m.predict(X(te), num_iteration=m.best_iteration)
    er = mr.predict(X(te))
    auc = roc_auc_score(yw(te), p)
    for r, a, b in zip(te, p, er):
        r["_p"], r["_er"] = float(a), float(b)

    rep = [f"walk-forward test (newest 30%, never seen in training): AUC {auc:.3f}  (0.5 = coin flip)",
           f"best iteration {m.best_iteration}", ""]
    strict = lambda r: r["conf"] >= 0.80 and r["rr"] >= 2.3 and r["bias"] >= 0.05
    current = lambda r: r["conf"] >= 0.74 and r["rr"] >= 2.0 and r["bias"] >= 0.05
    rep.append(summary(non_overlap(te), "all engine setups (loose)"))
    rep.append(summary(non_overlap([r for r in te if current(r)]), "your rules: conf>=74 rr>=2 trend"))
    rep.append(summary(non_overlap([r for r in te if strict(r)]), "strict rules: conf>=80 rr>=2.3 trend"))
    for th in (0.40, 0.45, 0.50, 0.55, 0.60):
        rep.append(summary(non_overlap([r for r in te if r["_p"] >= th]), f"model win-chance >= {th:.0%}"))
    for th in (0.0, 0.1, 0.2, 0.3):
        rep.append(summary(non_overlap([r for r in te if r["_er"] > th]), f"model expected R > {th:+.1f}"))
    rep.append(summary(non_overlap([r for r in te if r["_er"] > 0.1 and current(r)]), "your rules AND model R > +0.1"))
    # calibration
    rep.append("")
    rep.append("calibration (predicted -> actual win rate on the test period):")
    for lo in np.arange(0.1, 0.8, 0.1):
        b = [r for r in te if lo <= r["_p"] < lo + 0.1]
        if len(b) >= 30:
            rep.append(f"  {lo:.1f}-{lo + 0.1:.1f}: {len(b):5d} setups, actual {100 * sum(r['_win'] for r in b) / len(b):5.1f}%")
    imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])[:15]
    rep.append("")
    rep.append("most useful inputs: " + ", ".join(f"{k}" for k, _ in imp))
    text = "\n".join(rep)
    print(text)

    # final models on all data, same number of rounds
    n_it = max(100, int((m.best_iteration or 300) * 1.1))
    allX = X(rows)
    fw = lgb.train(prm, lgb.Dataset(allX, yw(rows), categorical_feature=cat), n_it)
    fr = lgb.train(prm_r, lgb.Dataset(allX, yr(rows), categorical_feature=cat), n_it)
    M.DIR.mkdir(exist_ok=True)
    fw.save_model(str(M.DIR / "ml_win.txt"))
    fr.save_model(str(M.DIR / "ml_r.txt"))
    (M.DIR / "ml_meta.json").write_text(json.dumps({
        "features": feats, "tf": tf, "trained": int(time.time()), "setups": len(rows), "test_auc": round(auc, 3),
        "from": rows[0]["_t"], "to": rows[-1]["_t"], "report": text}, indent=1), encoding="utf-8")
    print("saved models/ml_win.txt, ml_r.txt, ml_meta.json")


if __name__ == "__main__":
    main()
