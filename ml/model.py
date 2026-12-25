"""Learned win-probability model on top of the rules engine.

The rules engine (strategies.evaluate) proposes a trade; this model looks at ~60 numbers describing the
setup (pattern, trend votes, momentum, volatility, where price sits in its range, time of day ...) and
returns the probability that the trade reaches profit after charges, plus the expected R it earns.
It is trained only on trades the engine itself would have taken, replayed with the exact live exit
rules on years of NIFTY 50 history (see ml/train.py).  No model can promise profit: these are
measured odds from the past, checked on a later period the model never saw."""
import json
import math
from pathlib import Path

import strategies as stg

DIR = Path(__file__).resolve().parent.parent / "models"
BIAS_IDS = [b for b in stg.DEFAULTS["bias"] if b != "news"]
GROUP_OF = {t: gi for gi, (g, ts) in enumerate(stg.GROUPS.items()) for t in ts}
TRIG_CODE = {t: k for k, t in enumerate(sorted(stg.CATALOGUE))}
LOOSE = dict(stg.DEFAULTS, min_conf=0, min_rr=1.0, require_trend=False, allow_short=True, news=None,
             bias=BIAS_IDS)


def _f(x, default=0.0):
    try:
        x = float(x)
        return default if math.isnan(x) or math.isinf(x) else x
    except (TypeError, ValueError):
        return default


def features(S, i, sig):
    """Numbers describing the setup at closed bar i, all oriented so + means 'in the trade's favour'."""
    d = sig["dir"]
    c = S.c[i]
    atr = _f(S.atr[i]) or c * 0.01
    votes = {v["id"]: v["vote"] for v in sig.get("votes") or []}
    trig = sig.get("triggers") or []
    mine = [t for t in trig if t["dir"] == d]
    opp = [t for t in trig if t["dir"] == -d]
    prim = sig.get("primary") or ""
    ist = (S.t[i] + 19800) % 86400
    f = {
        "conf": _f(sig.get("conf")) / 100, "rr": _f(sig.get("rr")), "dir": d,
        "risk_atr": abs(_f(sig.get("entry"), c) - _f(sig.get("stop"), c)) / atr,
        "tgt_atr": abs(_f(sig.get("target"), c) - _f(sig.get("entry"), c)) / atr,
        "atr_pct": 100 * atr / c, "bias": _f(sig.get("bias")) * d,
        "w_best": max([t.get("w", 0) for t in mine] or [0]), "n_mine": len(mine), "n_opp": len(opp),
        "w_opp": max([t.get("w", 0) for t in opp] or [0]),
        "lag": min([t.get("lag", 0) for t in mine if t["id"] == prim] or [0]),
        "group": GROUP_OF.get(prim, -1), "trig": TRIG_CODE.get(prim, -1),
        "rsi": _f(S.rsi[i], 50), "rsi_d": (_f(S.rsi[i], 50) - 50) * d, "adx": _f(S.adx[i]), "chop": _f(S.chop[i], 50),
        "di_d": (_f(S.pdi[i]) - _f(S.mdi[i])) * d,
        "ema21_d": (c - _f(S.ema21[i], c)) / atr * d, "sma50_d": (c - _f(S.sma50[i], c)) / atr * d,
        "sma200_d": (c - _f(S.sma200[i], c)) / atr * d, "macdh_d": _f(S.macd_hist[i]) / atr * d,
        "st_d": _f(S.st_dir[i]) * d, "sar_d": _f(S.sar_dir[i]) * d, "cmf_d": _f(S.cmf[i]) * d, "mfi": _f(S.mfi[i], 50),
        "vol_ratio": (S.v[i] / S.vol20[i]) if _f(S.vol20[i]) > 0 else 1.0,
        "bbw_atr": (_f(S.bb_up[i], c) - _f(S.bb_lo[i], c)) / atr,
        "vwap_d": ((c - _f(S.vwap[i], c)) / atr * d) if S.intraday else 0.0,
        "hour": ist // 3600 + (ist % 3600) / 3600, "wday": ((S.t[i] + 19800) // 86400 + 3) % 7,
        "pos55": ((c - _f(S.ll55[i], c)) / ((_f(S.hh55[i], c) - _f(S.ll55[i], c)) or 1)) if d > 0 else
                 ((_f(S.hh55[i], c) - c) / ((_f(S.hh55[i], c) - _f(S.ll55[i], c)) or 1)),
    }
    for k in (1, 3, 6, 12, 24):
        j = max(0, i - k)
        f[f"ret{k}_d"] = (c - S.c[j]) / atr * d
    for b in BIAS_IDS:
        f["v_" + b] = _f(votes.get(b)) * d
    return f


FEATURES = None   # column order, fixed by the trained model's metadata


def simulate(S, i, sig, P, amount=3800.0, segment="EQ", product="INTRADAY"):
    """Replay one trade exactly like strategies.backtest: fill at next open (+slippage), stop first if both
    touched, ATR trail + breakeven after 1R, signal exits, intraday square-off. Returns (pnl, R net, exit bar, R before charges) or None."""
    if i + 1 >= S.n:
        return None
    if S.intraday and (S.t[i + 1] + 19800) // 86400 != (S.t[i] + 19800) // 86400:
        return None
    side = sig["dir"]
    slip = max(0.0, float(P.get("slippage_pct") or 0)) / 100
    entry = S.o[i + 1] * (1 + side * slip)
    stop = sig["stop"]
    risk = abs(entry - stop)
    if risk <= 0 or (entry - stop) * side <= 0:
        return None
    tgt = sig["target"] + (entry - sig["entry"])
    if (tgt - entry) * side / risk < 1.0:
        return None
    qty = max(1, int(amount / entry))     # pricey stocks: 1 share, so they still teach the model
    best = entry
    for j in range(i + 1, S.n):
        o, h, l = S.o[j], S.h[j], S.l[j]
        hit = None
        if side > 0 and l <= stop:
            hit = min(o, stop)
        elif side < 0 and h >= stop:
            hit = max(o, stop)
        elif side > 0 and h >= tgt:
            hit = max(o, tgt)
        elif side < 0 and l <= tgt:
            hit = min(o, tgt)
        if hit is None and S.intraday and (j + 1 >= S.n or (S.t[j + 1] + 19800) // 86400 != (S.t[j] + 19800) // 86400):
            hit = S.c[j]
        if hit is None and j + 1 < S.n and stg.exit_check(S, j, side, P):
            hit = S.o[j + 1]
        if hit is not None:
            px = hit * (1 - side * slip)
            ch = stg.charges(segment, product, "BUY" if side > 0 else "SELL", qty, entry) + \
                stg.charges(segment, product, "SELL" if side > 0 else "BUY", qty, px)
            gross = (px - entry) * side * qty
            pnl = gross - ch
            return pnl, pnl / (risk * qty), j, gross / (risk * qty)
        if _f(S.atr[j]):
            if side > 0:
                best = max(best, S.c[j])
                ns = best - P["trail_atr"] * S.atr[j]
                if best - entry >= risk:
                    ns = max(ns, entry)
                stop = max(stop, ns)
            else:
                best = min(best, S.c[j])
                ns = best + P["trail_atr"] * S.atr[j]
                if entry - best >= risk:
                    ns = min(ns, entry)
                stop = min(stop, ns)
    return None


class Model:
    """Loads models/ml_win.txt + ml_r.txt (LightGBM text format) if present."""

    def __init__(self):
        self.win = self.r = None
        self.meta = {}
        try:
            import lightgbm as lgb
            meta = json.loads((DIR / "ml_meta.json").read_text(encoding="utf-8"))
            self.win = lgb.Booster(model_file=str(DIR / "ml_win.txt"))
            self.r = lgb.Booster(model_file=str(DIR / "ml_r.txt"))
            self.meta = meta
        except Exception as e:      # no model yet / lightgbm missing: the engine works exactly as before
            self.error = str(e)

    @property
    def ok(self):
        return self.win is not None

    def predict(self, S, i, sig):
        """-> {"p": win probability 0..1, "er": expected R after charges} or None."""
        if not self.ok or not sig.get("dir"):
            return None
        f = features(S, i, sig)
        row = [[f.get(c, 0.0) for c in self.meta["features"]]]
        p = float(self.win.predict(row)[0])
        er = float(self.r.predict(row)[0])
        return {"p": round(p, 3), "er": round(er, 3)}


_M = None


def get():
    global _M
    if _M is None:
        _M = Model()
    return _M
