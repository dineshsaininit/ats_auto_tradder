"""
Pattern & strategy library for the auto trader.

Rules come from the material supplied with the project:
  * Fidelity "Identifying Chart Patterns" (Kirkpatrick): double/triple tops & bottoms,
    rectangles, ascending/descending/symmetrical triangles, head & shoulders, cup & handle,
    gaps, pipe bottom, inside bar / NR4, candlesticks (doji, harami, hammer, hanging man,
    shooting star, engulfing, piercing / dark cloud). A pattern only counts once the
    breakout has CLOSED beyond its line; targets are the measured move; protective stops
    sit on the far side of the pattern.
  * CFI "Complete Guide to Trading": golden/death cross (50/200), 5-8-13 EMA, ADX regime
    (>25 trend, <20 range), MACD 12/26/9, 10-bar breakout traded only WITH the trend,
    pin-bar reversal away from EMA10/21, volume confirmation, min reward:risk, stops always.

  * Nison "Japanese Candlestick Charting Techniques" / Bulkowski "Encyclopedia of Candlestick
    Charts": morning/evening star, three white soldiers / black crows, three inside/outside,
    tweezers, kicker, rising/falling three methods, marubozu, inverted hammer, hanging man.
  * Bulkowski "Encyclopedia of Chart Patterns": flags (incl. high-tight), wedges (weights kept
    low - his data ranks wedges and pennants poorly).
  * Classic indicator systems (Wilder RSI, Lane stochastic, Lambert CCI, Bollinger, Carter
    squeeze, Wilder Parabolic SAR, Hosoda Ichimoku, Turtle 55-bar breakout, opening-range
    breakout, EMA pullback, VWAP reclaim, RSI/MACD divergence).

  * Ideas taken from the repositories in the ATS GitHub directory: TA-Lib (candlestick set: three-line
    strike, abandoned baby, belt hold, hikkake), bukosabino/ta + finta (Aroon, Vortex, TRIX, TSI, Awesome
    Oscillator, MFI, CMF, OBV, Williams %R, Hull MA, Elder Ray, Choppiness), Heikin-Ashi and Chandelier Exit
    repos, smart-money-concept repos (break of structure, change of character, fair-value-gap retest),
    stock-pattern / Minervini (VCP), Connors RSI-2, freqtrade protections, quantstats metrics, walk-forward
    tooling.

  * News weight: AI-rated headlines (sentiment x impact), decayed in time, bad news decaying slower
    (Tetlock 2007; Heston & Sinha 2017). Fresh high-impact bad news blocks buys. Live only - the
    backtest has no news history, so it tests the price rules alone.
  * Bulkowski / Darvas / classic floor-trader levels: three rising valleys, three falling peaks, Darvas box,
    high-tight flag, island reversal, 52-week breakout, outside-bar key reversal, pivot-point bounce,
    Fibonacci 61.8% "golden pocket" bounce.

Everything is causal: evaluate(S, i) only uses data up to bar i, so the same code drives
live signals and the backtest.
"""
import math

# ------------------------------------------------------------------ indicators

def ema(x, n):
    out, k, e = [math.nan] * len(x), 2 / (n + 1), None
    for i, v in enumerate(x):
        e = v if e is None else v * k + e * (1 - k)
        if i >= n - 1:
            out[i] = e
    return out


def sma(x, n):
    out, s = [math.nan] * len(x), 0.0
    for i, v in enumerate(x):
        s += v
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def rma(x, n):
    """Wilder smoothing; NaN inputs are skipped until the seed is formed."""
    out, acc, cnt, r = [math.nan] * len(x), 0.0, 0, None
    for i, v in enumerate(x):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        if r is None:
            acc += v
            cnt += 1
            if cnt == n:
                r = acc / n
                out[i] = r
        else:
            r = (r * (n - 1) + v) / n
            out[i] = r
    return out


def true_range(h, l, c):
    return [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]


def rsi(c, n=14):
    up = [math.nan] + [max(c[i] - c[i - 1], 0) for i in range(1, len(c))]
    dn = [math.nan] + [max(c[i - 1] - c[i], 0) for i in range(1, len(c))]
    u, d = rma(up, n), rma(dn, n)
    return [math.nan if math.isnan(a) or math.isnan(b) else (100.0 if b == 0 else 100 - 100 / (1 + a / b)) for a, b in zip(u, d)]


def macd(c, f=12, s=26, g=9):
    ef, es = ema(c, f), ema(c, s)
    m = [a - b if not (math.isnan(a) or math.isnan(b)) else math.nan for a, b in zip(ef, es)]
    first = next((i for i, v in enumerate(m) if not math.isnan(v)), len(m))
    sig = [math.nan] * first + ema(m[first:], g)
    hist = [a - b if not (math.isnan(a) or math.isnan(b)) else math.nan for a, b in zip(m, sig)]
    return m, sig, hist


def dmi(h, l, c, n=14):
    """Wilder +DI, -DI, ADX."""
    pdm, mdm = [math.nan], [math.nan]
    for i in range(1, len(c)):
        u, d = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm.append(u if u > d and u > 0 else 0.0)
        mdm.append(d if d > u and d > 0 else 0.0)
    tr = [math.nan] + true_range(h, l, c)[1:]
    atr_, p, m = rma(tr, n), rma(pdm, n), rma(mdm, n)
    pdi = [100 * a / t if t and not math.isnan(a) else math.nan for a, t in zip(p, atr_)]
    mdi = [100 * a / t if t and not math.isnan(a) else math.nan for a, t in zip(m, atr_)]
    dx = [100 * abs(a - b) / (a + b) if not (math.isnan(a) or math.isnan(b)) and a + b else math.nan for a, b in zip(pdi, mdi)]
    return pdi, mdi, rma(dx, n)


def supertrend(h, l, c, atr_, factor=3.0):
    n = len(c)
    st, dirn = [math.nan] * n, [0] * n
    up = dn = None
    d = 1
    for i in range(n):
        a = atr_[i]
        if math.isnan(a):
            continue
        mid = (h[i] + l[i]) / 2
        bu, bd = mid - factor * a, mid + factor * a
        if up is not None and c[i - 1] > up:
            bu = max(bu, up)
        if dn is not None and c[i - 1] < dn:
            bd = min(bd, dn)
        if dn is not None and c[i] > dn:
            d = 1
        elif up is not None and c[i] < up:
            d = -1
        up, dn = bu, bd
        dirn[i] = d
        st[i] = up if d == 1 else dn
    return st, dirn


def vwap_intraday(t, h, l, c, v, ist=19800):
    out, day, pv, vv = [], None, 0.0, 0.0
    for i in range(len(c)):
        d = (t[i] + ist) // 86400
        if d != day:
            day, pv, vv = d, 0.0, 0.0
        tp = (h[i] + l[i] + c[i]) / 3
        pv += tp * (v[i] or 0)
        vv += v[i] or 0
        out.append(pv / vv if vv else tp)
    return out


def pivots(h, l, k=3):
    """Swing highs/lows. Each pivot j is only known at bar j+k (confirmation)."""
    ph, pl = [], []
    for j in range(k, len(h) - k):
        win_h, win_l = h[j - k:j + k + 1], l[j - k:j + k + 1]
        if h[j] == max(win_h) and h[j] > h[j - 1]:
            ph.append((j, h[j]))
        if l[j] == min(win_l) and l[j] < l[j - 1]:
            pl.append((j, l[j]))
    return ph, pl


def _nan_safe(x, f):
    """Apply f to the part of x after its leading NaNs."""
    first = next((i for i, v in enumerate(x) if not (isinstance(v, float) and math.isnan(v))), len(x))
    return [math.nan] * first + f(x[first:])


def roll_max(x, n):
    return [max(x[i - n + 1:i + 1]) if i >= n - 1 else math.nan for i in range(len(x))]


def roll_min(x, n):
    return [min(x[i - n + 1:i + 1]) if i >= n - 1 else math.nan for i in range(len(x))]


def stdev(x, n):
    out = [math.nan] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        m = sum(w) / n
        out[i] = math.sqrt(sum((v - m) ** 2 for v in w) / n)
    return out


def stochastic(h, l, c, n=14, sk=3, sd=3):
    hh, ll = roll_max(h, n), roll_min(l, n)
    raw = [math.nan if math.isnan(a) else (50.0 if a == b else 100 * (c[i] - b) / (a - b)) for i, (a, b) in enumerate(zip(hh, ll))]
    k = _nan_safe(raw, lambda v: sma(v, sk))
    d = _nan_safe(k, lambda v: sma(v, sd))
    return k, d


def cci(h, l, c, n=20):
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    m = sma(tp, n)
    out = [math.nan] * len(c)
    for i in range(n - 1, len(c)):
        md = sum(abs(v - m[i]) for v in tp[i - n + 1:i + 1]) / n
        out[i] = (tp[i] - m[i]) / (0.015 * md) if md else 0.0
    return out


def psar(h, l, step=0.02, mx=0.2):
    n = len(h)
    out, dirn = [math.nan] * n, [0] * n
    if n < 3:
        return out, dirn
    up, af = h[1] >= h[0], step
    sar, ep = (l[0], h[1]) if up else (h[0], l[1])
    for i in range(2, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(mx, af + step)
        else:
            sar = max(sar, h[i - 1], h[i - 2])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(mx, af + step)
        out[i], dirn[i] = sar, 1 if up else -1
    return out, dirn


def ichimoku(h, l, t=9, k=26, b=52):
    mid = lambda n: [(a + c) / 2 if not math.isnan(a) else math.nan for a, c in zip(roll_max(h, n), roll_min(l, n))]
    tenkan, kijun, sb = mid(t), mid(k), mid(b)
    sa = [(x + y) / 2 if not (math.isnan(x) or math.isnan(y)) else math.nan for x, y in zip(tenkan, kijun)]
    shift = lambda x: [math.nan] * k + x[:-k] if len(x) > k else [math.nan] * len(x)   # cloud plotted 26 bars ahead
    return tenkan, kijun, shift(sa), shift(sb)


def opening_range(t, h, l, minutes=15, ist=19800):
    """Per bar: (hi, lo) of the session's first `minutes`, NaN until that window has closed."""
    n = len(t)
    hi, lo = [math.nan] * n, [math.nan] * n
    day, d0, rh, rl = None, 0, -math.inf, math.inf
    secs = min((t[i] - t[i - 1] for i in range(1, min(n, 50)) if t[i] > t[i - 1]), default=300)
    for i in range(n):
        d = (t[i] + ist) // 86400
        if d != day:
            day, d0, rh, rl = d, t[i], -math.inf, math.inf
        if t[i] + secs <= d0 + minutes * 60:
            rh, rl = max(rh, h[i]), min(rl, l[i])
        elif rh > -math.inf:
            hi[i], lo[i] = rh, rl
    return hi, lo, secs


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def ema_ns(x, n):
    return _nan_safe(x, lambda v: ema(v, n))


def sma_ns(x, n):
    return _nan_safe(x, lambda v: sma(v, n))


def wma(x, n):
    out, den = [math.nan] * len(x), n * (n + 1) / 2
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if any(_isnan(v) for v in w):
            continue
        out[i] = sum(v * (k + 1) for k, v in enumerate(w)) / den
    return out


def hull(c, n=21):
    a, b = wma(c, n // 2), wma(c, n)
    raw = [2 * x - y if not (_isnan(x) or _isnan(y)) else math.nan for x, y in zip(a, b)]
    return _nan_safe(raw, lambda v: wma(v, int(math.sqrt(n))))


def roll_sum(x, n):
    out = [math.nan] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not any(_isnan(v) for v in w):
            out[i] = sum(w)
    return out


def aroon(h, l, n=25):
    up, dn = [math.nan] * len(h), [math.nan] * len(h)
    for i in range(n, len(h)):
        wh, wl = h[i - n:i + 1], l[i - n:i + 1]
        hi = max(range(n + 1), key=lambda k: (wh[k], k))      # most recent extreme wins ties
        lo = min(range(n + 1), key=lambda k: (wl[k], -k))
        up[i], dn[i] = 100.0 * hi / n, 100.0 * lo / n
    return up, dn


def vortex(h, l, c, n=14):
    vp = [math.nan] + [abs(h[i] - l[i - 1]) for i in range(1, len(c))]
    vm = [math.nan] + [abs(l[i] - h[i - 1]) for i in range(1, len(c))]
    tr = [math.nan] + true_range(h, l, c)[1:]
    sp, sm, st = roll_sum(vp, n), roll_sum(vm, n), roll_sum(tr, n)
    return ([a / t if not (_isnan(a) or _isnan(t)) and t else math.nan for a, t in zip(sp, st)],
            [a / t if not (_isnan(a) or _isnan(t)) and t else math.nan for a, t in zip(sm, st)])


def trix(c, n=15, sig=9):
    e3 = ema_ns(ema_ns(ema(c, n), n), n)
    tx = [math.nan] + [100 * (e3[i] - e3[i - 1]) / e3[i - 1] if not (_isnan(e3[i]) or _isnan(e3[i - 1])) and e3[i - 1] else math.nan
                       for i in range(1, len(c))]
    return tx, ema_ns(tx, sig)


def tsi(c, r=25, s_=13, sig=7):
    m = [0.0] + [c[i] - c[i - 1] for i in range(1, len(c))]
    num, den = ema_ns(ema(m, r), s_), ema_ns(ema([abs(v) for v in m], r), s_)
    t = [100 * a / b if not (_isnan(a) or _isnan(b)) and b else math.nan for a, b in zip(num, den)]
    return t, ema_ns(t, sig)


def money_flow(h, l, c, v, n_cmf=20, n_mfi=14):
    mfm = [((cc - ll) - (hh - cc)) / (hh - ll) if hh > ll else 0.0 for hh, ll, cc in zip(h, l, c)]
    mfv = [a * b for a, b in zip(mfm, v)]
    sv, smfv = roll_sum(v, n_cmf), roll_sum(mfv, n_cmf)
    cmf = [a / b if not (_isnan(a) or _isnan(b)) and b else math.nan for a, b in zip(smfv, sv)]
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    mfi = [math.nan] * len(c)
    for i in range(n_mfi, len(c)):
        pos = sum(tp[j] * v[j] for j in range(i - n_mfi + 1, i + 1) if tp[j] > tp[j - 1])
        neg = sum(tp[j] * v[j] for j in range(i - n_mfi + 1, i + 1) if tp[j] < tp[j - 1])
        if pos + neg > 0:
            mfi[i] = 100.0 if neg == 0 else 100 - 100 / (1 + pos / neg)
    obv, acc = [], 0.0
    for i in range(len(c)):
        if i:
            acc += v[i] if c[i] > c[i - 1] else -v[i] if c[i] < c[i - 1] else 0
        obv.append(acc)
    return cmf, mfi, obv


def chop(h, l, c, n=14):
    tr = true_range(h, l, c)
    st, hh, ll = roll_sum(tr, n), roll_max(h, n), roll_min(l, n)
    return [100 * math.log10(a / (b - d)) / math.log10(n) if not _isnan(a) and not _isnan(b) and b > d and a > 0 else math.nan
            for a, b, d in zip(st, hh, ll)]


def heikin_ashi(o, h, l, c):
    hc = [(a + b + d + e) / 4 for a, b, d, e in zip(o, h, l, c)]
    ho = [(o[0] + c[0]) / 2] if o else []
    for i in range(1, len(c)):
        ho.append((ho[i - 1] + hc[i - 1]) / 2)
    return ho, hc


def chandelier(h, l, c, atr_, n=22, mult=3.0):
    hh, ll = roll_max(h, n), roll_min(l, n)
    ls = [a - mult * t if not (_isnan(a) or _isnan(t)) else math.nan for a, t in zip(hh, atr_)]
    ss = [a + mult * t if not (_isnan(a) or _isnan(t)) else math.nan for a, t in zip(ll, atr_)]
    d, out = 1, [0] * len(c)
    for i in range(1, len(c)):
        if not _isnan(ss[i - 1]) and c[i] > ss[i - 1]:
            d = 1
        elif not _isnan(ls[i - 1]) and c[i] < ls[i - 1]:
            d = -1
        out[i] = d if not _isnan(ls[i]) else 0
    return ls, ss, out


class Series:
    """Bars + every indicator, computed once (causal)."""

    def __init__(self, bars, intraday=True):
        self.t = [int(b[0]) for b in bars]
        self.o = [float(b[1]) for b in bars]
        self.h = [float(b[2]) for b in bars]
        self.l = [float(b[3]) for b in bars]
        self.c = [float(b[4]) for b in bars]
        self.v = [float(b[5] or 0) for b in bars]
        self.n = len(bars)
        self.intraday = intraday
        c, h, l = self.c, self.h, self.l
        self.ema5, self.ema8, self.ema13 = ema(c, 5), ema(c, 8), ema(c, 13)
        self.ema10, self.ema21 = ema(c, 10), ema(c, 21)
        self.sma50, self.sma200 = sma(c, 50), sma(c, 200)
        self.ema50 = ema(c, 50)
        self.rsi = rsi(c)
        self.macd, self.macd_sig, self.macd_hist = macd(c)
        self.pdi, self.mdi, self.adx = dmi(h, l, c)
        self.tr = true_range(h, l, c)
        self.atr = rma(self.tr, 14)
        self.st, self.st_dir = supertrend(h, l, c, rma(self.tr, 10), 3.0)
        self.vol20 = sma(self.v, 20)
        self.rng20 = sma([a - b for a, b in zip(h, l)], 20)
        self.vwap = vwap_intraday(self.t, h, l, c, self.v) if intraday else [math.nan] * self.n
        self.k = 3
        self.ph, self.pl = pivots(h, l, self.k)
        # extra systems
        self.stk, self.std = stochastic(h, l, c)
        self.cci = cci(h, l, c)
        self.bb_mid = sma(c, 20)
        sd = stdev(c, 20)
        self.bb_up = [m + 2 * d if not math.isnan(m) else math.nan for m, d in zip(self.bb_mid, sd)]
        self.bb_lo = [m - 2 * d if not math.isnan(m) else math.nan for m, d in zip(self.bb_mid, sd)]
        e20 = ema(c, 20)
        self.kc_up = [m + 1.5 * a if not (math.isnan(m) or math.isnan(a)) else math.nan for m, a in zip(e20, self.atr)]
        self.kc_lo = [m - 1.5 * a if not (math.isnan(m) or math.isnan(a)) else math.nan for m, a in zip(e20, self.atr)]
        self.sar, self.sar_dir = psar(h, l)
        self.tenkan, self.kijun, self.span_a, self.span_b = ichimoku(h, l)
        self.hh55, self.ll55 = roll_max(h, 55), roll_min(l, 55)
        if intraday:
            self.orb_hi, self.orb_lo, self.secs = opening_range(self.t, h, l)
        else:
            self.orb_hi = self.orb_lo = [math.nan] * self.n
            self.secs = 86400
        # indicators from the ta / finta / TA-Lib family
        self.aroon_up, self.aroon_dn = aroon(h, l)
        self.vi_p, self.vi_m = vortex(h, l, c)
        self.trix, self.trix_sig = trix(c)
        self.tsi, self.tsi_sig = tsi(c)
        med = [(a + b) / 2 for a, b in zip(h, l)]
        self.ao = [a - b if not (_isnan(a) or _isnan(b)) else math.nan for a, b in zip(sma(med, 5), sma(med, 34))]
        self.cmf, self.mfi, self.obv = money_flow(h, l, c, self.v)
        self.obv_ema = ema(self.obv, 20)
        self.has_vol = any(x > 0 for x in self.v[-50:])
        hh14, ll14 = roll_max(h, 14), roll_min(l, 14)
        self.willr = [-100 * (a - cc) / (a - b) if not _isnan(a) and a > b else math.nan for a, b, cc in zip(hh14, ll14, c)]
        self.hma = hull(c, 21)
        self.ema13 = ema(c, 13)
        self.bull_power = [hh - e if not _isnan(e) else math.nan for hh, e in zip(h, self.ema13)]
        self.bear_power = [ll - e if not _isnan(e) else math.nan for ll, e in zip(l, self.ema13)]
        self.chop = chop(h, l, c)
        self.rsi2 = rsi(c, 2)
        self.sma5 = sma(c, 5)
        self.ha_o, self.ha_c = heikin_ashi(self.o, h, l, c)
        self.ch_long, self.ch_short, self.ch_dir = chandelier(h, l, c, self.atr)
        # classic floor-trader pivots from the previous session (intraday only)
        self.piv = [None] * self.n
        if intraday:
            day, cur, prev = None, None, None
            for i in range(self.n):
                d = (self.t[i] + 19800) // 86400
                if d != day:
                    prev, day = cur, d
                    cur = [h[i], l[i], c[i]]
                else:
                    cur[0], cur[1], cur[2] = max(cur[0], h[i]), min(cur[1], l[i]), c[i]
                if prev:
                    P_ = (prev[0] + prev[1] + prev[2]) / 3
                    self.piv[i] = {"P": P_, "S1": 2 * P_ - prev[0], "R1": 2 * P_ - prev[1],
                                   "S2": P_ - (prev[0] - prev[1]), "R2": P_ + (prev[0] - prev[1])}


def _ok(*xs):
    return all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in xs)


# ------------------------------------------------------------------ catalogue (shown in the UI)
CATALOGUE = {
    # bias (direction / regime)
    "trend": ("Trend: golden / death cross", "SMA50 above SMA200 = bull regime (golden cross), below = bear (death cross). Falls back to EMA21 vs EMA50 on short history.", "CFI"),
    "fib": ("EMA 5 · 8 · 13 stack", "5 > 8 > 13 and fanning out = strong trend; tangled = range.", "CFI"),
    "adx": ("ADX / DMI regime", "ADX > 25 = trending in the direction of the stronger DI; ADX < 20 = range (breakouts down-weighted).", "CFI (Wilder)"),
    "macd": ("MACD 12/26/9", "MACD above signal and histogram rising = upside momentum.", "CFI (Appel)"),
    "rsi": ("RSI 14", "Above 50 = buyers in control, below 50 = sellers.", "CFI"),
    "supertrend": ("Supertrend 10 × 3", "ATR trailing line flips with the trend.", "Pine example"),
    "vwap": ("VWAP (intraday)", "Price above session VWAP = intraday buyers in control.", "CFI"),
    # triggers (timing)
    "double_bottom": ("Double bottom breakout", "Two lows at the same support, close above the middle peak. Target = height added to the breakout.", "Fidelity"),
    "double_top": ("Double top breakdown", "Two peaks at the same resistance, close below the middle trough. Target = height subtracted.", "Fidelity"),
    "triple_bottom": ("Triple bottom breakout", "Three lows at one support, close above the peaks between them.", "Fidelity"),
    "triple_top": ("Triple top breakdown", "Three peaks at one resistance, close below the troughs between them.", "Fidelity"),
    "hs_bottom": ("Inverse head & shoulders", "Head below two similar shoulders; close above the neckline.", "Fidelity"),
    "hs_top": ("Head & shoulders top", "Head above two similar shoulders; close below the neckline (lowest failure rate).", "Fidelity"),
    "rect_up": ("Rectangle breakout ↑", "Price boxed between support and resistance, then closes above. Target = box height.", "Fidelity"),
    "rect_down": ("Rectangle breakdown ↓", "Close below the box support. Target = box height.", "Fidelity"),
    "tri_asc": ("Ascending triangle ↑", "Flat resistance + rising lows, close above resistance.", "Fidelity / CFI"),
    "tri_desc": ("Descending triangle ↓", "Flat support + falling highs, close below support.", "Fidelity / CFI"),
    "tri_sym_up": ("Symmetrical triangle ↑", "Converging trend lines, close above the upper line.", "Fidelity / CFI"),
    "tri_sym_down": ("Symmetrical triangle ↓", "Converging trend lines, close below the lower line.", "Fidelity / CFI"),
    "cup_handle": ("Cup & handle", "Rounded base, two lips, small handle; close above the right lip.", "Fidelity"),
    "donchian_up": ("10-bar high breakout", "Buy a new 10-bar high, only with the trend.", "CFI"),
    "donchian_down": ("10-bar low breakdown", "Sell a new 10-bar low, only with the trend.", "CFI"),
    "gap_up": ("Gap up that holds", "Opens above the prior high and closes higher.", "Fidelity"),
    "gap_down": ("Gap down that holds", "Opens below the prior low and closes lower.", "Fidelity"),
    "nr4_up": ("NR4 / inside bar ↑", "Low-volatility squeeze broken to the upside.", "Fidelity"),
    "nr4_down": ("NR4 / inside bar ↓", "Low-volatility squeeze broken to the downside.", "Fidelity"),
    "pipe_bottom": ("Pipe bottom", "Two long bars at the same low after a decline, second closes in its upper half.", "Fidelity"),
    "pin_bull": ("Bullish pin bar / hammer", "Long lower tail (≥2× body), closes near the top, stretched below EMA10/21.", "CFI / Fidelity"),
    "pin_bear": ("Bearish pin bar / shooting star", "Long upper tail (≥2× body), closes near the bottom, stretched above EMA10/21.", "CFI / Fidelity"),
    "engulf_bull": ("Bullish engulfing", "White body completely engulfs the prior black body.", "Fidelity"),
    "engulf_bear": ("Bearish engulfing", "Black body completely engulfs the prior white body.", "Fidelity"),
    "piercing": ("Piercing line", "After a black bar, a white bar opens lower and closes above its midpoint.", "Fidelity"),
    "dark_cloud": ("Dark cloud cover", "After a white bar, a black bar opens higher and closes below its midpoint.", "Fidelity"),
    "harami_bull": ("Bullish harami", "Small white body inside a large black body (weak, either-way pattern).", "Fidelity"),
    "harami_bear": ("Bearish harami", "Small black body inside a large white body (weak, either-way pattern).", "Fidelity"),
    "dragonfly": ("Dragonfly doji", "Open = close at the high with a long lower tail: rejection of lower prices.", "CFI"),
    "gravestone": ("Gravestone doji", "Open = close at the low with a long upper tail: rejection of higher prices.", "CFI"),
    "golden_cross": ("Golden cross event", "SMA50 crosses above SMA200 on this bar.", "CFI"),
    "death_cross": ("Death cross event", "SMA50 crosses below SMA200 on this bar.", "CFI"),
    "ema_cross_up": ("EMA 5 crosses above 13", "5-8-13 strategy buy signal.", "CFI"),
    "ema_cross_down": ("EMA 5 crosses below 13", "5-8-13 strategy sell signal.", "CFI"),
    "macd_cross_up": ("MACD bullish crossover", "MACD crosses above its signal line.", "CFI"),
    "macd_cross_down": ("MACD bearish crossover", "MACD crosses below its signal line.", "CFI"),
    # more candlesticks (Nison / Bulkowski)
    "morning_star": ("Morning star", "Long black bar, small-bodied star below it, then a white bar closing above the first bar's midpoint.", "Nison / Bulkowski"),
    "evening_star": ("Evening star", "Long white bar, small-bodied star above it, then a black bar closing below the first bar's midpoint.", "Nison / Bulkowski"),
    "three_soldiers": ("Three white soldiers", "Three long white bars, each opening inside the prior body and closing at a new high.", "Nison / Bulkowski"),
    "three_crows": ("Three black crows", "Three long black bars, each opening inside the prior body and closing at a new low.", "Nison / Bulkowski"),
    "tweezer_bottom": ("Tweezer bottom", "Two bars with matching lows after a decline, the second one white.", "Nison"),
    "tweezer_top": ("Tweezer top", "Two bars with matching highs after a rise, the second one black.", "Nison"),
    "three_inside_up": ("Three inside up", "Bullish harami confirmed by a third bar closing above the first bar's open.", "Nison / Bulkowski"),
    "three_inside_down": ("Three inside down", "Bearish harami confirmed by a third bar closing below the first bar's open.", "Nison / Bulkowski"),
    "three_outside_up": ("Three outside up", "Bullish engulfing confirmed by a higher close on the next bar.", "Nison / Bulkowski"),
    "three_outside_down": ("Three outside down", "Bearish engulfing confirmed by a lower close on the next bar.", "Nison / Bulkowski"),
    "kicker_bull": ("Bullish kicker", "Black bar followed by a white bar that opens above it: a sharp sentiment flip.", "Nison"),
    "kicker_bear": ("Bearish kicker", "White bar followed by a black bar that opens below it: a sharp sentiment flip.", "Nison"),
    "rising_three": ("Rising three methods", "Long white bar, three small bars holding inside it, then a white bar to a new close high (continuation).", "Nison"),
    "falling_three": ("Falling three methods", "Long black bar, three small bars holding inside it, then a black bar to a new close low (continuation).", "Nison"),
    "marubozu_bull": ("White marubozu", "Large white bar with almost no wicks, closing on its high, in an uptrend.", "Nison"),
    "marubozu_bear": ("Black marubozu", "Large black bar with almost no wicks, closing on its low, in a downtrend.", "Nison"),
    "inv_hammer": ("Inverted hammer", "After a decline, small body at the low with a long upper tail (needs confirmation, weak).", "Nison"),
    "hanging_man": ("Hanging man", "After a rise, small body at the high with a long lower tail (weak, needs confirmation).", "Nison / Fidelity"),
    # more chart patterns (Bulkowski)
    "flag_bull": ("Bull flag / pennant", "Sharp pole up (≥3 ATR), tight pause drifting sideways or down, then a close above the pause. Target = pole length.", "Bulkowski / CFI"),
    "flag_bear": ("Bear flag / pennant", "Sharp pole down, tight pause, then a close below it. Target = pole length.", "Bulkowski / CFI"),
    "wedge_falling": ("Falling wedge ↑", "Both trend lines fall and converge, then price closes above the upper line.", "Bulkowski"),
    "wedge_rising": ("Rising wedge ↓", "Both trend lines rise and converge, then price closes below the lower line.", "Bulkowski"),
    # momentum / oscillator systems
    "rsi_os": ("RSI back above 30", "RSI leaves oversold territory: selling pressure exhausted.", "Wilder"),
    "rsi_ob": ("RSI back below 70", "RSI leaves overbought territory: buying pressure exhausted.", "Wilder"),
    "rsi_div_bull": ("Bullish RSI divergence", "Price makes a lower low but RSI makes a higher low.", "Wilder / CFI"),
    "rsi_div_bear": ("Bearish RSI divergence", "Price makes a higher high but RSI makes a lower high.", "Wilder / CFI"),
    "macd_div_bull": ("Bullish MACD divergence", "Price makes a lower low but MACD makes a higher low.", "Appel"),
    "macd_div_bear": ("Bearish MACD divergence", "Price makes a higher high but MACD makes a lower high.", "Appel"),
    "stoch_up": ("Stochastic cross up < 20", "%K crosses above %D in the oversold zone.", "Lane"),
    "stoch_down": ("Stochastic cross down > 80", "%K crosses below %D in the overbought zone.", "Lane"),
    "cci_up": ("CCI back above −100", "CCI recovers from an oversold extreme.", "Lambert"),
    "cci_down": ("CCI back below +100", "CCI falls back from an overbought extreme.", "Lambert"),
    "bb_revert_up": ("Bollinger re-entry ↑", "Close back inside the lower band after closing outside it. Target = middle band.", "Bollinger"),
    "bb_revert_down": ("Bollinger re-entry ↓", "Close back inside the upper band after closing outside it. Target = middle band.", "Bollinger"),
    # volatility / breakout systems
    "squeeze_up": ("Volatility squeeze ↑", "Bollinger Bands contract inside the Keltner Channel, then price closes above the upper band.", "Carter (TTM squeeze)"),
    "squeeze_down": ("Volatility squeeze ↓", "Bands contract inside Keltner, then price closes below the lower band.", "Carter (TTM squeeze)"),
    "orb_up": ("Opening-range breakout ↑", "Intraday: close above the high of the first 15 minutes.", "Crabel / Toby"),
    "orb_down": ("Opening-range breakdown ↓", "Intraday: close below the low of the first 15 minutes.", "Crabel / Toby"),
    "high55_up": ("55-bar high breakout", "Turtle system 2: close at a new 55-bar high.", "Turtle rules"),
    "low55_down": ("55-bar low breakdown", "Turtle system 2: close at a new 55-bar low.", "Turtle rules"),
    # trend-following entries
    "st_flip_up": ("Supertrend turns up", "Supertrend 10×3 flips from down to up.", "Pine classic"),
    "st_flip_down": ("Supertrend turns down", "Supertrend 10×3 flips from up to down.", "Pine classic"),
    "psar_up": ("Parabolic SAR flip ↑", "SAR dots flip below price.", "Wilder"),
    "psar_down": ("Parabolic SAR flip ↓", "SAR dots flip above price.", "Wilder"),
    "kumo_up": ("Ichimoku cloud breakout ↑", "Close above the cloud with Tenkan above Kijun.", "Hosoda"),
    "kumo_down": ("Ichimoku cloud breakdown ↓", "Close below the cloud with Tenkan below Kijun.", "Hosoda"),
    "pullback_up": ("Trend pullback to EMA21 ↑", "In an uptrend, price dips to EMA21 and closes back above the prior bar's high.", "CFI / Elder"),
    "pullback_down": ("Trend pullback to EMA21 ↓", "In a downtrend, price rallies to EMA21 and closes back below the prior bar's low.", "CFI / Elder"),
    "vwap_up": ("VWAP reclaim on volume", "Intraday: close crosses above VWAP on above-average volume.", "CFI"),
    "vwap_down": ("VWAP loss on volume", "Intraday: close crosses below VWAP on above-average volume.", "CFI"),
    # extra bias filters
    "manual": ("Manual entry (Buy now)", "You pressed Buy now: the bot bought at market and manages the exit by the rules.", "You"),
    "cloud": ("Ichimoku cloud", "Price above the cloud = bullish, below = bearish, inside = neutral.", "Hosoda"),
    "psar": ("Parabolic SAR", "SAR below price = up, above = down.", "Wilder"),
    "aroon": ("Aroon 25", "Aroon Up near 100 and above Aroon Down = fresh highs dominate (uptrend).", "Chande · ta / finta"),
    "vortex": ("Vortex 14", "VI+ above VI- = upward trend movement dominates.", "Botes & Siepman · ta"),
    "flow": ("Money flow (CMF + MFI)", "Chaikin Money Flow above 0 and MFI above 50 = volume-weighted buying.", "Chaikin / Quong · ta"),
    "obv": ("On-balance volume", "OBV above its 20-EMA = volume is flowing in.", "Granville · ta"),
    "hull": ("Hull MA 21", "Rising Hull moving average = short-term trend up, with little lag.", "Alan Hull · finta"),
    "elder": ("Elder Ray", "Bull power > 0 and bear power rising = buyers stronger than the 13-EMA consensus.", "Elder"),
    "ha": ("Heikin-Ashi trend", "Green Heikin-Ashi candles = smoothed trend up.", "Heikin-Ashi repos"),
    # TA-Lib candlesticks with positive Bulkowski test results
    "three_line_strike_bull": ("Three-line strike ↑", "Three falling black bars, then a white bar that opens lower and closes above the first one's open. Bulkowski: reverses up ~84%.", "TA-Lib CDL3LINESTRIKE · Bulkowski"),
    "three_line_strike_bear": ("Three-line strike ↓", "Three rising white bars, then a black bar that opens higher and closes below the first one's open.", "TA-Lib CDL3LINESTRIKE · Bulkowski"),
    "abandoned_baby_bull": ("Abandoned baby ↑", "Black bar, doji gapping below it, white bar gapping back up: an island reversal.", "TA-Lib CDLABANDONEDBABY · Nison"),
    "abandoned_baby_bear": ("Abandoned baby ↓", "White bar, doji gapping above it, black bar gapping back down.", "TA-Lib CDLABANDONEDBABY · Nison"),
    "belt_hold_bull": ("Bullish belt hold", "After a decline, a tall white bar that opens on its low.", "TA-Lib CDLBELTHOLD · Nison"),
    "belt_hold_bear": ("Bearish belt hold", "After a rise, a tall black bar that opens on its high.", "TA-Lib CDLBELTHOLD · Nison"),
    "hikkake_bull": ("Hikkake ↑ (failed breakdown)", "Inside bar, a false break below it, then a close back above the inside bar's high.", "TA-Lib CDLHIKKAKE · Chesler"),
    "hikkake_bear": ("Hikkake ↓ (failed breakout)", "Inside bar, a false break above it, then a close back below the inside bar's low.", "TA-Lib CDLHIKKAKE · Chesler"),
    # chart / breakout
    "vcp": ("Volatility contraction (VCP)", "Uptrend with 2-4 pullbacks, each shallower than the last, then a close above the final pivot high.", "Minervini · stock-pattern repos"),
    "nr7_up": ("NR7 breakout ↑", "Narrowest range of the last 7 bars, broken to the upside.", "Crabel"),
    "nr7_down": ("NR7 breakdown ↓", "Narrowest range of the last 7 bars, broken to the downside.", "Crabel"),
    # smart money concepts
    "bos_up": ("Break of structure ↑", "In an up-structure (higher highs and lows), a close above the last swing high: trend continues.", "Smart-money-concept repos"),
    "bos_down": ("Break of structure ↓", "In a down-structure, a close below the last swing low: trend continues.", "Smart-money-concept repos"),
    "choch_up": ("Change of character ↑", "In a down-structure, the first close above the last lower high: possible trend change.", "Smart-money-concept repos"),
    "choch_down": ("Change of character ↓", "In an up-structure, the first close below the last higher low: possible trend change.", "Smart-money-concept repos"),
    "fvg_up": ("Bullish fair-value-gap retest", "Price dips into an unfilled up-gap (a 3-bar imbalance) and closes back above it.", "Smart-money-concept repos"),
    "fvg_down": ("Bearish fair-value-gap retest", "Price rallies into an unfilled down-gap and closes back below it.", "Smart-money-concept repos"),
    # more momentum systems
    "aroon_up": ("Aroon bullish cross", "Aroon Up crosses above Aroon Down and is ≥ 70.", "Chande · ta"),
    "aroon_down": ("Aroon bearish cross", "Aroon Down crosses above Aroon Up and is ≥ 70.", "Chande · ta"),
    "vortex_up": ("Vortex bullish cross", "VI+ crosses above VI-.", "ta"),
    "vortex_down": ("Vortex bearish cross", "VI- crosses above VI+.", "ta"),
    "trix_up": ("TRIX signal cross ↑", "Triple-smoothed momentum crosses above its signal line.", "Hutson · ta"),
    "trix_down": ("TRIX signal cross ↓", "Triple-smoothed momentum crosses below its signal line.", "Hutson · ta"),
    "tsi_up": ("TSI cross ↑ (below 0)", "True Strength Index crosses above its signal from the negative side.", "Blau · ta"),
    "tsi_down": ("TSI cross ↓ (above 0)", "True Strength Index crosses below its signal from the positive side.", "Blau · ta"),
    "ao_up": ("Awesome Oscillator above 0", "5/34 median-price momentum turns positive.", "Bill Williams · ta"),
    "ao_down": ("Awesome Oscillator below 0", "5/34 median-price momentum turns negative.", "Bill Williams · ta"),
    "mfi_os": ("MFI back above 20", "Volume-weighted RSI leaves oversold.", "Quong & Soudack · ta"),
    "mfi_ob": ("MFI back below 80", "Volume-weighted RSI leaves overbought.", "Quong & Soudack · ta"),
    "willr_os": ("Williams %R back above −80", "Leaves the oversold zone.", "Larry Williams · ta"),
    "willr_ob": ("Williams %R back below −20", "Leaves the overbought zone.", "Larry Williams · ta"),
    "rsi2_dip": ("Connors RSI-2 dip", "Above the 200-SMA, 2-period RSI below 10: buy the short-term dip, exit near the 5-SMA.", "Larry Connors"),
    "rsi2_pop": ("Connors RSI-2 pop", "Below the 200-SMA, 2-period RSI above 90: sell the short-term pop.", "Larry Connors"),
    # more trend entries
    "hull_up": ("Hull MA turns up", "Hull moving average changes slope from down to up.", "Alan Hull · finta"),
    "hull_down": ("Hull MA turns down", "Hull moving average changes slope from up to down.", "Alan Hull · finta"),
    "ha_up": ("Heikin-Ashi turns green", "First green Heikin-Ashi candle after three or more red ones.", "Heikin-Ashi repos"),
    "ha_down": ("Heikin-Ashi turns red", "First red Heikin-Ashi candle after three or more green ones.", "Heikin-Ashi repos"),
    "chand_up": ("Chandelier exit flips up", "Close breaks above the 22-bar low + 3 ATR line.", "Chuck LeBeau · Chandelier-Exit repos"),
    "chand_down": ("Chandelier exit flips down", "Close breaks below the 22-bar high − 3 ATR line.", "Chuck LeBeau · Chandelier-Exit repos"),
    # volume
    "obv_up": ("OBV breakout ↑", "On-balance volume hits a new 20-bar high while price is above EMA21: accumulation.", "Granville · ta"),
    "obv_down": ("OBV breakdown ↓", "On-balance volume hits a new 20-bar low while price is below EMA21: distribution.", "Granville · ta"),
    "cmf_up": ("Chaikin money flow turns positive", "CMF crosses above +0.05.", "Chaikin · ta"),
    "cmf_down": ("Chaikin money flow turns negative", "CMF crosses below −0.05.", "Chaikin · ta"),
    "climax_bull": ("Selling climax", "After a decline, volume ≥ 2.5× average with a long lower tail and a close in the upper half.", "Wyckoff / Fidelity"),
    "news": ("News sentiment (AI-rated)", "Recent headlines on this stock: sentiment × impact, fading with time (bad news fades slower). Index/macro news counts a little as market mood.", "Tetlock 2007 · Heston & Sinha 2017"),
    "three_valleys": ("Three rising valleys", "Three swing lows, each higher than the last, then a close above the peaks between them.", "Bulkowski"),
    "three_peaks": ("Three falling peaks", "Three swing highs, each lower than the last, then a close below the valleys between them.", "Bulkowski"),
    "darvas_up": ("Darvas box breakout", "A new high that held for 3+ bars forms the box top; a close above it is the buy.", "Nicolas Darvas"),
    "darvas_down": ("Darvas box breakdown", "A low that held for 3+ bars forms the box floor; a close below it is the sell.", "Nicolas Darvas"),
    "htf": ("High-tight flag", "Price nearly doubles, pauses with a shallow (<25%) pullback, then breaks out. Daily candles only.", "Bulkowski (top-ranked pattern)"),
    "island_bull": ("Island bottom", "Gap down, a few bars stranded below, then a gap back up: trapped sellers.", "Bulkowski / Edwards & Magee"),
    "island_bear": ("Island top", "Gap up, a few bars stranded above, then a gap back down: trapped buyers.", "Bulkowski / Edwards & Magee"),
    "high52_up": ("52-week high breakout", "Close at a new 250-bar high (daily candles).", "O'Neil / momentum research"),
    "low52_down": ("52-week low breakdown", "Close at a new 250-bar low (daily candles).", "Momentum research"),
    "outside_rev_bull": ("Bullish key reversal", "After a decline, an outside bar takes out the prior low then closes above the prior high.", "Bulkowski (outside day)"),
    "outside_rev_bear": ("Bearish key reversal", "After a rise, an outside bar takes out the prior high then closes below the prior low.", "Bulkowski (outside day)"),
    "pivot_bounce": ("Pivot-point bounce", "Intraday: first test of yesterday's pivot / S1 / S2 holds and closes back above it.", "Floor-trader pivots"),
    "pivot_reject": ("Pivot-point rejection", "Intraday: first test of yesterday's pivot / R1 / R2 fails and closes back below it.", "Floor-trader pivots"),
    "fib_bounce": ("Fibonacci 61.8% bounce", "In an up-swing, price pulls back into the 61.8-65% 'golden pocket' and closes back up.", "Fibonacci retracement"),
    "fib_reject": ("Fibonacci 61.8% rejection", "In a down-swing, price rallies into the 61.8-65% zone and closes back down.", "Fibonacci retracement"),
    "climax_bear": ("Buying climax", "After a rise, volume ≥ 2.5× average with a long upper tail and a close in the lower half.", "Wyckoff / Fidelity"),
}

# base strength of each trigger (scaled 0..1), informed by the performance notes in the Fidelity deck
TRIGGER_W = {
    "hs_top": 0.9, "hs_bottom": 0.8, "rect_up": 0.85, "rect_down": 0.75, "tri_asc": 0.75, "tri_desc": 0.75,
    "tri_sym_up": 0.75, "tri_sym_down": 0.7, "double_bottom": 0.75, "double_top": 0.75, "triple_bottom": 0.7,
    "triple_top": 0.7, "cup_handle": 0.7, "pipe_bottom": 0.7, "donchian_up": 0.6, "donchian_down": 0.6,
    "gap_up": 0.55, "gap_down": 0.55, "nr4_up": 0.5, "nr4_down": 0.5, "pin_bull": 0.65, "pin_bear": 0.65,
    "engulf_bull": 0.55, "engulf_bear": 0.6, "piercing": 0.5, "dark_cloud": 0.5, "harami_bull": 0.3,
    "harami_bear": 0.3, "dragonfly": 0.4, "gravestone": 0.4, "golden_cross": 0.6, "death_cross": 0.6,
    "ema_cross_up": 0.5, "ema_cross_down": 0.5, "macd_cross_up": 0.45, "macd_cross_down": 0.45,
    # Bulkowski: morning/evening star & black crows reverse ~70-78%; wedges/pennants/inverted hammer rank poorly
    "morning_star": 0.7, "evening_star": 0.7, "three_soldiers": 0.6, "three_crows": 0.65, "tweezer_bottom": 0.4,
    "tweezer_top": 0.4, "three_inside_up": 0.55, "three_inside_down": 0.55, "three_outside_up": 0.6,
    "three_outside_down": 0.6, "kicker_bull": 0.65, "kicker_bear": 0.65, "rising_three": 0.5, "falling_three": 0.5,
    "marubozu_bull": 0.4, "marubozu_bear": 0.4, "inv_hammer": 0.3, "hanging_man": 0.3,
    "flag_bull": 0.65, "flag_bear": 0.6, "wedge_falling": 0.5, "wedge_rising": 0.5,
    "rsi_os": 0.4, "rsi_ob": 0.4, "rsi_div_bull": 0.6, "rsi_div_bear": 0.6, "macd_div_bull": 0.55, "macd_div_bear": 0.55,
    "stoch_up": 0.4, "stoch_down": 0.4, "cci_up": 0.4, "cci_down": 0.4, "bb_revert_up": 0.45, "bb_revert_down": 0.45,
    "squeeze_up": 0.6, "squeeze_down": 0.6, "orb_up": 0.55, "orb_down": 0.55, "high55_up": 0.6, "low55_down": 0.6,
    "st_flip_up": 0.5, "st_flip_down": 0.5, "psar_up": 0.4, "psar_down": 0.4, "kumo_up": 0.55, "kumo_down": 0.55,
    "pullback_up": 0.6, "pullback_down": 0.6, "vwap_up": 0.45, "vwap_down": 0.45,
    "three_line_strike_bull": 0.75, "three_line_strike_bear": 0.55, "abandoned_baby_bull": 0.6, "abandoned_baby_bear": 0.6,
    "belt_hold_bull": 0.4, "belt_hold_bear": 0.4, "hikkake_bull": 0.5, "hikkake_bear": 0.5,
    "vcp": 0.7, "nr7_up": 0.5, "nr7_down": 0.5,
    "bos_up": 0.55, "bos_down": 0.55, "choch_up": 0.5, "choch_down": 0.5, "fvg_up": 0.5, "fvg_down": 0.5,
    "aroon_up": 0.4, "aroon_down": 0.4, "vortex_up": 0.4, "vortex_down": 0.4, "trix_up": 0.4, "trix_down": 0.4,
    "tsi_up": 0.45, "tsi_down": 0.45, "ao_up": 0.4, "ao_down": 0.4, "mfi_os": 0.4, "mfi_ob": 0.4,
    "willr_os": 0.35, "willr_ob": 0.35, "rsi2_dip": 0.55, "rsi2_pop": 0.55,
    "hull_up": 0.4, "hull_down": 0.4, "ha_up": 0.45, "ha_down": 0.45, "chand_up": 0.5, "chand_down": 0.5,
    "obv_up": 0.45, "obv_down": 0.45, "cmf_up": 0.4, "cmf_down": 0.4, "climax_bull": 0.5, "climax_bear": 0.5,
    "three_valleys": 0.65, "three_peaks": 0.6, "darvas_up": 0.55, "darvas_down": 0.5, "htf": 0.8, "island_bull": 0.55,
    "island_bear": 0.55, "high52_up": 0.6, "low52_down": 0.55, "outside_rev_bull": 0.5, "outside_rev_bear": 0.5,
    "pivot_bounce": 0.45, "pivot_reject": 0.45, "fib_bounce": 0.55, "fib_reject": 0.55,
}
BREAKOUTS = {"rect_up", "rect_down", "tri_asc", "tri_desc", "tri_sym_up", "tri_sym_down", "donchian_up", "donchian_down",
             "double_bottom", "double_top", "triple_bottom", "triple_top", "cup_handle", "nr4_up", "nr4_down",
             "flag_bull", "flag_bear", "wedge_falling", "wedge_rising", "squeeze_up", "squeeze_down", "orb_up", "orb_down",
             "high55_up", "low55_down", "vcp", "nr7_up", "nr7_down", "bos_up", "bos_down", "three_valleys", "three_peaks",
             "darvas_up", "darvas_down", "htf", "high52_up", "low52_down"}
MEAN_REVERSION = {"bb_revert_up", "bb_revert_down", "rsi_os", "rsi_ob", "stoch_up", "stoch_down", "cci_up", "cci_down",
                  "mfi_os", "mfi_ob", "willr_os", "willr_ob", "rsi2_dip", "rsi2_pop", "climax_bull", "climax_bear"}
REVERSAL_UP = {"island_bull", "outside_rev_bull", "pivot_bounce", "fib_bounce", "three_line_strike_bull", "abandoned_baby_bull", "hikkake_bull", "choch_up", "fvg_up", "pin_bull", "engulf_bull", "piercing", "hs_bottom", "double_bottom", "dragonfly", "morning_star", "three_outside_up",
               "three_inside_up", "tweezer_bottom", "kicker_bull", "rsi_div_bull", "macd_div_bull", "pullback_up"}
REVERSAL_DOWN = {"island_bear", "outside_rev_bear", "pivot_reject", "fib_reject", "three_line_strike_bear", "abandoned_baby_bear", "hikkake_bear", "choch_down", "fvg_down", "pin_bear", "engulf_bear", "dark_cloud", "hs_top", "double_top", "gravestone", "evening_star", "three_outside_down",
                 "three_inside_down", "tweezer_top", "kicker_bear", "rsi_div_bear", "macd_div_bear", "pullback_down"}

GROUPS = {  # UI toggles -> members
    "chart": ["double_bottom", "double_top", "triple_bottom", "triple_top", "hs_bottom", "hs_top", "rect_up", "rect_down",
              "tri_asc", "tri_desc", "tri_sym_up", "tri_sym_down", "cup_handle", "pipe_bottom", "flag_bull", "flag_bear",
              "wedge_falling", "wedge_rising", "vcp", "three_valleys", "three_peaks", "darvas_up", "darvas_down", "htf",
              "island_bull", "island_bear"],
    "breakout": ["donchian_up", "donchian_down", "gap_up", "gap_down", "nr4_up", "nr4_down", "squeeze_up", "squeeze_down",
                 "orb_up", "orb_down", "high55_up", "low55_down", "nr7_up", "nr7_down", "high52_up", "low52_down"],
    "candles": ["pin_bull", "pin_bear", "engulf_bull", "engulf_bear", "piercing", "dark_cloud", "harami_bull", "harami_bear",
                "dragonfly", "gravestone", "morning_star", "evening_star", "three_soldiers", "three_crows", "tweezer_bottom",
                "tweezer_top", "three_inside_up", "three_inside_down", "three_outside_up", "three_outside_down", "kicker_bull",
                "kicker_bear", "rising_three", "falling_three", "marubozu_bull", "marubozu_bear", "inv_hammer", "hanging_man",
                "three_line_strike_bull", "three_line_strike_bear", "abandoned_baby_bull", "abandoned_baby_bear",
                "belt_hold_bull", "belt_hold_bear", "hikkake_bull", "hikkake_bear", "outside_rev_bull", "outside_rev_bear"],
    "crosses": ["golden_cross", "death_cross", "ema_cross_up", "ema_cross_down", "macd_cross_up", "macd_cross_down"],
    "momentum": ["rsi_os", "rsi_ob", "rsi_div_bull", "rsi_div_bear", "macd_div_bull", "macd_div_bear", "stoch_up", "stoch_down",
                 "cci_up", "cci_down", "bb_revert_up", "bb_revert_down", "aroon_up", "aroon_down", "vortex_up", "vortex_down",
                 "trix_up", "trix_down", "tsi_up", "tsi_down", "ao_up", "ao_down", "mfi_os", "mfi_ob", "willr_os", "willr_ob",
                 "rsi2_dip", "rsi2_pop"],
    "trend": ["st_flip_up", "st_flip_down", "psar_up", "psar_down", "kumo_up", "kumo_down", "pullback_up", "pullback_down",
              "vwap_up", "vwap_down", "hull_up", "hull_down", "ha_up", "ha_down", "chand_up", "chand_down"],
    "smc": ["bos_up", "bos_down", "choch_up", "choch_down", "fvg_up", "fvg_down"],
    "volume": ["obv_up", "obv_down", "cmf_up", "cmf_down", "climax_bull", "climax_bear"],
    "levels": ["pivot_bounce", "pivot_reject", "fib_bounce", "fib_reject"],
}

DEFAULTS = {
    "groups": ["chart", "breakout", "candles", "crosses", "momentum", "trend", "smc", "volume", "levels"],
    "bias": ["trend", "fib", "adx", "macd", "rsi", "supertrend", "vwap", "cloud", "psar", "aroon", "vortex", "flow", "obv",
             "hull", "elder", "ha", "news"],
    "min_conf": 50,          # % combined score needed to act
    "min_rr": 1.5,           # reward:risk floor
    "atr_stop": 1.5,         # fallback stop distance in ATRs
    "trail_atr": 2.5,        # chandelier trailing stop
    "allow_short": False,
    "volume_confirm": True,
    "disabled": [],          # triggers switched off (e.g. by "learn from history")
    "carry": 2,              # a setup from the last N closed bars still counts if price is still near it
    "require_trend": True,   # off = also take counter-trend setups (more trades, lower quality)
    "slippage_pct": 0.03,
    "news_veto": True,       # fresh high-impact news against the trade blocks the entry (and exits an open one)
    "swing": False,          # Turtle trend mode (daily): 55-day breakout above SMA200, exit below the 20-day low
    "news": None,            # filled live by the trader: {"score", "n", "headlines", "veto_buy", "veto_sell", "why"}    # backtest only: fills assumed this % worse than the bar price on each side
}


# ------------------------------------------------------------------ trigger detection at bar i
def _tol(S, i):
    return max(0.6 * S.atr[i], 0.004 * S.c[i])


def _known(piv, i, k, lookback):
    return [p for p in piv if p[0] + k <= i and p[0] >= i - lookback]


def _fresh_up(S, i, level):
    return S.c[i] > level and S.c[i - 1] <= level


def _fresh_down(S, i, level):
    return S.c[i] < level and S.c[i - 1] >= level


def triggers(S, i):
    """All patterns that COMPLETE on bar i (cached per Series)."""
    cache = S.__dict__.setdefault("_trig_cache", {})
    if i not in cache:
        cache[i] = _triggers(S, i)
    return cache[i]


def _triggers(S, i):
    """All patterns that COMPLETE on bar i. Each: dict(id, dir, stop, target, note)."""
    out = []
    if i < 30 or not _ok(S.atr[i]):
        return out
    o, h, l, c, atr = S.o, S.h, S.l, S.c, S.atr[i]
    tol = _tol(S, i)
    PH, PL = _known(S.ph, i, S.k, 80), _known(S.pl, i, S.k, 80)

    def add(tid, d, stop, target, note):
        if target is not None and (target - c[i]) * d <= 0:
            target = None            # measured move already reached on the breakout bar: let R:R set the target
        out.append({"id": tid, "dir": d, "stop": stop, "target": target, "note": note})

    # ---- double / triple bottoms & tops (Fidelity)
    if len(PL) >= 2:
        (j1, a), (j2, b) = PL[-2], PL[-1]
        if abs(a - b) <= tol and j2 - j1 >= 4:
            neck = max(h[j1:j2 + 1])
            if _fresh_up(S, i, neck) and i - j2 <= 30:
                low = min(a, b)
                add("double_bottom", 1, low - 0.2 * atr, neck + (neck - low), f"lows {a:.2f}/{b:.2f}, neckline {neck:.2f}")
        if len(PL) >= 3:
            (j0, z) = PL[-3]
            if max(z, a, b) - min(z, a, b) <= tol and j2 - j0 >= 8:
                neck = max(h[j0:j2 + 1])
                if _fresh_up(S, i, neck) and i - j2 <= 30:
                    low = min(z, a, b)
                    add("triple_bottom", 1, low - 0.2 * atr, neck + (neck - low), f"3 lows near {low:.2f}, neckline {neck:.2f}")
    if len(PH) >= 2:
        (j1, a), (j2, b) = PH[-2], PH[-1]
        if abs(a - b) <= tol and j2 - j1 >= 4:
            neck = min(l[j1:j2 + 1])
            if _fresh_down(S, i, neck) and i - j2 <= 30:
                top = max(a, b)
                add("double_top", -1, top + 0.2 * atr, neck - (top - neck), f"peaks {a:.2f}/{b:.2f}, neckline {neck:.2f}")
        if len(PH) >= 3:
            (j0, z) = PH[-3]
            if max(z, a, b) - min(z, a, b) <= tol and j2 - j0 >= 8:
                neck = min(l[j0:j2 + 1])
                if _fresh_down(S, i, neck) and i - j2 <= 30:
                    top = max(z, a, b)
                    add("triple_top", -1, top + 0.2 * atr, neck - (top - neck), f"3 peaks near {top:.2f}, neckline {neck:.2f}")

    # ---- head & shoulders (Fidelity)
    if len(PH) >= 3:
        (j1, s1), (j2, hd), (j3, s2) = PH[-3:]
        if hd > s1 + tol * 0.5 and hd > s2 + tol * 0.5 and abs(s1 - s2) <= 1.5 * tol:
            neck = min(min(l[j1:j2 + 1]), min(l[j2:j3 + 1]))
            if _fresh_down(S, i, neck) and i - j3 <= 25:
                add("hs_top", -1, s2 + 0.2 * atr, neck - (hd - neck), f"head {hd:.2f}, shoulders {s1:.2f}/{s2:.2f}, neckline {neck:.2f}")
    if len(PL) >= 3:
        (j1, s1), (j2, hd), (j3, s2) = PL[-3:]
        if hd < s1 - tol * 0.5 and hd < s2 - tol * 0.5 and abs(s1 - s2) <= 1.5 * tol:
            neck = max(max(h[j1:j2 + 1]), max(h[j2:j3 + 1]))
            if _fresh_up(S, i, neck) and i - j3 <= 25:
                add("hs_bottom", 1, s2 - 0.2 * atr, neck + (neck - hd), f"head {hd:.2f}, shoulders {s1:.2f}/{s2:.2f}, neckline {neck:.2f}")

    # ---- rectangle (Fidelity): 20 bars boxed, >=2 touches per side, then a close outside
    W = 20
    top, bot = max(h[i - W:i]), min(l[i - W:i])
    height = top - bot
    if height > 0 and height <= 5 * atr:
        tt = sum(1 for x in h[i - W:i] if x >= top - 0.15 * height)
        tb = sum(1 for x in l[i - W:i] if x <= bot + 0.15 * height)
        if tt >= 2 and tb >= 2:
            mid = (top + bot) / 2
            if _fresh_up(S, i, top):
                add("rect_up", 1, max(mid, c[i] - 2 * atr), top + height, f"box {bot:.2f}–{top:.2f}")
            elif _fresh_down(S, i, bot):
                add("rect_down", -1, min(mid, c[i] + 2 * atr), bot - height, f"box {bot:.2f}–{top:.2f}")

    # ---- triangles (Fidelity / CFI): lines through the last two swing highs and lows
    th, tl_ = _known(S.ph, i, S.k, 60), _known(S.pl, i, S.k, 60)
    if len(th) >= 2 and len(tl_) >= 2:
        (a1, ha), (a2, hb) = th[-2:]
        (b1, la), (b2, lb) = tl_[-2:]
        if a2 > a1 and b2 > b1:
            sh, sl = (hb - ha) / (a2 - a1), (lb - la) / (b2 - b1)
            up_i, up_p = hb + sh * (i - a2), hb + sh * (i - 1 - a2)
            lo_i, lo_p = lb + sl * (i - b2), lb + sl * (i - 1 - b2)
            flat = 0.15 * atr
            span = max(ha, hb) - min(la, lb)
            converging = up_i > lo_i and (up_i - lo_i) < span
            if converging and span > 0:
                kind = None
                if abs(sh) <= flat and sl > flat:
                    kind = "asc"
                elif sh < -flat and abs(sl) <= flat:
                    kind = "desc"
                elif sh < -flat and sl > flat:
                    kind = "sym"
                if kind:
                    if c[i] > up_i and c[i - 1] <= up_p and kind in ("asc", "sym"):
                        add("tri_asc" if kind == "asc" else "tri_sym_up", 1, lo_i, c[i] + span, f"{kind} triangle, upper line {up_i:.2f}")
                    elif c[i] < lo_i and c[i - 1] >= lo_p and kind in ("desc", "sym"):
                        add("tri_desc" if kind == "desc" else "tri_sym_down", -1, up_i, c[i] - span, f"{kind} triangle, lower line {lo_i:.2f}")

    # ---- cup & handle (Fidelity): rounded base over ~30-60 bars, handle = shallow pullback near the right lip
    if i > 70:
        seg = c[i - 60:i - 5]
        left_lip = max(h[i - 60:i - 40])
        right_lip = max(h[i - 15:i])
        bottom = min(l[i - 45:i - 15])
        depth = min(left_lip, right_lip) - bottom
        if depth > 2 * atr and abs(left_lip - right_lip) <= 1.5 * tol and min(seg) >= bottom - 1e-9:
            handle_low = min(l[i - 6:i])
            lip = max(left_lip, right_lip)
            if handle_low > bottom + depth / 2 and _fresh_up(S, i, lip):
                add("cup_handle", 1, handle_low - 0.2 * atr, lip + depth, f"cup depth {depth:.2f}, lip {lip:.2f}")

    # ---- 10-bar breakout (CFI, filtered by trend in decide())
    hh, ll = max(h[i - 10:i]), min(l[i - 10:i])
    if c[i] > hh and c[i - 1] <= max(h[i - 11:i - 1]):
        add("donchian_up", 1, min(l[i - 10:i + 1]), None, f"new 10-bar high above {hh:.2f}")
    if c[i] < ll and c[i - 1] >= min(l[i - 11:i - 1]):
        add("donchian_down", -1, max(h[i - 10:i + 1]), None, f"new 10-bar low below {ll:.2f}")

    # ---- gaps (Fidelity): gap that holds through the close
    if o[i] > h[i - 1] + 0.1 * atr and c[i] > o[i]:
        add("gap_up", 1, h[i - 1], None, f"gap above {h[i - 1]:.2f} held")
    if o[i] < l[i - 1] - 0.1 * atr and c[i] < o[i]:
        add("gap_down", -1, l[i - 1], None, f"gap below {l[i - 1]:.2f} held")

    # ---- NR4 / inside bar breakout (Fidelity volatility patterns)
    r = [h[j] - l[j] for j in range(i - 4, i)]
    m_ = i - 1
    nr4 = r[-1] < min(r[:-1])
    inside = h[m_] <= h[m_ - 1] and l[m_] >= l[m_ - 1]
    if nr4 or inside:
        if c[i] > h[m_]:
            add("nr4_up", 1, l[m_], None, ("NR4" if nr4 else "inside bar") + f" broken above {h[m_]:.2f}")
        elif c[i] < l[m_]:
            add("nr4_down", -1, h[m_], None, ("NR4" if nr4 else "inside bar") + f" broken below {l[m_]:.2f}")

    # ---- pipe bottom (Fidelity): two long bars, similar lows, after a decline
    if _ok(S.rng20[i]) and i > 25:
        r1, r2 = h[i - 1] - l[i - 1], h[i] - l[i]
        if (r1 > 1.5 * S.rng20[i] and r2 > 1.5 * S.rng20[i] and abs(l[i] - l[i - 1]) <= 0.25 * atr
                and c[i - 1] < l[i - 1] + 0.35 * r1 and c[i] > l[i] + 0.5 * r2 and c[i - 1] < c[i - 15]):
            low = min(l[i], l[i - 1])
            add("pipe_bottom", 1, low - 0.1 * atr, max(h[i], h[i - 1]) + (max(h[i], h[i - 1]) - low), "two long bars at the same low")

    # ---- candlesticks (Fidelity / CFI)
    body = abs(c[i] - o[i])
    rng = h[i] - l[i]
    if rng > 0:
        upper = h[i] - max(o[i], c[i])
        lower = min(o[i], c[i]) - l[i]
        e10, e21 = S.ema10[i], S.ema21[i]
        down_run = sum(1 for j in range(i - 5, i) if c[j] < c[j - 1])
        up_run = sum(1 for j in range(i - 5, i) if c[j] > c[j - 1])
        stretched_down = _ok(e10, e21) and c[i - 1] < min(e10, e21) - 0.2 * atr
        stretched_up = _ok(e10, e21) and c[i - 1] > max(e10, e21) + 0.2 * atr
        if rng >= 0.8 * atr:
            if lower >= 2 * max(body, 1e-9) and upper <= 0.2 * rng and lower >= 0.55 * rng and stretched_down:
                tgt = e21 if _ok(e21) and e21 > c[i] else None
                add("pin_bull", 1, l[i] - 0.05 * atr, tgt, f"tail {lower:.2f} = {lower / max(body, 1e-9):.1f}× body" + (f", {down_run} down bars before" if down_run >= 3 else ""))
            if upper >= 2 * max(body, 1e-9) and lower <= 0.2 * rng and upper >= 0.55 * rng and stretched_up:
                tgt = e21 if _ok(e21) and e21 < c[i] else None
                add("pin_bear", -1, h[i] + 0.05 * atr, tgt, f"tail {upper:.2f} = {upper / max(body, 1e-9):.1f}× body" + (f", {up_run} up bars before" if up_run >= 3 else ""))
        if body <= 0.1 * rng and rng >= atr:
            if lower >= 0.7 * rng and down_run >= 3:
                add("dragonfly", 1, l[i] - 0.05 * atr, None, "open≈close at the high after a decline")
            if upper >= 0.7 * rng and up_run >= 3:
                add("gravestone", -1, h[i] + 0.05 * atr, None, "open≈close at the low after a rise")
        po, pc = o[i - 1], c[i - 1]
        pbody = abs(pc - po)
        if pc < po and c[i] > o[i] and o[i] <= pc and c[i] >= po and body > pbody and down_run >= 2:
            add("engulf_bull", 1, min(l[i], l[i - 1]) - 0.05 * atr, None, "white body engulfs the prior black body")
        if pc > po and c[i] < o[i] and o[i] >= pc and c[i] <= po and body > pbody and up_run >= 2:
            add("engulf_bear", -1, max(h[i], h[i - 1]) + 0.05 * atr, None, "black body engulfs the prior white body")
        if pc < po and pbody >= 0.6 * atr and c[i] > o[i] and o[i] < l[i - 1] + 0.1 * pbody and (po + pc) / 2 < c[i] < po:
            add("piercing", 1, l[i] - 0.05 * atr, None, "opened low, closed above the prior midpoint")
        if pc > po and pbody >= 0.6 * atr and c[i] < o[i] and o[i] > h[i - 1] - 0.1 * pbody and po < c[i] < (po + pc) / 2:
            add("dark_cloud", -1, h[i] + 0.05 * atr, None, "opened high, closed below the prior midpoint")
        if pbody >= atr and body <= 0.35 * pbody and max(o[i], c[i]) <= max(po, pc) and min(o[i], c[i]) >= min(po, pc):
            if pc < po and c[i] > o[i] and down_run >= 3:
                add("harami_bull", 1, l[i - 1] - 0.05 * atr, None, "small white body inside a large black body")
            if pc > po and c[i] < o[i] and up_run >= 3:
                add("harami_bear", -1, h[i - 1] + 0.05 * atr, None, "small black body inside a large white body")

    # ---- cross events (CFI)
    def crossed(a, b, up):
        if not _ok(a[i], b[i], a[i - 1], b[i - 1]):
            return False
        return (a[i] > b[i] and a[i - 1] <= b[i - 1]) if up else (a[i] < b[i] and a[i - 1] >= b[i - 1])
    if crossed(S.sma50, S.sma200, True):
        add("golden_cross", 1, None, None, "SMA50 crossed above SMA200")
    if crossed(S.sma50, S.sma200, False):
        add("death_cross", -1, None, None, "SMA50 crossed below SMA200")
    if crossed(S.ema5, S.ema13, True):
        add("ema_cross_up", 1, None, None, "EMA5 crossed above EMA13")
    if crossed(S.ema5, S.ema13, False):
        add("ema_cross_down", -1, None, None, "EMA5 crossed below EMA13")
    if crossed(S.macd, S.macd_sig, True):
        add("macd_cross_up", 1, None, None, "MACD crossed above signal")
    if crossed(S.macd, S.macd_sig, False):
        add("macd_cross_down", -1, None, None, "MACD crossed below signal")
    _more_triggers(S, i, add, crossed, PH, PL, tol)
    return out


def _more_triggers(S, i, add, crossed, PH, PL, tol):
    o, h, l, c, v, atr = S.o, S.h, S.l, S.c, S.v, S.atr[i]
    body = lambda j: abs(c[j] - o[j])
    white = lambda j: c[j] > o[j]
    black = lambda j: c[j] < o[j]
    down_ctx = c[i - 3] < c[i - 8] if i >= 8 else False      # prior swing direction before a 3-bar pattern
    up_ctx = c[i - 3] > c[i - 8] if i >= 8 else False
    down_ctx2 = c[i - 2] < c[i - 7] if i >= 7 else False     # before a 2-bar pattern
    up_ctx2 = c[i - 2] > c[i - 7] if i >= 7 else False

    # ---------------- candlesticks
    # morning / evening star
    b0, b1, b2 = body(i - 2), body(i - 1), body(i)
    if b0 >= 0.7 * atr and b1 <= 0.35 * b0 and b2 >= 0.5 * atr:
        mid0 = (o[i - 2] + c[i - 2]) / 2
        if black(i - 2) and white(i) and max(o[i - 1], c[i - 1]) <= c[i - 2] + 0.1 * atr and c[i] > mid0 and down_ctx:
            add("morning_star", 1, min(l[i - 2:i + 1]) - 0.1 * atr, None, f"star at {min(l[i - 1], l[i]):.2f}, closed above {mid0:.2f}")
        if white(i - 2) and black(i) and min(o[i - 1], c[i - 1]) >= c[i - 2] - 0.1 * atr and c[i] < mid0 and up_ctx:
            add("evening_star", -1, max(h[i - 2:i + 1]) + 0.1 * atr, None, f"star at {max(h[i - 1], h[i]):.2f}, closed below {mid0:.2f}")
    # three white soldiers / black crows
    js = (i - 2, i - 1, i)
    if all(white(j) and body(j) >= 0.5 * atr and h[j] - c[j] <= 0.3 * body(j) for j in js) \
            and c[i - 1] > c[i - 2] and c[i] > c[i - 1] and o[i - 1] >= o[i - 2] and o[i - 1] <= c[i - 2] \
            and o[i] >= o[i - 1] and o[i] <= c[i - 1] and c[i - 3] < c[i - 10 if i >= 10 else 0]:
        add("three_soldiers", 1, l[i - 2] - 0.1 * atr, None, "3 strong white bars after a decline")
    if all(black(j) and body(j) >= 0.5 * atr and c[j] - l[j] <= 0.3 * body(j) for j in js) \
            and c[i - 1] < c[i - 2] and c[i] < c[i - 1] and o[i - 1] <= o[i - 2] and o[i - 1] >= c[i - 2] \
            and o[i] <= o[i - 1] and o[i] >= c[i - 1] and c[i - 3] > c[i - 10 if i >= 10 else 0]:
        add("three_crows", -1, h[i - 2] + 0.1 * atr, None, "3 strong black bars after a rise")
    # tweezers
    if abs(l[i] - l[i - 1]) <= 0.1 * atr and black(i - 1) and white(i) and down_ctx2 and h[i] - l[i] >= 0.7 * atr:
        add("tweezer_bottom", 1, min(l[i], l[i - 1]) - 0.15 * atr, None, f"matching lows {l[i]:.2f}")
    if abs(h[i] - h[i - 1]) <= 0.1 * atr and white(i - 1) and black(i) and up_ctx2 and h[i] - l[i] >= 0.7 * atr:
        add("tweezer_top", -1, max(h[i], h[i - 1]) + 0.15 * atr, None, f"matching highs {h[i]:.2f}")
    # three inside (harami + confirmation)
    if b0 >= atr and b1 <= 0.5 * b0 and max(o[i - 1], c[i - 1]) <= max(o[i - 2], c[i - 2]) and min(o[i - 1], c[i - 1]) >= min(o[i - 2], c[i - 2]):
        if black(i - 2) and white(i - 1) and white(i) and c[i] > o[i - 2] and down_ctx:
            add("three_inside_up", 1, l[i - 2] - 0.1 * atr, None, "harami confirmed above the first bar's open")
        if white(i - 2) and black(i - 1) and black(i) and c[i] < o[i - 2] and up_ctx:
            add("three_inside_down", -1, h[i - 2] + 0.1 * atr, None, "harami confirmed below the first bar's open")
    # three outside (engulfing + confirmation)
    if black(i - 2) and white(i - 1) and o[i - 1] <= c[i - 2] and c[i - 1] >= o[i - 2] and b1 > b0 and c[i] > c[i - 1] and down_ctx:
        add("three_outside_up", 1, min(l[i - 2:i + 1]) - 0.1 * atr, None, "engulfing confirmed by a higher close")
    if white(i - 2) and black(i - 1) and o[i - 1] >= c[i - 2] and c[i - 1] <= o[i - 2] and b1 > b0 and c[i] < c[i - 1] and up_ctx:
        add("three_outside_down", -1, max(h[i - 2:i + 1]) + 0.1 * atr, None, "engulfing confirmed by a lower close")
    # kicker
    if black(i - 1) and white(i) and b1 >= 0.6 * atr and b2 >= 0.6 * atr and o[i] >= o[i - 1] and l[i] >= c[i - 1]:
        add("kicker_bull", 1, min(o[i], l[i]) - 0.2 * atr, None, f"opened {o[i]:.2f} above the prior open")
    if white(i - 1) and black(i) and b1 >= 0.6 * atr and b2 >= 0.6 * atr and o[i] <= o[i - 1] and h[i] <= c[i - 1]:
        add("kicker_bear", -1, max(o[i], h[i]) + 0.2 * atr, None, f"opened {o[i]:.2f} below the prior open")
    # rising / falling three methods
    if i >= 5 and body(i - 4) >= atr and b2 >= 0.7 * atr:
        inner = range(i - 3, i)
        if white(i - 4) and white(i) and all(body(j) <= 0.5 * body(i - 4) and h[j] <= h[i - 4] and l[j] >= l[i - 4] for j in inner) \
                and c[i] > c[i - 4]:
            add("rising_three", 1, min(l[i - 3:i + 1]) - 0.1 * atr, None, "pause held inside the long white bar")
        if black(i - 4) and black(i) and all(body(j) <= 0.5 * body(i - 4) and h[j] <= h[i - 4] and l[j] >= l[i - 4] for j in inner) \
                and c[i] < c[i - 4]:
            add("falling_three", -1, max(h[i - 3:i + 1]) + 0.1 * atr, None, "pause held inside the long black bar")
    # marubozu (continuation, with trend only)
    rng = h[i] - l[i]
    if rng >= 1.3 * atr and b2 >= 0.9 * rng and _ok(S.ema21[i], S.ema50[i]):
        if white(i) and S.ema21[i] > S.ema50[i]:
            add("marubozu_bull", 1, l[i] - 0.1 * atr, None, "full-bodied white bar in an uptrend")
        if black(i) and S.ema21[i] < S.ema50[i]:
            add("marubozu_bear", -1, h[i] + 0.1 * atr, None, "full-bodied black bar in a downtrend")
    # inverted hammer / hanging man
    if rng >= 0.8 * atr and rng > 0:
        up_w, lo_w = h[i] - max(o[i], c[i]), min(o[i], c[i]) - l[i]
        if up_w >= 2 * max(b2, 1e-9) and lo_w <= 0.15 * rng and down_ctx2 and sum(1 for j in range(i - 4, i) if c[j] < c[j - 1]) >= 3:
            add("inv_hammer", 1, l[i] - 0.15 * atr, None, "long upper tail after a decline")
        if lo_w >= 2 * max(b2, 1e-9) and up_w <= 0.15 * rng and up_ctx2 and sum(1 for j in range(i - 4, i) if c[j] > c[j - 1]) >= 3:
            add("hanging_man", -1, h[i] + 0.15 * atr, None, "long lower tail after a rise")

    # ---------------- flags / pennants (pole >= 3 ATR within 8 bars, 3-12 bar tight pause, breakout)
    for L in range(3, 13):
        p1 = i - L - 1
        if p1 < 12:
            break
        pause_h, pause_l = max(h[p1 + 1:i]), min(l[p1 + 1:i])
        base_lo, base_hi = min(l[p1 - 8:p1 + 1]), max(h[p1 - 8:p1 + 1])
        pole_up, pole_dn = h[p1] - base_lo, base_hi - l[p1]
        if pole_up >= 3 * atr and h[p1] >= max(h[p1 - 8:p1 + 1]) and pause_h <= h[p1] + 0.2 * atr \
                and h[p1] - pause_l <= 0.5 * pole_up and pause_h - pause_l <= 0.6 * pole_up \
                and c[i] > pause_h and c[i - 1] <= pause_h:
            add("flag_bull", 1, pause_l - 0.1 * atr, c[i] + pole_up, f"pole {pole_up:.2f}, {L}-bar flag {pause_l:.2f}–{pause_h:.2f}")
            break
        if pole_dn >= 3 * atr and l[p1] <= min(l[p1 - 8:p1 + 1]) and pause_l >= l[p1] - 0.2 * atr \
                and pause_h - l[p1] <= 0.5 * pole_dn and pause_h - pause_l <= 0.6 * pole_dn \
                and c[i] < pause_l and c[i - 1] >= pause_l:
            add("flag_bear", -1, pause_h + 0.1 * atr, c[i] - pole_dn, f"pole {pole_dn:.2f}, {L}-bar flag {pause_l:.2f}–{pause_h:.2f}")
            break

    # ---------------- wedges (both lines slope the same way and converge)
    th, tl_ = _known(S.ph, i, S.k, 60), _known(S.pl, i, S.k, 60)
    if len(th) >= 2 and len(tl_) >= 2:
        (a1, ha), (a2, hb) = th[-2:]
        (b1_, la), (b2_, lb) = tl_[-2:]
        if a2 > a1 and b2_ > b1_:
            sh, sl = (hb - ha) / (a2 - a1), (lb - la) / (b2_ - b1_)
            up_i, up_p = hb + sh * (i - a2), hb + sh * (i - 1 - a2)
            lo_i, lo_p = lb + sl * (i - b2_), lb + sl * (i - 1 - b2_)
            flat = 0.1 * atr
            if up_i > lo_i:
                if sh < -flat and sl < -flat and sh < sl and c[i] > up_i and c[i - 1] <= up_p:
                    add("wedge_falling", 1, lo_i - 0.2 * atr, max(ha, hb), f"falling wedge, upper line {up_i:.2f}")
                if sh > flat and sl > flat and sl > sh and c[i] < lo_i and c[i - 1] >= lo_p:
                    add("wedge_rising", -1, up_i + 0.2 * atr, min(la, lb), f"rising wedge, lower line {lo_i:.2f}")

    # ---------------- oscillators
    r = S.rsi
    if _ok(r[i], r[i - 1]):
        if r[i] > 30 >= r[i - 1]:
            add("rsi_os", 1, min(l[i - 5:i + 1]) - 0.2 * atr, None, f"RSI {r[i - 1]:.0f} → {r[i]:.0f}")
        if r[i] < 70 <= r[i - 1]:
            add("rsi_ob", -1, max(h[i - 5:i + 1]) + 0.2 * atr, None, f"RSI {r[i - 1]:.0f} → {r[i]:.0f}")
    # divergences fire on the bar that confirms the second swing (pivot j + k == i)
    if len(PL) >= 2 and PL[-1][0] + S.k == i:
        (j1, a), (j2, b) = PL[-2], PL[-1]
        if b < a and j2 - j1 >= 5:
            if _ok(r[j1], r[j2]) and r[j2] > r[j1] + 2 and r[j1] < 40:
                add("rsi_div_bull", 1, b - 0.2 * atr, None, f"price {a:.2f}→{b:.2f}, RSI {r[j1]:.0f}→{r[j2]:.0f}")
            if _ok(S.macd[j1], S.macd[j2]) and S.macd[j2] > S.macd[j1] and S.macd[j1] < 0:
                add("macd_div_bull", 1, b - 0.2 * atr, None, f"price lower low, MACD higher low")
    if len(PH) >= 2 and PH[-1][0] + S.k == i:
        (j1, a), (j2, b) = PH[-2], PH[-1]
        if b > a and j2 - j1 >= 5:
            if _ok(r[j1], r[j2]) and r[j2] < r[j1] - 2 and r[j1] > 60:
                add("rsi_div_bear", -1, b + 0.2 * atr, None, f"price {a:.2f}→{b:.2f}, RSI {r[j1]:.0f}→{r[j2]:.0f}")
            if _ok(S.macd[j1], S.macd[j2]) and S.macd[j2] < S.macd[j1] and S.macd[j1] > 0:
                add("macd_div_bear", -1, b + 0.2 * atr, None, f"price higher high, MACD lower high")
    k_, d_ = S.stk, S.std
    if _ok(k_[i], d_[i], k_[i - 1], d_[i - 1]):
        if k_[i] > d_[i] and k_[i - 1] <= d_[i - 1] and d_[i - 1] < 20:
            add("stoch_up", 1, min(l[i - 5:i + 1]) - 0.2 * atr, None, f"%K {k_[i]:.0f} crossed %D in oversold")
        if k_[i] < d_[i] and k_[i - 1] >= d_[i - 1] and d_[i - 1] > 80:
            add("stoch_down", -1, max(h[i - 5:i + 1]) + 0.2 * atr, None, f"%K {k_[i]:.0f} crossed %D in overbought")
    q = S.cci
    if _ok(q[i], q[i - 1]):
        if q[i] > -100 >= q[i - 1]:
            add("cci_up", 1, min(l[i - 5:i + 1]) - 0.2 * atr, None, f"CCI {q[i - 1]:.0f} → {q[i]:.0f}")
        if q[i] < 100 <= q[i - 1]:
            add("cci_down", -1, max(h[i - 5:i + 1]) + 0.2 * atr, None, f"CCI {q[i - 1]:.0f} → {q[i]:.0f}")
    if _ok(S.bb_lo[i], S.bb_lo[i - 1], S.bb_mid[i]):
        if c[i - 1] < S.bb_lo[i - 1] and c[i] > S.bb_lo[i] and white(i):
            add("bb_revert_up", 1, min(l[i - 1], l[i]) - 0.2 * atr, S.bb_mid[i], f"back inside lower band {S.bb_lo[i]:.2f}")
        if c[i - 1] > S.bb_up[i - 1] and c[i] < S.bb_up[i] and black(i):
            add("bb_revert_down", -1, max(h[i - 1], h[i]) + 0.2 * atr, S.bb_mid[i], f"back inside upper band {S.bb_up[i]:.2f}")

    # ---------------- volatility / breakout systems
    if i >= 10 and _ok(S.bb_up[i], S.kc_up[i - 8]):
        sq = sum(1 for j in range(i - 8, i) if _ok(S.bb_up[j], S.kc_up[j]) and S.bb_up[j] < S.kc_up[j] and S.bb_lo[j] > S.kc_lo[j])
        if sq >= 5:
            if c[i] > S.bb_up[i] and white(i):
                add("squeeze_up", 1, min(S.bb_mid[i], min(l[i - 5:i + 1])), None, f"{sq}/8 bars squeezed, closed above {S.bb_up[i]:.2f}")
            if c[i] < S.bb_lo[i] and black(i):
                add("squeeze_down", -1, max(S.bb_mid[i], max(h[i - 5:i + 1])), None, f"{sq}/8 bars squeezed, closed below {S.bb_lo[i]:.2f}")
    if S.intraday and S.secs <= 900 and _ok(S.orb_hi[i], S.orb_lo[i]):
        mins = ((S.t[i] + 19800) % 86400) // 60
        if mins <= 13 * 60 + 30:          # only before 13:30 IST
            hi_, lo_ = S.orb_hi[i], S.orb_lo[i]
            prev_in = not _ok(S.orb_hi[i - 1]) or c[i - 1] <= hi_
            prev_in_d = not _ok(S.orb_lo[i - 1]) or c[i - 1] >= lo_
            if c[i] > hi_ and prev_in and hi_ - lo_ <= 3 * atr:
                add("orb_up", 1, max(lo_, c[i] - 2 * atr), None, f"15-min range {lo_:.2f}–{hi_:.2f}")
            if c[i] < lo_ and prev_in_d and hi_ - lo_ <= 3 * atr:
                add("orb_down", -1, min(hi_, c[i] + 2 * atr), None, f"15-min range {lo_:.2f}–{hi_:.2f}")
    if _ok(S.hh55[i - 1], S.hh55[i - 2]):
        if c[i] > S.hh55[i - 1] and c[i - 1] <= S.hh55[i - 2]:
            add("high55_up", 1, max(min(l[i - 20:i + 1]), c[i] - 2 * atr), None, f"new 55-bar high above {S.hh55[i - 1]:.2f}")
        if c[i] < S.ll55[i - 1] and c[i - 1] >= S.ll55[i - 2]:
            add("low55_down", -1, min(max(h[i - 20:i + 1]), c[i] + 2 * atr), None, f"new 55-bar low below {S.ll55[i - 1]:.2f}")

    # ---------------- trend-following entries
    if S.st_dir[i] and S.st_dir[i - 1] and S.st_dir[i] != S.st_dir[i - 1]:
        if S.st_dir[i] > 0:
            add("st_flip_up", 1, S.st[i], None, f"Supertrend now support at {S.st[i]:.2f}")
        else:
            add("st_flip_down", -1, S.st[i], None, f"Supertrend now resistance at {S.st[i]:.2f}")
    if S.sar_dir[i] and S.sar_dir[i - 1] and S.sar_dir[i] != S.sar_dir[i - 1]:
        if S.sar_dir[i] > 0:
            add("psar_up", 1, S.sar[i], None, f"SAR {S.sar[i]:.2f} below price")
        else:
            add("psar_down", -1, S.sar[i], None, f"SAR {S.sar[i]:.2f} above price")
    if _ok(S.span_a[i], S.span_b[i], S.span_a[i - 1], S.span_b[i - 1], S.tenkan[i], S.kijun[i]):
        top, bot = max(S.span_a[i], S.span_b[i]), min(S.span_a[i], S.span_b[i])
        ptop, pbot = max(S.span_a[i - 1], S.span_b[i - 1]), min(S.span_a[i - 1], S.span_b[i - 1])
        if c[i] > top and c[i - 1] <= ptop and S.tenkan[i] > S.kijun[i]:
            add("kumo_up", 1, min(S.kijun[i], bot), None, f"closed above the cloud ({top:.2f})")
        if c[i] < bot and c[i - 1] >= pbot and S.tenkan[i] < S.kijun[i]:
            add("kumo_down", -1, max(S.kijun[i], top), None, f"closed below the cloud ({bot:.2f})")
    e21, e50 = S.ema21, S.ema50
    if _ok(e21[i], e50[i], e21[i - 5], S.adx[i]) and S.adx[i] >= 20:
        if e21[i] > e50[i] and e21[i] > e21[i - 5] and min(l[i - 2:i + 1]) <= e21[i] + 0.15 * atr and c[i] > e21[i] \
                and white(i) and c[i] > h[i - 1]:
            add("pullback_up", 1, min(l[i - 2:i + 1]) - 0.2 * atr, None, f"dip to EMA21 {e21[i]:.2f} bought")
        if e21[i] < e50[i] and e21[i] < e21[i - 5] and max(h[i - 2:i + 1]) >= e21[i] - 0.15 * atr and c[i] < e21[i] \
                and black(i) and c[i] < l[i - 1]:
            add("pullback_down", -1, max(h[i - 2:i + 1]) + 0.2 * atr, None, f"rally to EMA21 {e21[i]:.2f} sold")
    if S.intraday and _ok(S.vwap[i], S.vwap[i - 1], S.vol20[i]) and S.vol20[i] > 0 and v[i] >= 1.3 * S.vol20[i]:
        mins = ((S.t[i] + 19800) % 86400) // 60
        if 9 * 60 + 45 <= mins <= 14 * 60 + 30:
            if c[i] > S.vwap[i] and c[i - 1] <= S.vwap[i - 1]:
                add("vwap_up", 1, min(l[i - 2:i + 1]) - 0.1 * atr, None, f"reclaimed VWAP {S.vwap[i]:.2f} on {v[i] / S.vol20[i]:.1f}× volume")
            if c[i] < S.vwap[i] and c[i - 1] >= S.vwap[i - 1]:
                add("vwap_down", -1, max(h[i - 2:i + 1]) + 0.1 * atr, None, f"lost VWAP {S.vwap[i]:.2f} on {v[i] / S.vol20[i]:.1f}× volume")
    _repo_triggers(S, i, add, PH, PL, tol, down_ctx, up_ctx, down_ctx2, up_ctx2)


def _level_triggers(S, i, add, PH, PL, down_ctx2, up_ctx2):
    """Bulkowski / Darvas / pivot / Fibonacci set."""
    o, h, l, c, atr = S.o, S.h, S.l, S.c, S.atr[i]
    white = lambda j: c[j] > o[j]
    black = lambda j: c[j] < o[j]

    # three rising valleys / three falling peaks
    if len(PL) >= 3:
        (j1, v1), (j2, v2), (j3, v3) = PL[-3:]
        if v1 + 0.2 * atr < v2 and v2 + 0.2 * atr < v3 and j3 - j1 >= 8:
            top = max(h[j1:j3 + 1])
            if _fresh_up(S, i, top) and i - j3 <= 25:
                add("three_valleys", 1, v3 - 0.2 * atr, c[i] + (top - v1), f"valleys {v1:.2f} < {v2:.2f} < {v3:.2f}, broke {top:.2f}")
    if len(PH) >= 3:
        (j1, p1), (j2, p2), (j3, p3) = PH[-3:]
        if p1 - 0.2 * atr > p2 and p2 - 0.2 * atr > p3 and j3 - j1 >= 8:
            bot = min(l[j1:j3 + 1])
            if _fresh_down(S, i, bot) and i - j3 <= 25:
                add("three_peaks", -1, p3 + 0.2 * atr, c[i] - (p1 - bot), f"peaks {p1:.2f} > {p2:.2f} > {p3:.2f}, broke {bot:.2f}")

    # Darvas box: top = a 20-bar high that then held for 3+ bars
    if i >= 25:
        jt = max(range(i - 15, i - 3), key=lambda j: (h[j], j))
        top = h[jt]
        if top >= max(h[max(0, jt - 20):jt + 1]) and max(h[jt + 1:i]) < top:
            bot = min(l[jt:i])
            if atr <= top - bot <= 6 * atr and _fresh_up(S, i, top):
                add("darvas_up", 1, bot - 0.1 * atr, top + (top - bot), f"box {bot:.2f}–{top:.2f}")
        jb = min(range(i - 15, i - 3), key=lambda j: (l[j], -j))
        bot = l[jb]
        if bot <= min(l[max(0, jb - 20):jb + 1]) and min(l[jb + 1:i]) > bot:
            top = max(h[jb:i])
            if atr <= top - bot <= 6 * atr and _fresh_down(S, i, bot):
                add("darvas_down", -1, top + 0.1 * atr, bot - (top - bot), f"box {bot:.2f}–{top:.2f}")

    # high-tight flag (daily): ~90%+ run-up, shallow flag, breakout
    if not S.intraday and i >= 60:
        jl = min(range(i - 50, i - 10), key=lambda j: l[j])
        jh = max(range(jl, i - 2), key=lambda j: (h[j], j))
        lo, hi = l[jl], h[jh]
        if lo > 0 and hi / lo >= 1.9 and i - jh >= 3 and min(l[jh:i]) >= 0.75 * hi and _fresh_up(S, i, max(h[jh:i])):
            add("htf", 1, min(l[jh:i]) - 0.1 * atr, c[i] + 0.5 * (hi - lo), f"pole +{(hi / lo - 1) * 100:.0f}%, flag low {min(l[jh:i]):.2f}")

    # island reversals (2-10 stranded bars between two gaps)
    for k in range(2, 11):
        a = i - k                                   # first stranded bar
        if a < 2:
            break
        isl_h, isl_l = max(h[a:i]), min(l[a:i])
        if h[a] < l[a - 1] and isl_h < l[a - 1] and l[i] > isl_h and white(i):
            add("island_bull", 1, isl_l - 0.1 * atr, None, f"{k}-bar island {isl_l:.2f}–{isl_h:.2f}")
            break
        if l[a] > h[a - 1] and isl_l > h[a - 1] and h[i] < isl_l and black(i):
            add("island_bear", -1, isl_h + 0.1 * atr, None, f"{k}-bar island {isl_l:.2f}–{isl_h:.2f}")
            break

    # 52-week (250-bar) breakout on daily candles
    if not S.intraday and i >= 252:
        hh, hp = max(h[i - 250:i]), max(h[i - 251:i - 1])
        ll, lp = min(l[i - 250:i]), min(l[i - 251:i - 1])
        if c[i] > hh and c[i - 1] <= hp:
            add("high52_up", 1, max(min(l[i - 10:i + 1]), c[i] - 2.5 * atr), None, f"new 52-week high above {hh:.2f}")
        if c[i] < ll and c[i - 1] >= lp:
            add("low52_down", -1, min(max(h[i - 10:i + 1]), c[i] + 2.5 * atr), None, f"new 52-week low below {ll:.2f}")

    # outside-bar key reversal
    rng = h[i] - l[i]
    if rng >= atr and h[i] > h[i - 1] and l[i] < l[i - 1]:
        if c[i] > h[i - 1] and down_ctx2:
            add("outside_rev_bull", 1, l[i] - 0.1 * atr, None, "took out the prior low, closed above the prior high")
        if c[i] < l[i - 1] and up_ctx2:
            add("outside_rev_bear", -1, h[i] + 0.1 * atr, None, "took out the prior high, closed below the prior low")

    # floor-trader pivots: first test of the day that holds
    pv = S.piv[i]
    if pv:
        day0 = (S.t[i] + 19800) // 86400
        first = i
        while first > 0 and (S.t[first - 1] + 19800) // 86400 == day0:
            first -= 1
        for name in ("S2", "S1", "P"):
            lv = pv[name]
            if l[i] <= lv + 0.1 * atr and c[i] > lv and white(i) and c[i] >= l[i] + 0.5 * rng and (i == first or min(l[first:i]) > lv):
                nxt = [pv[x] for x in ("S1", "P", "R1", "R2") if pv[x] > c[i] + 0.3 * atr]
                add("pivot_bounce", 1, lv - 0.5 * atr, nxt[0] if nxt else None, f"held {name} {lv:.2f}")
                break
        for name in ("R2", "R1", "P"):
            lv = pv[name]
            if h[i] >= lv - 0.1 * atr and c[i] < lv and black(i) and c[i] <= h[i] - 0.5 * rng and (i == first or max(h[first:i]) < lv):
                nxt = [pv[x] for x in ("R1", "P", "S1", "S2") if pv[x] < c[i] - 0.3 * atr]
                add("pivot_reject", -1, lv + 0.5 * atr, nxt[0] if nxt else None, f"rejected at {name} {lv:.2f}")
                break

    # Fibonacci golden pocket (61.8-65%) on the latest confirmed swing
    if PH and PL:
        (jh, hv), (jl, lv) = PH[-1], PL[-1]
        if jl < jh and hv - lv >= 3 * atr and i > jh:                       # up-swing low -> high, now pulling back
            z1, z2, deep = hv - 0.618 * (hv - lv), hv - 0.65 * (hv - lv), hv - 0.786 * (hv - lv)
            if l[i] <= z1 and l[i] >= deep and c[i] > z1 and white(i) and min(l[jh + 1:i] or [hv]) > z1:
                add("fib_bounce", 1, deep - 0.2 * atr, hv, f"swing {lv:.2f}→{hv:.2f}, pocket {z2:.2f}–{z1:.2f}")
        if jh < jl and hv - lv >= 3 * atr and i > jl:                       # down-swing high -> low, now bouncing
            z1, z2, deep = lv + 0.618 * (hv - lv), lv + 0.65 * (hv - lv), lv + 0.786 * (hv - lv)
            if h[i] >= z1 and h[i] <= deep and c[i] < z1 and black(i) and max(h[jl + 1:i] or [lv]) < z1:
                add("fib_reject", -1, deep + 0.2 * atr, lv, f"swing {hv:.2f}→{lv:.2f}, pocket {z1:.2f}–{z2:.2f}")


def _repo_triggers(S, i, add, PH, PL, tol, down_ctx, up_ctx, down_ctx2, up_ctx2):
    """Patterns and systems adopted from the ATS GitHub directory (TA-Lib, ta, finta, SMC, VCP, Connors...)."""
    o, h, l, c, v, atr = S.o, S.h, S.l, S.c, S.v, S.atr[i]
    body = lambda j: abs(c[j] - o[j])
    white = lambda j: c[j] > o[j]
    black = lambda j: c[j] < o[j]

    def cross_up(a, b, j=i):
        return _ok(a[j], b[j], a[j - 1], b[j - 1]) and a[j] > b[j] and a[j - 1] <= b[j - 1]

    def cross_dn(a, b, j=i):
        return _ok(a[j], b[j], a[j - 1], b[j - 1]) and a[j] < b[j] and a[j - 1] >= b[j - 1]

    def lvl_up(a, level):
        return _ok(a[i], a[i - 1]) and a[i] > level >= a[i - 1]

    def lvl_dn(a, level):
        return _ok(a[i], a[i - 1]) and a[i] < level <= a[i - 1]

    lo5, hi5 = min(l[i - 5:i + 1]), max(h[i - 5:i + 1])

    # ---------------- TA-Lib candlesticks
    if i >= 4:
        if all(black(j) for j in (i - 3, i - 2, i - 1)) and c[i - 3] > c[i - 2] > c[i - 1] and white(i) \
                and o[i] <= c[i - 1] and c[i] > o[i - 3] and body(i - 3) >= 0.4 * atr:
            add("three_line_strike_bull", 1, min(l[i - 3:i + 1]) - 0.1 * atr, None, "white bar wiped out three falling bars")
        if all(white(j) for j in (i - 3, i - 2, i - 1)) and c[i - 3] < c[i - 2] < c[i - 1] and black(i) \
                and o[i] >= c[i - 1] and c[i] < o[i - 3] and body(i - 3) >= 0.4 * atr:
            add("three_line_strike_bear", -1, max(h[i - 3:i + 1]) + 0.1 * atr, None, "black bar wiped out three rising bars")
    rng1 = h[i - 1] - l[i - 1]
    doji1 = rng1 > 0 and body(i - 1) <= 0.1 * rng1
    if doji1 and body(i - 2) >= 0.6 * atr and body(i) >= 0.5 * atr:
        if black(i - 2) and white(i) and h[i - 1] < l[i - 2] and l[i] > h[i - 1]:
            add("abandoned_baby_bull", 1, l[i - 1] - 0.1 * atr, None, f"doji island at {l[i - 1]:.2f}")
        if white(i - 2) and black(i) and l[i - 1] > h[i - 2] and h[i] < l[i - 1]:
            add("abandoned_baby_bear", -1, h[i - 1] + 0.1 * atr, None, f"doji island at {h[i - 1]:.2f}")
    rng = h[i] - l[i]
    if rng >= atr and body(i) >= 0.6 * rng:
        if white(i) and o[i] - l[i] <= 0.05 * rng and down_ctx2 and o[i] < c[i - 1]:
            add("belt_hold_bull", 1, l[i] - 0.1 * atr, None, "opened on its low and drove up")
        if black(i) and h[i] - o[i] <= 0.05 * rng and up_ctx2 and o[i] > c[i - 1]:
            add("belt_hold_bear", -1, h[i] + 0.1 * atr, None, "opened on its high and drove down")
    if i >= 4 and h[i - 2] <= h[i - 3] and l[i - 2] >= l[i - 3]:            # bar i-2 is an inside bar
        ih, il = h[i - 2], l[i - 2]
        if l[i - 1] < il and c[i - 1] < il + 0.5 * (ih - il) and c[i] > ih and c[i - 1] <= ih:
            add("hikkake_bull", 1, l[i - 1] - 0.1 * atr, None, f"false break under {il:.2f}, back above {ih:.2f}")
        if h[i - 1] > ih and c[i - 1] > ih - 0.5 * (ih - il) and c[i] < il and c[i - 1] >= il:
            add("hikkake_bear", -1, h[i - 1] + 0.1 * atr, None, f"false break over {ih:.2f}, back below {il:.2f}")

    # ---------------- NR7
    if i >= 8:
        r7 = [h[j] - l[j] for j in range(i - 7, i)]
        if r7[-1] < min(r7[:-1]):
            if c[i] > h[i - 1] and c[i - 1] <= h[i - 1]:
                add("nr7_up", 1, l[i - 1] - 0.1 * atr, None, f"NR7 broken above {h[i - 1]:.2f}")
            elif c[i] < l[i - 1]:
                add("nr7_down", -1, h[i - 1] + 0.1 * atr, None, f"NR7 broken below {l[i - 1]:.2f}")

    # ---------------- VCP (Minervini): shrinking pullbacks in an uptrend, then a pivot breakout
    up_trend = _ok(S.sma50[i]) and c[i] > S.sma50[i] or (not _ok(S.sma50[i]) and _ok(S.ema50[i]) and c[i] > S.ema50[i])
    if up_trend and len(PH) >= 2:
        depths = []
        for idx, (jh, hv) in enumerate(PH[-4:]):
            nxt = PH[-4:][idx + 1][0] if idx + 1 < len(PH[-4:]) else i
            lows = [pv for (jl, pv) in PL if jh < jl < nxt]
            if lows:
                depths.append((hv, min(lows)))
        if len(depths) >= 2:
            ds = [(hv - lv) / hv for hv, lv in depths]
            shrinking = all(ds[k + 1] <= 0.8 * ds[k] for k in range(len(ds) - 1))
            pivot = PH[-1][1]
            top = max(hv for hv, _ in depths)
            if shrinking and ds[0] * c[i] >= 2 * atr and pivot >= 0.9 * top and _fresh_up(S, i, pivot):
                add("vcp", 1, depths[-1][1] - 0.1 * atr, c[i] + ds[0] * pivot,
                    f"{len(ds)} contractions " + " → ".join(f"{d * 100:.1f}%" for d in ds) + f", pivot {pivot:.2f}")

    # ---------------- smart money concepts: structure from confirmed swings
    if len(PH) >= 2 and len(PL) >= 2:
        (h1, h2), (l1, l2) = (PH[-2][1], PH[-1][1]), (PL[-2][1], PL[-1][1])
        up_struct, dn_struct = h2 > h1 and l2 > l1, h2 < h1 and l2 < l1
        if _fresh_up(S, i, h2):
            if up_struct:
                add("bos_up", 1, max(l2, c[i] - 2.5 * atr) - 0.1 * atr, None, f"higher highs/lows, broke {h2:.2f}")
            elif dn_struct:
                add("choch_up", 1, l2 - 0.1 * atr, None, f"down-structure broken: close above lower high {h2:.2f}")
        if _fresh_down(S, i, l2):
            if dn_struct:
                add("bos_down", -1, min(h2, c[i] + 2.5 * atr) + 0.1 * atr, None, f"lower highs/lows, broke {l2:.2f}")
            elif up_struct:
                add("choch_down", -1, h2 + 0.1 * atr, None, f"up-structure broken: close below higher low {l2:.2f}")
    # fair-value gaps: most recent unfilled 3-bar imbalance in the last 30 bars, first retest
    for j in range(i - 2, max(i - 30, 3), -1):
        if l[j] > h[j - 2] and l[j] - h[j - 2] >= 0.3 * atr:                         # bullish gap (h[j-2], l[j])
            gt, gb = l[j], h[j - 2]
            if min(l[j + 1:i]) > gt and l[i] <= gt and l[i] >= gb - 0.1 * atr and c[i] > gt and white(i):
                add("fvg_up", 1, gb - 0.2 * atr, None, f"retest of gap {gb:.2f}–{gt:.2f}")
            break
        if h[j] < l[j - 2] and l[j - 2] - h[j] >= 0.3 * atr:                         # bearish gap (h[j], l[j-2])
            gb, gt = h[j], l[j - 2]
            if max(h[j + 1:i]) < gb and h[i] >= gb and h[i] <= gt + 0.1 * atr and c[i] < gb and black(i):
                add("fvg_down", -1, gt + 0.2 * atr, None, f"retest of gap {gb:.2f}–{gt:.2f}")
            break

    # ---------------- momentum systems (ta / finta)
    if cross_up(S.aroon_up, S.aroon_dn) and S.aroon_up[i] >= 70:
        add("aroon_up", 1, lo5 - 0.2 * atr, None, f"Aroon up {S.aroon_up[i]:.0f} / down {S.aroon_dn[i]:.0f}")
    if cross_up(S.aroon_dn, S.aroon_up) and S.aroon_dn[i] >= 70:
        add("aroon_down", -1, hi5 + 0.2 * atr, None, f"Aroon down {S.aroon_dn[i]:.0f} / up {S.aroon_up[i]:.0f}")
    if cross_up(S.vi_p, S.vi_m):
        add("vortex_up", 1, lo5 - 0.2 * atr, None, f"VI+ {S.vi_p[i]:.2f} > VI- {S.vi_m[i]:.2f}")
    if cross_up(S.vi_m, S.vi_p):
        add("vortex_down", -1, hi5 + 0.2 * atr, None, f"VI- {S.vi_m[i]:.2f} > VI+ {S.vi_p[i]:.2f}")
    if cross_up(S.trix, S.trix_sig):
        add("trix_up", 1, lo5 - 0.2 * atr, None, f"TRIX {S.trix[i]:+.3f}")
    if cross_dn(S.trix, S.trix_sig):
        add("trix_down", -1, hi5 + 0.2 * atr, None, f"TRIX {S.trix[i]:+.3f}")
    if cross_up(S.tsi, S.tsi_sig) and S.tsi[i] < 0:
        add("tsi_up", 1, lo5 - 0.2 * atr, None, f"TSI {S.tsi[i]:.1f}")
    if cross_dn(S.tsi, S.tsi_sig) and S.tsi[i] > 0:
        add("tsi_down", -1, hi5 + 0.2 * atr, None, f"TSI {S.tsi[i]:.1f}")
    if lvl_up(S.ao, 0.0):
        add("ao_up", 1, lo5 - 0.2 * atr, None, f"AO {S.ao[i]:+.2f}")
    if lvl_dn(S.ao, 0.0):
        add("ao_down", -1, hi5 + 0.2 * atr, None, f"AO {S.ao[i]:+.2f}")
    if S.has_vol:
        if lvl_up(S.mfi, 20.0):
            add("mfi_os", 1, lo5 - 0.2 * atr, None, f"MFI {S.mfi[i - 1]:.0f} → {S.mfi[i]:.0f}")
        if lvl_dn(S.mfi, 80.0):
            add("mfi_ob", -1, hi5 + 0.2 * atr, None, f"MFI {S.mfi[i - 1]:.0f} → {S.mfi[i]:.0f}")
    if lvl_up(S.willr, -80.0):
        add("willr_os", 1, lo5 - 0.2 * atr, None, f"%R {S.willr[i]:.0f}")
    if lvl_dn(S.willr, -20.0):
        add("willr_ob", -1, hi5 + 0.2 * atr, None, f"%R {S.willr[i]:.0f}")
    if _ok(S.rsi2[i], S.sma200[i], S.sma5[i]):
        if c[i] > S.sma200[i] and S.rsi2[i] < 10:
            add("rsi2_dip", 1, lo5 - 0.5 * atr, S.sma5[i] if S.sma5[i] > c[i] else None, f"RSI(2) {S.rsi2[i]:.0f}, above SMA200")
        if c[i] < S.sma200[i] and S.rsi2[i] > 90:
            add("rsi2_pop", -1, hi5 + 0.5 * atr, S.sma5[i] if S.sma5[i] < c[i] else None, f"RSI(2) {S.rsi2[i]:.0f}, below SMA200")

    # ---------------- trend entries
    hm = S.hma
    if i >= 3 and _ok(hm[i], hm[i - 1], hm[i - 2]):
        if hm[i] > hm[i - 1] and hm[i - 1] <= hm[i - 2]:
            add("hull_up", 1, lo5 - 0.2 * atr, None, f"Hull MA turning up at {hm[i]:.2f}")
        if hm[i] < hm[i - 1] and hm[i - 1] >= hm[i - 2]:
            add("hull_down", -1, hi5 + 0.2 * atr, None, f"Hull MA turning down at {hm[i]:.2f}")
    ho, hc = S.ha_o, S.ha_c
    if i >= 5:
        if hc[i] > ho[i] and all(hc[j] < ho[j] for j in range(i - 3, i)):
            add("ha_up", 1, lo5 - 0.2 * atr, None, "first green Heikin-Ashi after a red run")
        if hc[i] < ho[i] and all(hc[j] > ho[j] for j in range(i - 3, i)):
            add("ha_down", -1, hi5 + 0.2 * atr, None, "first red Heikin-Ashi after a green run")
    if S.ch_dir[i] and S.ch_dir[i - 1] and S.ch_dir[i] != S.ch_dir[i - 1]:
        if S.ch_dir[i] > 0 and _ok(S.ch_long[i]) and S.ch_long[i] < c[i]:
            add("chand_up", 1, S.ch_long[i], None, f"chandelier long stop {S.ch_long[i]:.2f}")
        elif S.ch_dir[i] < 0 and _ok(S.ch_short[i]) and S.ch_short[i] > c[i]:
            add("chand_down", -1, S.ch_short[i], None, f"chandelier short stop {S.ch_short[i]:.2f}")

    _level_triggers(S, i, add, PH, PL, down_ctx2, up_ctx2)

    # ---------------- volume
    if S.has_vol and i >= 22:
        ob = S.obv
        if ob[i] > max(ob[i - 20:i]) and ob[i - 1] <= max(ob[i - 21:i - 1]) and _ok(S.ema21[i]) and c[i] > S.ema21[i]:
            add("obv_up", 1, lo5 - 0.2 * atr, None, "OBV at a 20-bar high")
        if ob[i] < min(ob[i - 20:i]) and ob[i - 1] >= min(ob[i - 21:i - 1]) and _ok(S.ema21[i]) and c[i] < S.ema21[i]:
            add("obv_down", -1, hi5 + 0.2 * atr, None, "OBV at a 20-bar low")
        if lvl_up(S.cmf, 0.05):
            add("cmf_up", 1, lo5 - 0.2 * atr, None, f"CMF {S.cmf[i]:+.2f}")
        if lvl_dn(S.cmf, -0.05):
            add("cmf_down", -1, hi5 + 0.2 * atr, None, f"CMF {S.cmf[i]:+.2f}")
        if _ok(S.vol20[i]) and S.vol20[i] > 0 and v[i] >= 2.5 * S.vol20[i] and rng > 0:
            lower, upper = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
            if down_ctx2 and lower >= 0.4 * rng and c[i] >= l[i] + 0.5 * rng:
                add("climax_bull", 1, l[i] - 0.15 * atr, None, f"{v[i] / S.vol20[i]:.1f}× volume, rejected the lows")
            if up_ctx2 and upper >= 0.4 * rng and c[i] <= l[i] + 0.5 * rng:
                add("climax_bear", -1, h[i] + 0.15 * atr, None, f"{v[i] / S.vol20[i]:.1f}× volume, rejected the highs")


# ------------------------------------------------------------------ bias votes at bar i
def bias(S, i, enabled, news=None):
    votes = []
    c = S.c[i]

    def vote(vid, v, w, why):
        if vid in enabled:
            votes.append({"id": vid, "vote": max(-1.0, min(1.0, v)), "w": w, "why": why})

    if _ok(S.sma50[i], S.sma200[i]):
        v = 1 if S.sma50[i] > S.sma200[i] else -1
        vote("trend", v * (1 if (c > S.sma50[i]) == (v > 0) else 0.5), 1.5,
             f"SMA50 {S.sma50[i]:.2f} {'>' if v > 0 else '<'} SMA200 {S.sma200[i]:.2f} ({'golden' if v > 0 else 'death'} cross regime)")
    elif _ok(S.ema21[i], S.ema50[i]):
        v = 1 if S.ema21[i] > S.ema50[i] else -1
        vote("trend", v * 0.7, 1.2, f"EMA21 {'>' if v > 0 else '<'} EMA50 (short history, no SMA200 yet)")
    if _ok(S.ema5[i], S.ema8[i], S.ema13[i]):
        a, b, d = S.ema5[i], S.ema8[i], S.ema13[i]
        if a > b > d:
            vote("fib", 1, 1.0, "EMA 5 > 8 > 13 stacked up")
        elif a < b < d:
            vote("fib", -1, 1.0, "EMA 5 < 8 < 13 stacked down")
        else:
            vote("fib", 0, 0.5, "EMA 5/8/13 tangled (consolidation)")
    if _ok(S.adx[i], S.pdi[i], S.mdi[i]):
        adx, p, m = S.adx[i], S.pdi[i], S.mdi[i]
        d = 1 if p > m else -1
        if adx >= 25:
            vote("adx", d, 1.2, f"ADX {adx:.0f} trending, {'+DI' if d > 0 else '-DI'} leads")
        elif adx >= 20:
            vote("adx", d * 0.5, 0.8, f"ADX {adx:.0f} trend forming")
        else:
            vote("adx", 0, 0.6, f"ADX {adx:.0f} < 20: ranging market")
    if _ok(S.macd[i], S.macd_sig[i], S.macd_hist[i - 1]):
        hs = S.macd_hist[i]
        v = (0.6 if hs > 0 else -0.6) + (0.4 if hs > S.macd_hist[i - 1] else -0.4)
        vote("macd", v, 1.0, f"MACD hist {hs:+.2f} ({'rising' if hs > S.macd_hist[i - 1] else 'falling'})")
    if _ok(S.rsi[i]):
        r = S.rsi[i]
        v = (r - 50) / 25
        why = f"RSI {r:.0f}"
        if r > 75:
            v, why = 0.2, why + " overbought (don't chase)"
        elif r < 25:
            v, why = -0.2, why + " oversold (don't chase)"
        vote("rsi", v, 0.8, why)
    if S.st_dir[i]:
        vote("supertrend", S.st_dir[i], 0.8, f"Supertrend {'up' if S.st_dir[i] > 0 else 'down'} ({S.st[i]:.2f})")
    if _ok(S.span_a[i], S.span_b[i]):
        top, bot = max(S.span_a[i], S.span_b[i]), min(S.span_a[i], S.span_b[i])
        vote("cloud", 1 if c > top else -1 if c < bot else 0, 0.7,
             f"price {'above' if c > top else 'below' if c < bot else 'inside'} the cloud ({bot:.2f}–{top:.2f})")
    if S.sar_dir[i]:
        vote("psar", S.sar_dir[i], 0.5, f"SAR {S.sar[i]:.2f} {'below' if S.sar_dir[i] > 0 else 'above'} price")
    if _ok(S.aroon_up[i], S.aroon_dn[i]):
        d = (S.aroon_up[i] - S.aroon_dn[i]) / 100
        vote("aroon", d, 0.6, f"Aroon up {S.aroon_up[i]:.0f} / down {S.aroon_dn[i]:.0f}")
    if _ok(S.vi_p[i], S.vi_m[i]):
        vote("vortex", max(-1, min(1, (S.vi_p[i] - S.vi_m[i]) * 4)), 0.5, f"VI+ {S.vi_p[i]:.2f} vs VI- {S.vi_m[i]:.2f}")
    if S.has_vol and _ok(S.cmf[i], S.mfi[i]):
        fv = max(-1, min(1, S.cmf[i] * 5)) * 0.5 + max(-1, min(1, (S.mfi[i] - 50) / 30)) * 0.5
        vote("flow", fv, 0.7, f"CMF {S.cmf[i]:+.2f}, MFI {S.mfi[i]:.0f}")
    if S.has_vol and _ok(S.obv_ema[i]):
        vote("obv", 1 if S.obv[i] > S.obv_ema[i] else -1, 0.5, f"OBV {'above' if S.obv[i] > S.obv_ema[i] else 'below'} its 20-EMA")
    if i >= 1 and _ok(S.hma[i], S.hma[i - 1]):
        vote("hull", 1 if S.hma[i] > S.hma[i - 1] else -1, 0.6, f"Hull MA {'rising' if S.hma[i] > S.hma[i - 1] else 'falling'} ({S.hma[i]:.2f})")
    if i >= 1 and _ok(S.bull_power[i], S.bear_power[i], S.bear_power[i - 1]):
        bp, br = S.bull_power[i], S.bear_power[i]
        ev = (0.5 if bp > 0 else -0.5) + (0.5 if br > S.bear_power[i - 1] else -0.5)
        vote("elder", ev, 0.5, f"bull power {bp:+.2f}, bear power {br:+.2f}")
    if i >= 2:
        g = [S.ha_c[j] > S.ha_o[j] for j in (i - 2, i - 1, i)]
        vote("ha", (sum(g) - 1.5) / 1.5, 0.5, f"Heikin-Ashi {sum(g)}/3 green")
    if S.intraday and _ok(S.vwap[i]):
        vote("vwap", 1 if c > S.vwap[i] else -1, 0.6, f"price {'above' if c > S.vwap[i] else 'below'} VWAP {S.vwap[i]:.2f}")
    if news and "news" in enabled and (news.get("n") or abs(news.get("mood") or 0) >= 0.05):
        vote("news", float(news.get("score") or 0), 1.2, news.get("why") or "news")
    tw = sum(v["w"] for v in votes)
    score = sum(v["vote"] * v["w"] for v in votes) / tw if tw else 0.0
    return score, votes


# ------------------------------------------------------------------ the decision
SWING_LOOKBACK, SWING_EXIT = 55, 20


def swing_stop(S, i):
    """Turtle exit level: lowest low of the last 20 closed bars (only ever moves up while trailing)."""
    return min(S.l[max(0, i - SWING_EXIT + 1):i + 1])


def _swing_evaluate(S, i, P):
    """Turtle-style trend entry: buy a close at a new 55-day high while price is above its 200-day average;
    stop / exit = close below the 20-day low.  Long only, few trades, long holds.  On 10 years of NIFTY 50
    daily data after Indian charges it was profitable overall, but only thanks to strong bull years (2020,
    2023); it lost in 2018, 2019, 2022 and 2024-2026 (see tests/swing_model_report.txt)."""
    c, atr = S.c[i], S.atr[i] if _ok(S.atr[i]) else None
    b_score, votes = bias(S, i, set(P["bias"]), P.get("news"))
    out = {"signal": "WAIT", "dir": 0, "score": 0.0, "bias": round(b_score, 3), "votes": votes, "triggers": [], "news": P.get("news"),
           "price": c, "atr": atr, "adx": S.adx[i] if _ok(S.adx[i]) else None, "time": S.t[i], "entry": None, "stop": None,
           "target": None, "rr": None, "reasons": [], "conf": 0}
    if i < SWING_LOOKBACK + 1 or not _ok(S.sma200[i]):
        out["reasons"] = ["needs 200+ daily candles of history"]
        return out
    hi = max(S.h[i - SWING_LOOKBACK:i])
    above = c > S.sma200[i]
    if not above:
        out["reasons"] = [f"price {c:.2f} is below its 200-day average {S.sma200[i]:.2f} - no uptrend, waiting"]
        out["conf"] = 0
        return out
    if c < hi:
        out["reasons"] = [f"uptrend, waiting for a close above the 55-day high {hi:.2f} ({100 * (hi / c - 1):.1f}% away)"]
        out["conf"] = round(max(0, 60 - 400 * (hi / c - 1)))
        return out
    stop = swing_stop(S, i)
    if atr and c - stop < 0.5 * atr:
        stop = c - 2 * atr
    risk = c - stop
    nw = P.get("news") or {}
    out.update(dir=1, entry=c, stop=round(stop, 4), target=round(c + 20 * risk, 4), rr=20.0, primary="high55_up",
               score=1.0, conf=85, triggers=[{"id": "high55_up", "dir": 1, "w": 1.0, "stop": stop, "target": None, "lag": 0,
                                              "note": f"close {c:.2f} above the 55-day high {hi:.2f}, above SMA200", "notes": []}])
    if P.get("news_veto", True) and "news" in P["bias"] and nw.get("veto_buy"):
        out["reasons"] = [f"fresh high-impact negative news: “{nw['veto_buy']}”"]
        return out
    out["signal"] = "BUY"
    out["reasons"] = [f"Turtle breakout: new 55-day high above the 200-day average; exit below the 20-day low ({stop:.2f})"]
    return out


def evaluate(S, i, params=None):
    P = dict(DEFAULTS, **(params or {}))
    if P.get("swing"):
        return _swing_evaluate(S, i, P)
    enabled_trig = {t for g in P["groups"] for t in GROUPS.get(g, [])} - set(P.get("disabled") or [])
    b_score, votes = bias(S, i, set(P["bias"]), P.get("news"))
    c, atr = S.c[i], S.atr[i] if _ok(S.atr[i]) else None
    trig = [dict(t, lag=0) for t in triggers(S, i) if t["id"] in enabled_trig]
    # a setup from the last `carry` bars still counts while price is near it and its stop is intact
    for lag in range(1, int(P.get("carry", 2)) + 1):
        if i - lag < 30 or not atr:
            break
        for t in triggers(S, i - lag):
            if t["id"] not in enabled_trig or any(x["id"] == t["id"] for x in trig):
                continue
            d, c0 = t["dir"], S.c[i - lag]
            if (c - c0) * d > 0.5 * atr or (c - c0) * d < -0.75 * atr:
                continue          # ran away, or already failing
            if t["stop"] is not None and (c - t["stop"]) * d <= 0:
                continue
            if t["target"] is not None and (t["target"] - c) * d <= 0:
                continue
            trig.append(dict(t, lag=lag))
    adx = S.adx[i] if _ok(S.adx[i]) else None
    vol_ok = _ok(S.vol20[i]) and S.vol20[i] > 0 and S.v[i] >= 1.5 * S.vol20[i]
    long_trend = votes and next((v["vote"] for v in votes if v["id"] == "trend"), 0)

    ch = S.chop[i] if _ok(S.chop[i]) else None
    scored = []
    for t in trig:
        w = TRIGGER_W.get(t["id"], 0.5)
        notes = []
        if ch is not None and ch > 61.8:
            if t["id"] in BREAKOUTS:
                w *= 0.75
                notes.append(f"choppy market (CHOP {ch:.0f}): breakouts often fail")
            elif t["id"] in MEAN_REVERSION:
                w *= 1.15
                notes.append(f"choppy market (CHOP {ch:.0f}) suits mean reversion")
        elif ch is not None and ch < 38.2:
            if t["id"] in BREAKOUTS:
                w *= 1.1
                notes.append(f"trending market (CHOP {ch:.0f}) suits breakouts")
            elif t["id"] in MEAN_REVERSION:
                w *= 0.85
                notes.append(f"trending market (CHOP {ch:.0f}): fading moves is risky")
        if t.get("lag"):
            w *= 0.9 ** t["lag"]
            notes.append(f"printed {t['lag']} bar{'s' if t['lag'] > 1 else ''} ago, still valid")
        if t["id"] in BREAKOUTS and adx is not None and adx < 18 and t["id"] not in ("rect_up", "rect_down", "nr4_up", "nr4_down"):
            w *= 0.6
            notes.append("ADX low: weak breakout")
        if t["id"] in ("donchian_up", "donchian_down", "high55_up", "low55_down", "orb_up", "orb_down") and long_trend and (long_trend > 0) != (t["dir"] > 0):
            w *= 0.3
            notes.append("against the trend (CFI: trade breakouts only with the trend)")
        if t["id"] in REVERSAL_UP and long_trend > 0:
            w *= 1.15
            notes.append("reversal up inside a larger uptrend")
        if t["id"] in REVERSAL_DOWN and long_trend < 0:
            w *= 1.15
            notes.append("reversal down inside a larger downtrend")
        if P.get("volume_confirm") and S.v[i] > 0 and t["id"] in BREAKOUTS | {"gap_up", "gap_down", "pipe_bottom"}:
            if vol_ok:
                w *= 1.2
                notes.append(f"volume {S.v[i] / S.vol20[i]:.1f}× average confirms")
            elif _ok(S.vol20[i]) and S.vol20[i] > 0:
                w *= 0.8
                notes.append("no volume confirmation")
        scored.append(dict(t, w=min(w, 1.0), notes=notes))

    out = {"signal": "WAIT", "dir": 0, "score": 0.0, "bias": round(b_score, 3), "votes": votes, "triggers": scored, "news": P.get("news"),
           "price": c, "atr": atr, "adx": adx, "time": S.t[i], "entry": None, "stop": None, "target": None, "rr": None,
           "reasons": []}
    cands = []
    for d in (1, -1):
        mine = [t for t in scored if t["dir"] == d]
        if not mine:
            continue
        best = max(mine, key=lambda t: t["w"])
        strength = min(1.0, best["w"] + 0.15 * (len(mine) - 1))
        aligned = b_score * d
        combined = max(0.0, 0.55 * aligned + 0.45 * strength)
        stop = best["stop"]
        if stop is None or (d > 0 and stop >= c) or (d < 0 and stop <= c):
            stop = c - d * P["atr_stop"] * (atr or c * 0.01)
        risk = abs(c - stop)
        if atr and risk < 0.5 * atr:          # stops tighter than half an ATR get hit by noise
            stop, risk = c - d * 0.5 * atr, 0.5 * atr
        target = best["target"]
        if target is None or (target - c) * d < P["min_rr"] * risk:
            target = c + d * max(2.0, P["min_rr"]) * risk
        fixed = _overrides(P)
        if fixed[0]:
            stop = c * (1 - d * fixed[0] / 100)
            risk = abs(c - stop)
        if fixed[1]:
            target = c * (1 + d * fixed[1] / 100)
        elif fixed[0]:
            target = c + d * max(2.0, P["min_rr"]) * risk
        rr = abs(target - c) / risk if risk else 0
        reasons, ok = [], True
        nw = P.get("news") or {}
        if P.get("news_veto", True) and "news" in P["bias"]:
            if d > 0 and nw.get("veto_buy"):
                ok = False
                reasons.append(f"fresh high-impact negative news: “{nw['veto_buy']}”")
            if d < 0 and nw.get("veto_sell"):
                ok = False
                reasons.append(f"fresh high-impact positive news: “{nw['veto_sell']}”")
        if d < 0 and not P["allow_short"]:
            ok = False
            reasons.append(f"only a bearish setup ({CATALOGUE.get(best['id'], (best['id'],))[0]}) printed - you chose Long only, "
                           "so the bot doesn't sell short; waiting for a buy setup")
        if combined * 100 < P["min_conf"]:
            ok = False
            reasons.append(f"confidence {combined * 100:.0f}% < {P['min_conf']:.0f}%")
        if aligned < 0.05 and P.get("require_trend", True):
            ok = False
            reasons.append("trend/momentum filters do not agree (the stock is moving the other way)")
        if rr < P["min_rr"] and not (fixed[0] and fixed[1]):     # your own SL% + target% override the R:R floor
            ok = False
            reasons.append(f"reward:risk {rr:.1f} < {P['min_rr']}")
        cands.append({"ok": ok, "combined": combined, "allowed": d > 0 or P["allow_short"],
                      "sig": {"dir": d, "score": round(combined * d, 3), "entry": c, "stop": round(stop, 4),
                              "target": round(target, 4), "rr": round(rr, 2), "primary": best["id"]},
                      "reasons": reasons})
    if cands:
        # a valid setup always wins; a rejected one (e.g. a short in long-only mode) never hides it
        pick = max(cands, key=lambda x: (x["ok"], x["allowed"], x["combined"]))
        d = pick["sig"]["dir"]
        out.update(pick["sig"], signal=("BUY" if d > 0 else "SELL") if pick["ok"] else "WAIT", reasons=pick["reasons"],
                   conf=round(pick["combined"] * 100))
        other = [x for x in cands if x is not pick and x["combined"] >= pick["combined"] * 0.9]
        if other and pick["ok"]:
            out["reasons"] = [f"note: an opposite {CATALOGUE.get(other[0]['sig']['primary'], ('pattern',))[0]} also printed"]
    if out["dir"] == 0:
        out["reasons"] = ["no pattern completed on the last closed bar — waiting for a breakout / reversal"]
        out["conf"] = round(abs(b_score) * 55)
    return out


def _overrides(P):
    """Optional user stop-loss % and target % (0/None = use the pattern's own levels)."""
    try:
        sl = float(P.get("sl_pct") or 0)
        tp = float(P.get("tp_pct") or 0)
    except (TypeError, ValueError):
        return 0.0, 0.0
    return (sl if 0 < sl < 50 else 0.0), (tp if 0 < tp < 200 else 0.0)


def exit_check(S, i, side, params=None):
    """Signal-based exit for an open position (stops/targets are handled on ticks)."""
    P = dict(DEFAULTS, **(params or {}))
    if P.get("swing"):
        nw = P.get("news") or {}
        if P.get("news_veto", True) and "news" in P["bias"] and side > 0 and nw.get("veto_buy"):
            return f"high-impact negative news: {nw['veto_buy'][:90]}"
        if i >= SWING_EXIT and S.c[i] < min(S.l[i - SWING_EXIT:i]):
            return "closed below the 20-day low (Turtle exit)"
        return None
    enabled_trig = {t for g in P["groups"] for t in GROUPS.get(g, [])} - set(P.get("disabled") or [])
    b_score, _ = bias(S, i, set(P["bias"]), P.get("news"))
    nw = P.get("news") or {}
    if P.get("news_veto", True) and "news" in P["bias"]:
        if side > 0 and nw.get("veto_buy"):
            return f"high-impact negative news: {nw['veto_buy'][:90]}"
        if side < 0 and nw.get("veto_sell"):
            return f"high-impact positive news: {nw['veto_sell'][:90]}"
    against = [t for t in triggers(S, i) if t["id"] in enabled_trig and t["dir"] == -side and TRIGGER_W.get(t["id"], 0) >= 0.5]
    if against and b_score * side <= 0.1:
        return f"opposite pattern: {CATALOGUE[against[0]['id']][0]}"
    if b_score * side <= -0.45:
        return f"trend & momentum flipped (bias {b_score:+.2f})"
    return None


# ------------------------------------------------------------------ costs (approximate, Indian markets)
def _envf(name, default):
    import os
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return float(default)


def _eq_brokerage(turnover):
    """Equity brokerage per executed order. Defaults are deliberately conservative (Angel One's published pages
    disagree: 'lower of Rs 20 or 0.1%, min Rs 5' vs 'Rs 20 or 0.03%'). Set your plan in .env:
    BROKERAGE_PCT, BROKERAGE_MIN, BROKERAGE_MAX."""
    if turnover <= 0:
        return 0.0
    pct, lo, hi = _envf("BROKERAGE_PCT", 0.1), _envf("BROKERAGE_MIN", 5), _envf("BROKERAGE_MAX", 20)
    return min(hi, max(lo, pct / 100 * turnover))


def charges(segment, product, side, qty, price):
    """segment: EQ / FUT / OPT. Approximate brokerage + statutory charges for one order (₹)."""
    turnover = qty * price
    if segment == "OPT":
        brok = 20.0
        stt = 0.001 * turnover if side == "SELL" else 0
        txn = 0.0003503 * turnover
        stamp = 0.00003 * turnover if side == "BUY" else 0
    elif segment == "FUT":
        brok = min(20.0, 0.0003 * turnover)
        stt = 0.0002 * turnover if side == "SELL" else 0
        txn = 0.0000173 * turnover
        stamp = 0.00002 * turnover if side == "BUY" else 0
    elif product == "DELIVERY":
        brok = _eq_brokerage(turnover)
        stt = 0.001 * turnover
        txn = 0.0000297 * turnover
        stamp = 0.00015 * turnover if side == "BUY" else 0
    else:
        brok = _eq_brokerage(turnover)
        stt = 0.00025 * turnover if side == "SELL" else 0
        txn = 0.0000297 * turnover
        stamp = 0.00003 * turnover if side == "BUY" else 0
    sebi = turnover * 1e-6
    dp = _envf("DP_CHARGE", 20) if (segment == "EQ" and product == "DELIVERY" and side == "SELL" and turnover > 0) else 0.0
    gst = 0.18 * (brok + txn + sebi + dp)
    return round(brok + stt + txn + stamp + sebi + dp + gst, 2)


# ------------------------------------------------------------------ backtest
def backtest(bars, params=None, capital=100000.0, risk_pct=1.0, segment="EQ", product="INTRADAY", lot=1, intraday=True,
             amount=None, qty_fixed=None, start_at=None):
    """Walk forward bar by bar with the exact live rules: signal on a closed bar, fill at the next
    open, stops/targets checked inside each bar (stop assumed first if both are touched), ATR
    trailing stop, signal exits, charges on both legs."""
    P = dict(DEFAULTS, **(params or {}))
    S = Series(bars, intraday)
    eq, peak, mdd = capital, capital, 0.0
    trades, pos = [], None
    slip = max(0.0, float(P.get("slippage_pct") or 0)) / 100
    start = min(60, max(30, S.n // 4))
    if start_at:                       # walk-forward: earlier bars only warm the indicators up
        start = max(start, int(start_at))
    in_pos_bars = 0
    for i in range(start, S.n - 1):
        if pos:
            in_pos_bars += 1
            o, h, l = S.o[i], S.h[i], S.l[i]
            side = pos["side"]
            hit = None
            if side > 0 and l <= pos["stop"]:
                hit = (min(o, pos["stop"]), "stop")
            elif side < 0 and h >= pos["stop"]:
                hit = (max(o, pos["stop"]), "stop")
            elif side > 0 and h >= pos["target"]:
                hit = (max(o, pos["target"]), "target")
            elif side < 0 and l <= pos["target"]:
                hit = (min(o, pos["target"]), "target")
            if not hit and intraday and i + 1 < S.n and (S.t[i + 1] + 19800) // 86400 != (S.t[i] + 19800) // 86400:
                hit = (S.c[i], "end of day")
            if not hit:
                why = exit_check(S, i, side, P)
                if why:
                    hit = (S.o[i + 1], why)
            if hit:
                px, why = hit
                px = px * (1 - side * slip)                       # exit fills a little worse
                gross = (px - pos["entry"]) * side * pos["qty"]
                ch = charges(segment, product, "SELL" if side > 0 else "BUY", pos["qty"], px) + pos["ch"]
                pnl = gross - ch
                eq += pnl
                peak = max(peak, eq)
                mdd = max(mdd, (peak - eq) / peak if peak else 0)
                trades.append({"trig": pos["trig"], "side": side, "entry": pos["entry"], "exit": px, "qty": pos["qty"],
                               "pnl": round(pnl, 2), "r": round((px - pos["entry"]) * side / pos["risk"], 2) if pos["risk"] else 0,
                               "why": why, "t_in": pos["t"], "t_out": S.t[i]})
                pos = None
                continue
            # trail (on close) & breakeven after 1R
            if P.get("swing"):
                pos["stop"] = max(pos["stop"], swing_stop(S, i)) if side > 0 else pos["stop"]
            elif _ok(S.atr[i]):
                if side > 0:
                    pos["best"] = max(pos["best"], S.c[i])
                    ns = pos["best"] - P["trail_atr"] * S.atr[i]
                    if pos["best"] - pos["entry"] >= pos["risk"]:
                        ns = max(ns, pos["entry"])
                    pos["stop"] = max(pos["stop"], ns)
                else:
                    pos["best"] = min(pos["best"], S.c[i])
                    ns = pos["best"] + P["trail_atr"] * S.atr[i]
                    if pos["entry"] - pos["best"] >= pos["risk"]:
                        ns = min(ns, pos["entry"])
                    pos["stop"] = min(pos["stop"], ns)
            continue
        sig = evaluate(S, i, P)
        if sig["signal"] in ("BUY", "SELL"):
            if intraday and (S.t[i + 1] + 19800) // 86400 != (S.t[i] + 19800) // 86400:
                continue  # never carry a fresh intraday entry overnight
            side = sig["dir"]
            entry = S.o[i + 1] * (1 + side * slip)                # entry fills a little worse
            risk = abs(entry - sig["stop"])
            if risk <= 0 or (entry - sig["stop"]) * side <= 0:
                continue
            tgt = sig["target"] + (entry - sig["entry"])
            both = all(_overrides(P))
            if not both and (tgt - entry) * side / risk < max(1.0, P["min_rr"] * 0.8):
                continue  # gapped away from the setup - live trading skips these too
            if qty_fixed:
                qty = int(qty_fixed)
            elif amount:
                qty = int(min(float(amount), eq) / entry)
            else:
                qty = int((eq * risk_pct / 100) / risk)
            qty = min(qty, int(eq / entry))
            qty = (qty // lot) * lot
            if qty <= 0:
                continue
            pos = {"side": side, "entry": entry, "stop": sig["stop"], "target": tgt, "qty": qty, "risk": risk,
                   "best": entry, "trig": sig.get("primary"), "t": S.t[i + 1],
                   "ch": charges(segment, product, "BUY" if side > 0 else "SELL", qty, entry)}
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gp, gl = sum(t["pnl"] for t in wins), -sum(t["pnl"] for t in losses)
    extra = _metrics(trades, wins, losses, capital, S, start, in_pos_bars)
    per = {}
    for t in trades:
        s = per.setdefault(t["trig"], {"trades": 0, "wins": 0, "pnl": 0.0, "r": 0.0})
        s["trades"] += 1
        s["wins"] += t["pnl"] > 0
        s["pnl"] += t["pnl"]
        s["r"] += t["r"]
    stats = {k: {"trades": v["trades"], "wins": v["wins"], "pnl": round(v["pnl"], 2), "avg_r": round(v["r"] / v["trades"], 2),
                 "name": CATALOGUE.get(k, (k,))[0]} for k, v in per.items()}
    return {
        "bars": S.n, "from": S.t[0] if S.n else None, "to": S.t[-1] if S.n else None,
        "trades": len(trades), "wins": len(wins), "win_rate": round(100 * len(wins) / len(trades), 1) if trades else 0,
        "net": round(eq - capital, 2), "net_pct": round(100 * (eq - capital) / capital, 2),
        "profit_factor": round(gp / gl, 2) if gl else (None if not gp else 99.0),
        "avg_r": round(sum(t["r"] for t in trades) / len(trades), 2) if trades else 0,
        "max_dd_pct": round(100 * mdd, 2), "per_trigger": stats, "last": trades[-12:], **extra,
    }


def _metrics(trades, wins, losses, capital, S, start, in_pos_bars):
    """quantstats-style figures from the trade list."""
    out = {"expectancy": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "payoff": None, "max_consec_losses": 0,
           "sharpe": None, "sortino": None, "exposure_pct": 0.0, "kelly_pct": None, "equity": []}
    if not trades:
        return out
    n = len(trades)
    out["expectancy"] = round(sum(t["pnl"] for t in trades) / n, 2)
    aw = sum(t["pnl"] for t in wins) / len(wins) if wins else 0.0
    al = -sum(t["pnl"] for t in losses) / len(losses) if losses else 0.0
    out["avg_win"], out["avg_loss"] = round(aw, 2), round(al, 2)
    if al > 0:
        out["payoff"] = round(aw / al, 2)
        wr = len(wins) / n
        out["kelly_pct"] = round(100 * (wr - (1 - wr) / (aw / al)), 1) if aw > 0 else round(-100 * (1 - wr), 1)
    run = best = 0
    for t in trades:
        run = run + 1 if t["pnl"] <= 0 else 0
        best = max(best, run)
    out["max_consec_losses"] = best
    span = max(1, S.n - 1 - start)
    out["exposure_pct"] = round(100 * in_pos_bars / span, 1)
    # daily P&L series -> Sharpe / Sortino (252 trading days)
    day = lambda t: (int(t) + 19800) // 86400
    d0, d1 = day(S.t[start]), day(S.t[-1])
    pnl_by_day = {}
    for t in trades:
        pnl_by_day[day(t["t_out"])] = pnl_by_day.get(day(t["t_out"]), 0.0) + t["pnl"]
    trading_days = sorted({day(x) for x in S.t[start:]})
    eq, rets = capital, []
    for d in trading_days:
        p = pnl_by_day.get(d, 0.0)
        rets.append(p / eq if eq else 0.0)
        eq += p
    if len(rets) >= 5:
        m = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - m) ** 2 for r in rets) / (len(rets) - 1))
        dn = [min(0.0, r) for r in rets]
        dsd = math.sqrt(sum(r * r for r in dn) / len(dn))
        out["sharpe"] = round(m / sd * math.sqrt(252), 2) if sd > 0 else None
        out["sortino"] = round(m / dsd * math.sqrt(252), 2) if dsd > 0 else None
    eq, curve = capital, [[S.t[start], round(capital, 2)]]
    for t in trades:
        eq += t["pnl"]
        curve.append([t["t_out"], round(eq, 2)])
    step = max(1, len(curve) // 150)
    out["equity"] = curve[::step] + ([curve[-1]] if (len(curve) - 1) % step else [])
    return out


def learned_disabled(bt, min_trades=3):
    """Triggers that lost money on this symbol/timeframe's history (enough samples) get switched off."""
    return [k for k, s in (bt.get("per_trigger") or {}).items() if s["trades"] >= min_trades and s["avg_r"] < 0]
