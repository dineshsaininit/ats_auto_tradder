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
}
BREAKOUTS = {"rect_up", "rect_down", "tri_asc", "tri_desc", "tri_sym_up", "tri_sym_down", "donchian_up", "donchian_down",
             "double_bottom", "double_top", "triple_bottom", "triple_top", "cup_handle", "nr4_up", "nr4_down"}

GROUPS = {  # UI toggles -> members
    "chart": ["double_bottom", "double_top", "triple_bottom", "triple_top", "hs_bottom", "hs_top", "rect_up", "rect_down",
              "tri_asc", "tri_desc", "tri_sym_up", "tri_sym_down", "cup_handle", "pipe_bottom"],
    "breakout": ["donchian_up", "donchian_down", "gap_up", "gap_down", "nr4_up", "nr4_down"],
    "candles": ["pin_bull", "pin_bear", "engulf_bull", "engulf_bear", "piercing", "dark_cloud", "harami_bull", "harami_bear",
                "dragonfly", "gravestone"],
    "crosses": ["golden_cross", "death_cross", "ema_cross_up", "ema_cross_down", "macd_cross_up", "macd_cross_down"],
}

DEFAULTS = {
    "groups": ["chart", "breakout", "candles", "crosses"],
    "bias": ["trend", "fib", "adx", "macd", "rsi", "supertrend", "vwap"],
    "min_conf": 55,          # % combined score needed to act
    "min_rr": 1.5,           # reward:risk floor
    "atr_stop": 1.5,         # fallback stop distance in ATRs
    "trail_atr": 2.5,        # chandelier trailing stop
    "allow_short": False,
    "volume_confirm": True,
    "disabled": [],          # triggers switched off (e.g. by "learn from history")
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
    """All patterns that COMPLETE on bar i. Each: dict(id, dir, stop, target, note)."""
    out = []
    if i < 30 or not _ok(S.atr[i]):
        return out
    o, h, l, c, atr = S.o, S.h, S.l, S.c, S.atr[i]
    tol = _tol(S, i)
    PH, PL = _known(S.ph, i, S.k, 80), _known(S.pl, i, S.k, 80)

    def add(tid, d, stop, target, note):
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
    return out


# ------------------------------------------------------------------ bias votes at bar i
def bias(S, i, enabled):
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
    if S.intraday and _ok(S.vwap[i]):
        vote("vwap", 1 if c > S.vwap[i] else -1, 0.6, f"price {'above' if c > S.vwap[i] else 'below'} VWAP {S.vwap[i]:.2f}")
    tw = sum(v["w"] for v in votes)
    score = sum(v["vote"] * v["w"] for v in votes) / tw if tw else 0.0
    return score, votes


# ------------------------------------------------------------------ the decision
def evaluate(S, i, params=None):
    P = dict(DEFAULTS, **(params or {}))
    enabled_trig = {t for g in P["groups"] for t in GROUPS.get(g, [])} - set(P.get("disabled") or [])
    b_score, votes = bias(S, i, set(P["bias"]))
    trig = [t for t in triggers(S, i) if t["id"] in enabled_trig]
    c, atr = S.c[i], S.atr[i] if _ok(S.atr[i]) else None
    adx = S.adx[i] if _ok(S.adx[i]) else None
    vol_ok = _ok(S.vol20[i]) and S.vol20[i] > 0 and S.v[i] >= 1.5 * S.vol20[i]
    long_trend = votes and next((v["vote"] for v in votes if v["id"] == "trend"), 0)

    scored = []
    for t in trig:
        w = TRIGGER_W.get(t["id"], 0.5)
        notes = []
        if t["id"] in BREAKOUTS and adx is not None and adx < 18 and t["id"] not in ("rect_up", "rect_down", "nr4_up", "nr4_down"):
            w *= 0.6
            notes.append("ADX low: weak breakout")
        if t["id"] in ("donchian_up", "donchian_down") and long_trend and (long_trend > 0) != (t["dir"] > 0):
            w *= 0.3
            notes.append("against the trend (CFI: trade breakouts only with the trend)")
        if t["id"] in ("pin_bull", "engulf_bull", "piercing", "hs_bottom", "double_bottom", "dragonfly") and long_trend > 0:
            w *= 1.15
            notes.append("reversal up inside a larger uptrend")
        if t["id"] in ("pin_bear", "engulf_bear", "dark_cloud", "hs_top", "double_top", "gravestone") and long_trend < 0:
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

    out = {"signal": "WAIT", "dir": 0, "score": 0.0, "bias": round(b_score, 3), "votes": votes, "triggers": scored,
           "price": c, "atr": atr, "adx": adx, "time": S.t[i], "entry": None, "stop": None, "target": None, "rr": None,
           "reasons": []}
    for d in (1, -1):
        mine = [t for t in scored if t["dir"] == d]
        if not mine:
            continue
        best = max(mine, key=lambda t: t["w"])
        strength = min(1.0, best["w"] + 0.15 * (len(mine) - 1))
        aligned = b_score * d
        combined = 0.55 * max(aligned, -1) + 0.45 * strength
        if combined * 100 > abs(out["score"]) * 100 or out["dir"] == 0:
            stop = best["stop"]
            if stop is None or (d > 0 and stop >= c) or (d < 0 and stop <= c):
                stop = c - d * P["atr_stop"] * (atr or c * 0.01)
            risk = abs(c - stop)
            if atr and risk < 0.5 * atr:          # stops tighter than half an ATR get hit by noise
                stop, risk = c - d * 0.5 * atr, 0.5 * atr
            target = best["target"]
            if target is None or (target - c) * d < P["min_rr"] * risk:
                target = c + d * max(2.0, P["min_rr"]) * risk
            rr = abs(target - c) / risk if risk else 0
            sig = {"dir": d, "score": round(combined * d, 3), "entry": c, "stop": round(stop, 4), "target": round(target, 4),
                   "rr": round(rr, 2), "primary": best["id"]}
            reasons, ok = [], True
            if combined * 100 < P["min_conf"]:
                ok = False
                reasons.append(f"confidence {combined * 100:.0f}% < {P['min_conf']}%")
            if aligned < 0.05:
                ok = False
                reasons.append("trend/momentum bias does not agree")
            if rr < P["min_rr"]:
                ok = False
                reasons.append(f"reward:risk {rr:.1f} < {P['min_rr']}")
            if d < 0 and not P["allow_short"]:
                ok = False
                reasons.append("short selling disabled")
            if ok or out["dir"] == 0 or combined > abs(out["score"]):
                out.update(sig, signal=("BUY" if d > 0 else "SELL") if ok else "WAIT", reasons=reasons, conf=round(combined * 100))
    if out["dir"] == 0:
        out["reasons"] = ["no pattern completed on the last closed bar — waiting for a breakout / reversal"]
        out["conf"] = round(abs(b_score) * 55)
    return out


def exit_check(S, i, side, params=None):
    """Signal-based exit for an open position (stops/targets are handled on ticks)."""
    P = dict(DEFAULTS, **(params or {}))
    enabled_trig = {t for g in P["groups"] for t in GROUPS.get(g, [])} - set(P.get("disabled") or [])
    b_score, _ = bias(S, i, set(P["bias"]))
    against = [t for t in triggers(S, i) if t["id"] in enabled_trig and t["dir"] == -side and TRIGGER_W.get(t["id"], 0) >= 0.5]
    if against and b_score * side <= 0.1:
        return f"opposite pattern: {CATALOGUE[against[0]['id']][0]}"
    if b_score * side <= -0.45:
        return f"trend & momentum flipped (bias {b_score:+.2f})"
    return None


# ------------------------------------------------------------------ costs (approximate, Indian markets)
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
        brok = 0.0
        stt = 0.001 * turnover
        txn = 0.0000297 * turnover
        stamp = 0.00015 * turnover if side == "BUY" else 0
    else:
        brok = min(20.0, 0.0003 * turnover)
        stt = 0.00025 * turnover if side == "SELL" else 0
        txn = 0.0000297 * turnover
        stamp = 0.00003 * turnover if side == "BUY" else 0
    sebi = turnover * 1e-6
    gst = 0.18 * (brok + txn + sebi)
    return round(brok + stt + txn + stamp + sebi + gst, 2)


# ------------------------------------------------------------------ backtest
def backtest(bars, params=None, capital=100000.0, risk_pct=1.0, segment="EQ", product="INTRADAY", lot=1, intraday=True):
    """Walk forward bar by bar with the exact live rules: signal on a closed bar, fill at the next
    open, stops/targets checked inside each bar (stop assumed first if both are touched), ATR
    trailing stop, signal exits, charges on both legs."""
    P = dict(DEFAULTS, **(params or {}))
    S = Series(bars, intraday)
    eq, peak, mdd = capital, capital, 0.0
    trades, pos = [], None
    start = min(60, max(30, S.n // 4))
    for i in range(start, S.n - 1):
        if pos:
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
            if _ok(S.atr[i]):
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
            entry = S.o[i + 1]
            risk = abs(entry - sig["stop"])
            if risk <= 0 or (entry - sig["stop"]) * side <= 0:
                continue
            tgt = sig["target"] + (entry - sig["entry"])
            if (tgt - entry) * side / risk < max(1.0, P["min_rr"] * 0.8):
                continue  # gapped away from the setup - live trading skips these too
            qty = int((eq * risk_pct / 100) / risk)
            qty = min(qty, int(eq / entry))
            qty = (qty // lot) * lot
            if qty <= 0:
                continue
            pos = {"side": side, "entry": entry, "stop": sig["stop"], "target": tgt, "qty": qty, "risk": risk,
                   "best": entry, "trig": sig.get("primary"), "t": S.t[i + 1],
                   "ch": charges(segment, product, "BUY" if side > 0 else "SELL", qty, entry)}
    wins = [t for t in trades if t["pnl"] > 0]
    gp, gl = sum(t["pnl"] for t in wins), -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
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
        "max_dd_pct": round(100 * mdd, 2), "per_trigger": stats, "last": trades[-12:],
    }


def learned_disabled(bt, min_trades=3):
    """Triggers that lost money on this symbol/timeframe's history (enough samples) get switched off."""
    return [k for k, s in (bt.get("per_trigger") or {}).items() if s["trades"] >= min_trades and s["avg_r"] < 0]
