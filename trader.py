"""
Auto trader: one BUY_SELL click = one complete trade cycle.

  armed     -> waits until a pattern completes AND trend/momentum agree AND reward:risk is
               good enough (enters at once if that is already true when you click)
  open      -> manages the position on every tick: stop loss, target, ATR trailing stop,
               breakeven after 1R, opposite-pattern exit, intraday square-off
  done      -> trade written to the database; the BUY_SELL button comes back

DEMO mode uses a virtual wallet but real live prices: buys fill at the live best ask, sells at
the live best bid, with brokerage + statutory charges deducted, exactly as a real order would.
REAL mode sends market orders to Angel One plus a broker-side stop-loss order as a safety net.
It stays locked unless ALLOW_REAL_TRADING=true in .env and you confirm in the app.
"""
import math
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone

import strategies as stg

IST = timezone(timedelta(hours=5, minutes=30))
TF_SECS = {"1m": 60, "3m": 180, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "1D": 86400}
# exchange type -> (open, close, intraday square-off) in IST
HOURS = {1: ("09:15", "15:30", "15:15"), 2: ("09:15", "15:30", "15:15"), 3: ("09:15", "15:30", "15:15"),
         4: ("09:15", "15:30", "15:15"), 5: ("09:00", "23:30", "23:15"), 7: ("10:00", "17:00", "16:45"),
         13: ("09:00", "17:00", "16:45")}
EXCH_STR = {1: "NSE", 2: "NFO", 3: "BSE", 4: "BFO", 5: "MCX", 7: "NCDEX", 13: "CDS"}
ACTIVE = ("armed", "entering", "open", "exiting")


def _hm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def now_ist():
    return datetime.now(IST)


def market_open(exch, at=None):
    t = at or now_ist()
    if t.weekday() >= 5:
        return False
    o, c, _ = HOURS.get(exch, HOURS[1])
    m = t.hour * 60 + t.minute
    return _hm(o) <= m < _hm(c)


def past_squareoff(exch, at=None):
    t = at or now_ist()
    return t.hour * 60 + t.minute >= _hm(HOURS.get(exch, HOURS[1])[2])


def tick_round(x, tick=0.05):
    return round(round(x / tick) * tick, 2)


def env_bool(name):
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


class Trader:
    def __init__(self, db, ctx):
        """ctx: get_tick(k), get_bars(k, tf, fresh) -> closed bars, meta(k) -> dict,
        api() -> SmartConnect|None, broadcast(obj), feed_live() -> bool"""
        self.db, self.ctx = db, ctx
        self.lock = threading.RLock()
        self.bots = {}
        self.mode = "demo"
        self.wallet = {"mode": "demo", "cash": 100000.0, "start_cash": 100000.0, "realized": 0.0, "charges": 0.0}
        self.real_funds = None
        self.bar_cache = {}   # (k, tf) -> (fetched_at, bars)
        self.last_push = 0

    # ------------------------------------------------------------------ setup
    def load(self):
        self.mode = self.db.get_setting("mode", "demo")
        if self.mode == "real" and not env_bool("ALLOW_REAL_TRADING"):
            self.mode = "demo"
        try:
            r = self.db.query("SELECT * FROM wallets WHERE mode=%s", ("demo",))
            if r:
                self.wallet.update({k: float(r[0][k]) for k in ("cash", "start_cash", "realized", "charges")})
            else:
                self.db.save_wallet(self.wallet)
            import json
            for row in self.db.query("SELECT data FROM bots WHERE state IN ('armed','entering','open','exiting')"):
                b = json.loads(row["data"])
                if b["state"] == "entering":
                    b["state"] = "error" if b["mode"] == "real" else "armed"
                    if b["mode"] == "real":
                        b["msg"] = "Server restarted while an entry order was in flight - check the Angel One order book."
                elif b["state"] == "exiting":
                    b["state"] = "open"
                b["busy"] = False
                self.bots[b["id"]] = b
                self.db.save_bot(b)
        except Exception as e:
            print("[trader] load failed:", e, flush=True)
        threading.Thread(target=self._loop, daemon=True, name="trader").start()
        print(f"[trader] mode={self.mode}, demo cash={self.wallet['cash']:.0f}, {len(self.bots)} active bots restored", flush=True)
        return self

    def keys(self):
        with self.lock:
            return {b["k"] for b in self.bots.values() if b["state"] in ACTIVE}

    def real_allowed(self):
        return env_bool("ALLOW_REAL_TRADING")

    # ------------------------------------------------------------------ public API
    def state(self):
        with self.lock:
            bots = sorted(self.bots.values(), key=lambda b: -b["created"])[:40]
            return {"mode": self.mode, "wallet": dict(self.wallet), "real_allowed": self.real_allowed(),
                    "real_funds": self.real_funds, "bots": [self._pub(b) for b in bots], "db": self.db.kind,
                    "db_error": self.db.error, "limits": {"max_order": float(os.getenv("REAL_MAX_ORDER_VALUE", "25000") or 25000),
                                                           "max_daily_loss": float(os.getenv("REAL_MAX_DAILY_LOSS", "2000") or 2000)},
                    "today": self.today_pnl(self.mode), "catalogue": stg.CATALOGUE, "groups": stg.GROUPS, "defaults": stg.DEFAULTS}

    def set_mode(self, mode, confirm=""):
        if mode not in ("demo", "real"):
            raise ValueError("mode must be demo or real")
        if mode == "real":
            if not self.real_allowed():
                raise ValueError("Real trading is locked. Set ALLOW_REAL_TRADING=true in .env and restart to unlock it.")
            if confirm != "REAL":
                raise ValueError("Type REAL to confirm switching to real money.")
            if self.ctx.api() is None:
                raise ValueError("Not logged in to Angel One yet.")
        self.mode = mode
        self.db.set_setting("mode", mode)
        if mode == "real":
            threading.Thread(target=self.refresh_funds, daemon=True).start()
        self.push()
        return self.state()

    def reset_wallet(self, capital):
        capital = float(capital)
        if not 1000 <= capital <= 1e9:
            raise ValueError("Capital must be between ₹1,000 and ₹100 crore")
        with self.lock:
            if any(b["mode"] == "demo" and b["state"] in ("open", "entering", "exiting") for b in self.bots.values()):
                raise ValueError("Close open demo positions first")
            self.wallet.update(cash=capital, start_cash=capital, realized=0.0, charges=0.0)
            self.db.save_wallet(self.wallet)
        self.push()
        return self.state()

    def refresh_funds(self):
        api = self.ctx.api()
        if not api:
            return None
        try:
            r = api.rmsLimit()
            d = (r or {}).get("data") or {}
            self.real_funds = {"available": float(d.get("availablecash") or d.get("net") or 0), "net": float(d.get("net") or 0),
                               "utilised": float(d.get("utiliseddebits") or 0), "ts": time.time()}
        except Exception as e:
            self.real_funds = {"error": str(e)[:200], "ts": time.time()}
        return self.real_funds

    def today_pnl(self, mode):
        start = now_ist().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        try:
            r = self.db.query("SELECT COALESCE(SUM(pnl),0) AS p, COUNT(*) AS n FROM trades WHERE mode=%s AND exit_ts>=%s", (mode, start))
            return {"pnl": float(r[0]["p"] or 0), "trades": int(r[0]["n"] or 0)}
        except Exception:
            return {"pnl": 0.0, "trades": 0}

    def history(self, mode, limit=100):
        import json
        rows = self.db.query("SELECT data FROM trades WHERE mode=%s ORDER BY exit_ts DESC LIMIT %s", (mode, int(limit)))
        return [json.loads(r["data"]) for r in rows]

    def analyze(self, k, tf, params=None):
        bars = self.bars(k, tf, fresh=False)
        if len(bars) < 40:
            raise ValueError(f"Only {len(bars)} closed {tf} bars available - need at least 40")
        S = stg.Series(bars, intraday=tf != "1D")
        sig = stg.evaluate(S, S.n - 1, params)
        sig["bars"] = S.n
        sig["indicators"] = {n: (getattr(S, a)[-1] if not math.isnan(getattr(S, a)[-1]) else None) for n, a in
                             (("EMA 21", "ema21"), ("SMA 50", "sma50"), ("SMA 200", "sma200"), ("RSI 14", "rsi"),
                              ("ADX 14", "adx"), ("+DI", "pdi"), ("-DI", "mdi"), ("MACD", "macd"), ("ATR 14", "atr"))}
        # recent pattern markers for the chart (last 150 bars)
        marks = []
        for i in range(max(40, S.n - 150), S.n):
            for t in stg.triggers(S, i):
                marks.append({"time": S.t[i], "id": t["id"], "dir": t["dir"]})
        sig["marks"] = marks[-60:]
        return sig

    def backtest(self, k, tf, params=None, risk_pct=1.0, product="INTRADAY"):
        bars = self.bars(k, tf, fresh=False)
        if len(bars) < 120:
            raise ValueError(f"Only {len(bars)} bars - need at least 120 for a backtest")
        m = self.ctx.meta(k)
        seg = self._segment(m)
        res = stg.backtest(bars, params, capital=self.wallet["start_cash"] or 100000, risk_pct=risk_pct, segment=seg,
                           product=product, lot=max(1, m.get("lot") or 1), intraday=tf != "1D" and product == "INTRADAY")
        self.db.save_pattern_stats(k, tf, res["per_trigger"])
        return res

    def start(self, cfg):
        k = str(cfg.get("k", ""))
        tf = cfg.get("tf", "5m")
        if ":" not in k or tf not in TF_SECS:
            raise ValueError("Pick a symbol and timeframe")
        m = self.ctx.meta(k)
        with self.lock:
            if any(b["k"] == k and b["state"] in ACTIVE for b in self.bots.values()):
                raise ValueError(f"{m.get('symbol', k)} already has an active bot")
        mode = self.mode
        if mode == "real" and not self.real_allowed():
            raise ValueError("Real trading is locked")
        seg = self._segment(m)
        product = "DELIVERY" if cfg.get("product") == "DELIVERY" else "INTRADAY"
        params = {kk: cfg[kk] for kk in ("groups", "bias", "min_conf", "min_rr", "allow_short", "volume_confirm") if kk in cfg}
        params["min_conf"] = float(params.get("min_conf", stg.DEFAULTS["min_conf"]))
        params["min_rr"] = float(params.get("min_rr", stg.DEFAULTS["min_rr"]))
        if product == "DELIVERY" and seg == "EQ":
            params["allow_short"] = False      # can't hold an equity short overnight
        b = {"id": uuid.uuid4().hex[:10], "mode": mode, "k": k, "symbol": m.get("symbol") or k, "exch": m.get("exch", 1),
             "segment": seg, "lot": max(1, int(m.get("lot") or 1)), "tf": tf, "product": product,
             "risk_pct": max(0.1, min(float(cfg.get("risk_pct") or 1), 10)),
             "max_capital": float(cfg.get("max_capital") or 0) or None, "qty_fixed": int(cfg.get("qty") or 0) or None,
             "trail": bool(cfg.get("trail", True)), "offhours": bool(cfg.get("offhours")) and mode == "demo",
             "params": params, "state": "armed", "side": 0, "qty": 0, "entry_px": None, "stop": None, "target": None,
             "risk": None, "best": None, "exit_px": None, "pnl": None, "charges": 0.0, "msg": "Armed - waiting for the right setup",
             "created": time.time(), "entry_ts": None, "exit_ts": None, "events": [], "last_bar": 0, "next_eval": 0,
             "busy": False, "sl_order": None, "learned": None, "signal": None}
        if cfg.get("learn"):
            try:
                for attempt in range(3):          # Angel's candle API rate-limits bursts: retry before giving up
                    try:
                        bt = self.backtest(k, tf, params, b["risk_pct"], product)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 + 2 * attempt)
                dis = stg.learned_disabled(bt)
                params["disabled"] = dis
                b["learned"] = {"trades": bt["trades"], "win_rate": bt["win_rate"], "pf": bt["profit_factor"], "disabled": dis}
                self._ev(b, f"Learned from {bt['bars']} bars: {bt['trades']} trades, {bt['win_rate']}% wins"
                            + (f"; switched off {', '.join(stg.CATALOGUE[d][0] for d in dis)}" if dis else ""))
            except Exception as e:
                self._ev(b, f"Learn-from-history skipped: {e}")
        self._ev(b, f"Armed on {b['symbol']} {tf} ({mode.upper()}), risk {b['risk_pct']}% per trade")
        with self.lock:
            self.bots[b["id"]] = b
        self.db.save_bot(b)
        self.ctx.on_keys_changed()
        self.push()
        return self._pub(b)

    def cancel(self, bid):
        with self.lock:
            b = self.bots.get(bid)
            if not b:
                raise ValueError("unknown bot")
            if b["state"] == "armed":
                b["state"], b["msg"] = "cancelled", "Cancelled before entry"
                self._ev(b, "Cancelled by you")
                self.db.save_bot(b)
            elif b["state"] == "open":
                self._exit_async(b, "manual exit")
            else:
                raise ValueError(f"cannot cancel while {b['state']}")
        self.push()
        return self._pub(b)

    def dismiss(self, bid):
        with self.lock:
            b = self.bots.get(bid)
            if b and b["state"] not in ACTIVE:
                self.bots.pop(bid, None)
        self.push()

    # ------------------------------------------------------------------ data
    def bars(self, k, tf, fresh=False):
        """Closed bars only (the forming bar is dropped), merged with older bars stored in the DB."""
        hit = self.bar_cache.get((k, tf))
        if hit and not fresh and time.time() - hit[0] < 15:
            return hit[1]
        raw = self.ctx.get_bars(k, tf, fresh)
        secs = TF_SECS[tf]
        now = time.time()
        exch = int(k.split(":")[0])
        closed = []
        for b in raw:
            end = b[0] + secs
            if tf == "1D":
                d = datetime.fromtimestamp(b[0], IST)
                close_h, close_m = map(int, HOURS.get(exch, HOURS[1])[1].split(":"))
                end = d.replace(hour=close_h, minute=close_m).timestamp() + 60
            if end <= now:
                closed.append(b)
        if closed:
            self.db.save_candles(k, tf, closed)
            older = [b for b in self.db.load_candles(k, tf, 4000) if b[0] < closed[0][0]] if len(closed) < 600 else []
            closed = older + closed
        self.bar_cache[(k, tf)] = (time.time(), closed)
        return closed

    @staticmethod
    def _segment(m):
        it = (m.get("itype") or "").upper()
        return "OPT" if it.startswith("OPT") else "FUT" if it.startswith("FUT") else "EQ"

    # ------------------------------------------------------------------ main loop
    def _loop(self):
        while True:
            try:
                for b in list(self.bots.values()):
                    if b["state"] in ACTIVE and not b["busy"]:
                        self._step(b)
                if time.time() - self.last_push > 3:
                    self.push()
                if self.mode == "real" and (not self.real_funds or time.time() - self.real_funds.get("ts", 0) > 60):
                    self.refresh_funds()
            except Exception:
                traceback.print_exc()
            time.sleep(0.5)

    def _step(self, b):
        exch, now = b["exch"], time.time()
        live = market_open(exch)
        t = self.ctx.get_tick(b["k"])
        ltp = t.get("ltp") if t else None

        if b["state"] == "armed":
            if not live and not b["offhours"]:
                b["msg"] = "Market closed - will start watching at the next session"
                return
            if b["product"] == "INTRADAY" and past_squareoff(exch) and not b["offhours"]:
                b["msg"] = "Past intraday square-off time - no new entries today"
                return
            if now < b["next_eval"]:
                return
            self._evaluate_entry(b)
            return

        if b["state"] == "open":
            # 1) protective exits on every tick
            if ltp:
                bid = (t.get("bids") or [[None]])[0][0] or ltp
                ask = (t.get("asks") or [[None]])[0][0] or ltp
                px = bid if b["side"] > 0 else ask
                b["ltp"] = ltp
                if (b["side"] > 0 and ltp <= b["stop"]) or (b["side"] < 0 and ltp >= b["stop"]):
                    return self._exit_async(b, "trailing stop" if b.get("trailed") else "stop loss")
                if (b["side"] > 0 and ltp >= b["target"]) or (b["side"] < 0 and ltp <= b["target"]):
                    return self._exit_async(b, "target reached")
                b["upnl"] = round((px - b["entry_px"]) * b["side"] * b["qty"] - b["charges"], 2)
            if b["product"] == "INTRADAY" and live and past_squareoff(exch):
                return self._exit_async(b, "intraday square-off")
            # 2) on each new closed bar: trail the stop, check pattern-based exits
            if now >= b["next_eval"]:
                self._manage_on_bar(b)
            # 3) real mode: did the broker-side stop already fire?
            if b["mode"] == "real" and b.get("sl_order") and now - b.get("sl_checked", 0) > 5:
                b["sl_checked"] = now
                self._check_broker_sl(b)

    def _due(self, b, bars):
        """Schedule the next evaluation just after the next bar should have closed."""
        secs = TF_SECS[b["tf"]]
        last = bars[-1][0] if bars else 0
        nxt = last + 2 * secs + 3 if bars else time.time() + 30
        b["next_eval"] = max(time.time() + 5, min(nxt, time.time() + (300 if b["tf"] == "1D" else max(secs, 30))))

    def _evaluate_entry(self, b):
        try:
            bars = self.bars(b["k"], b["tf"], fresh=True)
        except Exception as e:
            b["msg"] = f"Waiting for data: {e}"
            b["next_eval"] = time.time() + 20
            return
        self._due(b, bars)
        if len(bars) < 40:
            b["msg"] = f"Collecting history ({len(bars)} bars)"
            return
        if bars[-1][0] == b["last_bar"]:
            return
        b["last_bar"] = bars[-1][0]
        S = stg.Series(bars, intraday=b["tf"] != "1D")
        sig = stg.evaluate(S, S.n - 1, b["params"])
        b["signal"] = {kk: sig.get(kk) for kk in ("signal", "conf", "score", "bias", "primary", "stop", "target", "rr", "reasons", "price")}
        b["signal"]["triggers"] = [{"id": x["id"], "dir": x["dir"], "note": x["note"]} for x in sig["triggers"]]
        if sig["signal"] in ("BUY", "SELL"):
            self.db.save_signal(uuid.uuid4().hex[:12], b["k"], b["tf"], sig)
            self._enter_async(b, sig)
        else:
            why = "; ".join(sig.get("reasons") or [])[:160]
            b["msg"] = f"Watching - {why}" if why else "Watching for a setup"
        self.db.save_bot(b)

    def _manage_on_bar(self, b):
        try:
            bars = self.bars(b["k"], b["tf"], fresh=True)
        except Exception:
            b["next_eval"] = time.time() + 20
            return
        self._due(b, bars)
        if not bars or bars[-1][0] == b["last_bar"] or len(bars) < 40:
            return
        b["last_bar"] = bars[-1][0]
        S = stg.Series(bars, intraday=b["tf"] != "1D")
        i = S.n - 1
        if b["trail"] and not math.isnan(S.atr[i]):
            side, c = b["side"], S.c[i]
            b["best"] = max(b["best"], c) if side > 0 else min(b["best"], c)
            ns = b["best"] - side * stg.DEFAULTS["trail_atr"] * S.atr[i]
            if (b["best"] - b["entry_px"]) * side >= b["risk"]:
                ns = max(ns, b["entry_px"]) if side > 0 else min(ns, b["entry_px"])
            ns = tick_round(ns)
            if (ns - b["stop"]) * side > 0:
                b["trailed"] = True
                self._ev(b, f"Stop moved {b['stop']:.2f} → {ns:.2f}" + (" (breakeven+)" if (ns - b["entry_px"]) * side >= 0 else ""))
                b["stop"] = ns
                if b["mode"] == "real":
                    self._modify_broker_sl(b)
        why = stg.exit_check(S, i, b["side"], b["params"])
        if why:
            self._exit_async(b, why)
        self.db.save_bot(b)

    # ------------------------------------------------------------------ execution
    def _enter_async(self, b, sig):
        b["busy"] = True
        b["state"] = "entering"
        threading.Thread(target=self._enter, args=(b, sig), daemon=True).start()

    def _exit_async(self, b, reason):
        if b["busy"] or b["state"] != "open" or time.time() < b.get("retry_at", 0):
            return
        b["busy"] = True
        b["state"] = "exiting"
        threading.Thread(target=self._exit, args=(b, reason), daemon=True).start()

    def _size(self, b, price, stop):
        risk_ps = abs(price - stop)
        if b["mode"] == "demo":
            cash = self.wallet["cash"]
        else:
            f = self.refresh_funds() or {}
            cash = min(f.get("available") or 0, float(os.getenv("REAL_MAX_ORDER_VALUE", "25000") or 25000))
        if b["qty_fixed"]:
            qty = b["qty_fixed"]
        else:
            equity = self.wallet["cash"] if b["mode"] == "demo" else cash
            qty = int((equity * b["risk_pct"] / 100) / risk_ps) if risk_ps > 0 else 0
        cap = cash
        if b["max_capital"]:
            cap = min(cap, b["max_capital"])
        qty = min(qty, int(cap / price)) if price > 0 else 0
        lot = b["lot"]
        qty = (qty // lot) * lot
        return qty, cash

    def _enter(self, b, sig):
        try:
            side = sig["dir"]
            t = self.ctx.get_tick(b["k"]) or {}
            ltp = t.get("ltp") or sig["price"]
            ask = ((t.get("asks") or [[None]])[0][0]) or ltp
            bid = ((t.get("bids") or [[None]])[0][0]) or ltp
            ref = ask if side > 0 else bid
            stop = tick_round(sig["stop"])
            # same rule as the backtest: keep the pattern's stop, keep the reward distance from the actual price
            target = tick_round(sig["target"] + (ref - sig["price"]))
            min_rr = max(1.0, float(b["params"].get("min_rr", stg.DEFAULTS["min_rr"])) * 0.8)
            live_rr = (target - ref) * side / ((ref - stop) * side) if (ref - stop) * side > 0 else 0
            if (ref - stop) * side <= 0 or live_rr < min_rr:
                b["state"] = "armed"
                b["msg"] = (f"Price moved to {ref:.2f} before entry (R:R now {live_rr:.1f} < {min_rr:.1f}) - skipped, waiting for the next setup")
                self._ev(b, b["msg"])
                return
            if b["mode"] == "real":
                lim = self.today_pnl("real")["pnl"]
                if lim <= -float(os.getenv("REAL_MAX_DAILY_LOSS", "2000") or 2000):
                    b["state"], b["msg"] = "cancelled", f"Daily real-money loss limit hit (₹{lim:.0f}) - no new trades today"
                    self._ev(b, b["msg"])
                    return
            qty, cash = self._size(b, ref, stop)
            if qty <= 0:
                b["state"], b["msg"] = "cancelled", f"Not enough capital for even 1 {'lot' if b['lot'] > 1 else 'share'} at ₹{ref:.2f} (cash ₹{cash:,.0f})"
                self._ev(b, b["msg"])
                return
            if b["mode"] == "demo":
                fill = ref
            else:
                fill = self._real_market(b, "BUY" if side > 0 else "SELL", qty)
                if fill is None:
                    return
            ch = stg.charges(b["segment"], b["product"], "BUY" if side > 0 else "SELL", qty, fill)
            # keep the pattern's structure: same stop/target levels, re-checked against the actual fill
            if (fill - stop) * side <= 0:
                stop = tick_round(fill - side * max(abs(sig["price"] - sig["stop"]), 0.01))
            with self.lock:
                if b["mode"] == "demo":
                    self.wallet["cash"] -= qty * fill + ch
                    self.wallet["charges"] += ch
                    self.db.save_wallet(self.wallet)
                b.update(state="open", side=side, qty=qty, entry_px=fill, stop=stop, target=target, risk=abs(fill - stop),
                         best=fill, charges=ch, entry_ts=time.time(), trig=sig.get("primary"),
                         msg=f"{'LONG' if side > 0 else 'SHORT'} {qty} @ {fill:.2f} · SL {stop:.2f} · target {target:.2f}")
            self._ev(b, f"ENTRY {'BUY' if side > 0 else 'SELL SHORT'} {qty} @ {fill:.2f} on {stg.CATALOGUE.get(sig.get('primary'), ('pattern',))[0]}"
                        f" (confidence {sig.get('conf')}%, R:R {sig.get('rr')})")
            if b["mode"] == "real":
                self._place_broker_sl(b)
        except Exception as e:
            traceback.print_exc()
            b["state"], b["msg"] = ("error" if b["mode"] == "real" else "armed"), f"Entry failed: {e}"
            self._ev(b, b["msg"])
        finally:
            b["busy"] = False
            self.db.save_bot(b)
            self.push()

    def _exit(self, b, reason, broker_fill=None):
        try:
            side, qty = b["side"], b["qty"]
            if broker_fill is not None:
                fill = broker_fill
            elif b["mode"] == "demo":
                t = self.ctx.get_tick(b["k"]) or {}
                ltp = t.get("ltp") or b.get("ltp") or b["entry_px"]
                fill = (((t.get("bids") if side > 0 else t.get("asks")) or [[None]])[0][0]) or ltp
            else:
                self._cancel_broker_sl(b)
                fill = self._real_market(b, "SELL" if side > 0 else "BUY", qty)
                if fill is None:
                    b["state"], b["retry_at"] = "open", time.time() + 30
                    self._ev(b, "Exit order failed - position still open, retrying in 30 s")
                    return
            ch_out = stg.charges(b["segment"], b["product"], "SELL" if side > 0 else "BUY", qty, fill)
            gross = (fill - b["entry_px"]) * side * qty
            pnl = round(gross - b["charges"] - ch_out, 2)
            with self.lock:
                if b["mode"] == "demo":
                    self.wallet["cash"] += qty * b["entry_px"] + gross - ch_out
                    self.wallet["realized"] += pnl
                    self.wallet["charges"] += ch_out
                    self.db.save_wallet(self.wallet)
                b.update(state="done", exit_px=fill, exit_ts=time.time(), pnl=pnl, charges=round(b["charges"] + ch_out, 2),
                         exit_reason=reason, msg=f"Closed {'+' if pnl >= 0 else ''}₹{pnl:,.2f} ({reason})")
            self._ev(b, f"EXIT {qty} @ {fill:.2f} - {reason}. Net P&L ₹{pnl:,.2f} after ₹{b['charges']:.2f} charges")
            self.db.save_trade({"id": b["id"], "bot_id": b["id"], "mode": b["mode"], "k": b["k"], "symbol": b["symbol"],
                                "side": "LONG" if side > 0 else "SHORT", "qty": qty, "entry_px": b["entry_px"], "exit_px": fill,
                                "entry_ts": b["entry_ts"], "exit_ts": b["exit_ts"], "pnl": pnl, "charges": b["charges"],
                                "reason": reason, "trig": b.get("trig") or "", "tf": b["tf"],
                                "r": round((fill - b["entry_px"]) * side / b["risk"], 2) if b.get("risk") else None})
        except Exception as e:
            traceback.print_exc()
            b["state"], b["retry_at"] = "open", time.time() + 30
            self._ev(b, f"Exit failed: {e} - still managing the position")
        finally:
            b["busy"] = False
            self.db.save_bot(b)
            self.ctx.on_keys_changed()
            self.push()

    # ------------------------------------------------------------------ Angel One (real mode)
    def _order_params(self, b, side, qty, ordertype="MARKET", trigger=None, variety="NORMAL"):
        exch = EXCH_STR.get(b["exch"], "NSE")
        if b["segment"] == "EQ":
            product = "DELIVERY" if b["product"] == "DELIVERY" else "INTRADAY"
        else:
            product = "CARRYFORWARD" if b["product"] == "DELIVERY" else "INTRADAY"
        p = {"variety": variety, "tradingsymbol": b["symbol"], "symboltoken": b["k"].split(":")[1], "transactiontype": side,
             "exchange": exch, "ordertype": ordertype, "producttype": product, "duration": "DAY", "quantity": str(int(qty)),
             "price": "0", "squareoff": "0", "stoploss": "0"}
        if trigger is not None:
            p["triggerprice"] = str(tick_round(trigger))
        return p

    def _order_status(self, oid):
        api = self.ctx.api()
        ob = (api.orderBook() or {}).get("data") or []
        return next((o for o in ob if str(o.get("orderid")) == str(oid)), None)

    def _real_market(self, b, side, qty):
        api = self.ctx.api()
        if api is None or not self.real_allowed():
            b["state"], b["msg"] = "error", "Real trading unavailable (locked or not logged in)"
            self._ev(b, b["msg"])
            return None
        res = api.placeOrderFullResponse(self._order_params(b, side, qty))
        oid = ((res or {}).get("data") or {}).get("orderid")
        if not oid:
            b["state"], b["msg"] = "error", f"Order rejected: {(res or {}).get('message') or res}"
            self._ev(b, b["msg"])
            return None
        self._ev(b, f"Sent {side} {qty} MARKET order #{oid}")
        for _ in range(40):
            time.sleep(0.5)
            o = self._order_status(oid)
            st = (o or {}).get("status", "").lower()
            if st == "complete":
                return float(o.get("averageprice") or 0) or None
            if st in ("rejected", "cancelled"):
                b["state"], b["msg"] = "error", f"Order {st}: {o.get('text') or ''}"
                self._ev(b, b["msg"])
                return None
        b["state"], b["msg"] = "error", f"Order #{oid} not filled in 20 s - check the Angel One order book"
        self._ev(b, b["msg"])
        return None

    def _place_broker_sl(self, b):
        try:
            api = self.ctx.api()
            side = "SELL" if b["side"] > 0 else "BUY"
            res = api.placeOrderFullResponse(self._order_params(b, side, b["qty"], "STOPLOSS_MARKET", b["stop"], "STOPLOSS"))
            oid = ((res or {}).get("data") or {}).get("orderid")
            b["sl_order"] = oid
            self._ev(b, f"Broker stop-loss order #{oid} at {b['stop']:.2f}" if oid else f"Broker SL not placed: {(res or {}).get('message')}")
        except Exception as e:
            self._ev(b, f"Broker SL not placed: {e} (the system still watches the stop)")

    def _modify_broker_sl(self, b):
        if not b.get("sl_order"):
            return
        try:
            p = self._order_params(b, "SELL" if b["side"] > 0 else "BUY", b["qty"], "STOPLOSS_MARKET", b["stop"], "STOPLOSS")
            p["orderid"] = b["sl_order"]
            self.ctx.api().modifyOrder(p)
        except Exception as e:
            self._ev(b, f"Could not move broker SL: {e}")

    def _cancel_broker_sl(self, b):
        if b.get("sl_order"):
            try:
                self.ctx.api().cancelOrder(b["sl_order"], "STOPLOSS")
            except Exception:
                pass
            b["sl_order"] = None

    def _check_broker_sl(self, b):
        try:
            o = self._order_status(b["sl_order"])
            if o and o.get("status", "").lower() == "complete":
                b["sl_order"] = None
                b["busy"], b["state"] = True, "exiting"
                threading.Thread(target=self._exit, args=(b, "stop loss (broker)", float(o.get("averageprice") or b["stop"])),
                                 daemon=True).start()
        except Exception:
            pass

    # ------------------------------------------------------------------ misc
    def _ev(self, b, text):
        b.setdefault("events", []).append([time.time(), text])
        b["events"] = b["events"][-60:]

    def _pub(self, b):
        return {k: v for k, v in b.items() if k not in ("busy",)}

    def push(self):
        self.last_push = time.time()
        try:
            self.ctx.broadcast({"type": "trader", "mode": self.mode, "wallet": dict(self.wallet), "real_funds": self.real_funds,
                                "bots": [self._pub(b) for b in sorted(self.bots.values(), key=lambda x: -x["created"])[:40]]})
        except Exception:
            pass
