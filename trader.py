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
import json
import math
import os
import queue
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone

import strategies as stg
try:
    from ml import model as ml_model
except Exception:          # lightgbm missing: the rules engine works exactly as before
    ml_model = None

try:
    import claude_ai
except Exception:          # SDK missing: the trader still works, just without Claude reviews
    claude_ai = None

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
        self.work = queue.Queue()     # candle fetches + bar evaluations run here, never in the tick loop
        self.fleets = {}              # multi-stock runs: id -> {name, max_open, status, keys, skipped, created}
        self.cands = {}               # fleet id -> signals waiting to be ranked [{b, sig, er, t}]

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
                b["evaluating"] = False
                b.pop("entering_claim", None)
                self.bots[b["id"]] = b
                self.db.save_bot(b)
            self.fleets = self.db.get_setting("fleets", {}) or {}
        except Exception as e:
            print("[trader] load failed:", e, flush=True)
        threading.Thread(target=self._loop, daemon=True, name="trader").start()
        for n in range(3):            # Angel's candle API is rate-limited globally, so 3 workers are plenty
            threading.Thread(target=self._worker, daemon=True, name=f"trader-bars-{n}").start()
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
            return {"mode": self.mode, "wallet": dict(self.wallet), "real_allowed": self.real_allowed(),
                    "real_funds": self.real_funds, "bots": self._bot_list(), "fleets": self._fleet_list(), "db": self.db.kind,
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
            r = self.db.query("SELECT COALESCE(SUM(pnl),0) AS p, COUNT(*) AS n, "
                              "COALESCE(SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END),0) AS l FROM trades WHERE mode=%s AND exit_ts>=%s",
                              (mode, start))
            return {"pnl": float(r[0]["p"] or 0), "trades": int(r[0]["n"] or 0), "losses": int(r[0]["l"] or 0)}
        except Exception:
            return {"pnl": 0.0, "trades": 0, "losses": 0}

    def history(self, mode, limit=100):
        import json
        rows = self.db.query("SELECT data FROM trades WHERE mode=%s ORDER BY exit_ts DESC LIMIT %s", (mode, int(limit)))
        return [json.loads(r["data"]) for r in rows]

    def _news(self, k, tf):
        """Live news weight for one symbol (None when the server has no news feed, e.g. in tests)."""
        fn = getattr(self.ctx, "news", None)
        if not fn:
            return None
        try:
            return fn(k, tf == "1D")
        except Exception:
            return None

    def _with_news(self, params, k, tf):
        P = dict(params or {})
        P["news"] = self._news(k, tf)
        return P

    def analyze(self, k, tf, params=None):
        bars = self.bars(k, tf, fresh=False)
        if len(bars) < 40:
            raise ValueError(f"Only {len(bars)} closed {tf} bars available - need at least 40")
        S = stg.Series(bars, intraday=tf != "1D")
        sig = stg.evaluate(S, S.n - 1, self._with_news(params, k, tf))
        sig["bars"] = S.n
        sig["indicators"] = {n: (getattr(S, a)[-1] if not math.isnan(getattr(S, a)[-1]) else None) for n, a in
                             (("EMA 21", "ema21"), ("SMA 50", "sma50"), ("SMA 200", "sma200"), ("RSI 14", "rsi"),
                              ("ADX 14", "adx"), ("+DI", "pdi"), ("-DI", "mdi"), ("MACD", "macd"), ("ATR 14", "atr"))}
        # recent pattern markers for the chart (last 150 bars)
        marks = []
        for i in range(max(40, S.n - 300), S.n):
            for t in stg.triggers(S, i):
                w = stg.TRIGGER_W.get(t["id"], 0.5)
                if w >= 0.5:                      # chart markers: skip the weak/noisy ones
                    marks.append({"time": S.t[i], "id": t["id"], "dir": t["dir"], "w": w})
        sig["marks"] = marks[-400:]
        return sig

    def backtest(self, k, tf, params=None, risk_pct=1.0, product="INTRADAY", amount=None, qty=None):
        bars = self.bars(k, tf, fresh=False)
        if len(bars) < 120:
            raise ValueError(f"Only {len(bars)} bars - need at least 120 for a backtest")
        m = self.ctx.meta(k)
        seg = self._segment(m)
        res = stg.backtest(bars, params, capital=self.wallet["start_cash"] or 100000, risk_pct=risk_pct, segment=seg,
                           product=product, lot=max(1, m.get("lot") or 1), intraday=tf != "1D" and product == "INTRADAY",
                           amount=amount, qty_fixed=qty)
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
        params = {kk: cfg[kk] for kk in ("groups", "bias", "min_conf", "min_rr", "allow_short", "volume_confirm", "sl_pct", "tp_pct",
                                         "carry", "require_trend", "min_er", "min_prob", "swing") if kk in cfg}
        user_off = [x for x in (cfg.get("disabled") or []) if x in stg.CATALOGUE]
        params["disabled"] = list(user_off)
        params["min_conf"] = float(params.get("min_conf", stg.DEFAULTS["min_conf"]))
        params["min_rr"] = float(params.get("min_rr", stg.DEFAULTS["min_rr"]))
        if product == "DELIVERY" and seg == "EQ":
            params["allow_short"] = False      # can't hold an equity short overnight
        b = {"id": uuid.uuid4().hex[:10], "mode": mode, "k": k, "symbol": m.get("symbol") or k, "exch": m.get("exch", 1),
             "segment": seg, "lot": max(1, int(m.get("lot") or 1)), "tf": tf, "product": product,
             "risk_pct": max(0.1, min(float(cfg.get("risk_pct") or 1), 10)),
             "max_capital": float(cfg.get("max_capital") or 0) or None, "qty_fixed": int(cfg.get("qty") or 0) or None,
             "amount": float(cfg.get("amount") or 0) or None, "sizing": cfg.get("sizing") or "risk",
             "cycles_left": max(0, min(int(cfg.get("cycles") or 1), 50) - 1), "cycle": int(cfg.get("_cycle") or 1),
             "ai_confirm": bool(cfg.get("ai_confirm")), "ai": None,
             "cooldown_bars": max(0, min(int(cfg.get("cooldown_bars", 2) or 0), 50)),
             "max_losses": max(0, min(int(cfg.get("max_losses", 3) or 0), 50)),
             "cooldown_until": float(cfg.get("_cooldown_until") or 0),
             "fleet": cfg.get("fleet"), "fleet_max": max(1, int(cfg.get("fleet_max") or 1)), "fleet_name": cfg.get("fleet_name"),
             "evaluating": False,
             "cfg": {kk: v for kk, v in cfg.items() if not kk.startswith("_")},
             "trail": bool(cfg.get("trail", True)), "offhours": bool(cfg.get("offhours")) and mode == "demo",
             "params": params, "state": "armed", "side": 0, "qty": 0, "entry_px": None, "stop": None, "target": None,
             "risk": None, "best": None, "exit_px": None, "pnl": None, "charges": 0.0, "msg": "Armed - waiting for the right setup",
             "created": time.time(), "entry_ts": None, "exit_ts": None, "events": [], "last_bar": 0, "next_eval": 0,
             "busy": False, "sl_order": None, "learned": None, "signal": None}
        if cfg.get("learn"):
            try:
                for attempt in range(3):          # Angel's candle API rate-limits bursts: retry before giving up
                    try:
                        bt = self.backtest(k, tf, params, b["risk_pct"], product,
                                           b["amount"] if b["sizing"] == "amount" else None,
                                           b["qty_fixed"] if b["sizing"] == "qty" else None)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 + 2 * attempt)
                dis = stg.learned_disabled(bt)
                params["disabled"] = sorted(set(dis) | set(user_off))
                b["learned"] = {"trades": bt["trades"], "win_rate": bt["win_rate"], "pf": bt["profit_factor"], "disabled": dis,
                                "per": {tid: {"trades": v["trades"], "wins": v["wins"], "avg_r": v["avg_r"]}
                                        for tid, v in (bt.get("per_trigger") or {}).items()}}
                self._ev(b, f"Learned from {bt['bars']} bars: {bt['trades']} trades, {bt['win_rate']}% wins"
                            + (f"; switched off {', '.join(stg.CATALOGUE[d][0] for d in dis)}" if dis else ""))
            except Exception as e:
                self._ev(b, f"Learn-from-history skipped: {e}")
        size_txt = {"amount": f"₹{b['amount']:,.0f} per trade" if b["amount"] else None,
                    "qty": f"{b['qty_fixed']} qty per trade" if b["qty_fixed"] else None}.get(b["sizing"]) or f"risk {b['risk_pct']}% per trade"
        self._ev(b, f"Armed on {b['symbol']} {tf} ({mode.upper()}), {size_txt}"
                    + (f", cycle {b['cycle']} of {b['cycle'] + b['cycles_left']}" if b["cycles_left"] or b["cycle"] > 1 else ""))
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

    # ------------------------------------------------------------------ multi-stock runs
    def start_fleet(self, keys, cfg):
        keys = [k for k in dict.fromkeys(keys) if ":" in k][:100]
        if not keys:
            raise ValueError("No tradable stocks in the list")
        if self.mode == "real" and not self.real_allowed():
            raise ValueError("Real trading is locked")
        fid = uuid.uuid4().hex[:8]
        f = {"name": (cfg.get("fleet_name") or f"{len(keys)} stocks")[:60], "max_open": max(1, min(int(cfg.get("max_open") or 5), 50)),
             "status": "arming", "keys": keys, "skipped": [], "created": time.time(), "mode": self.mode, "tf": cfg.get("tf", "15m")}
        with self.lock:
            self.fleets[fid] = f
        self._save_fleets()

        def arm_all():
            for k in keys:
                if f["status"] == "stopped":
                    break
                try:
                    self.start(dict(cfg, k=k, fleet=fid, fleet_max=f["max_open"], fleet_name=f["name"]))
                except Exception as e:
                    f["skipped"].append([self.ctx.meta(k).get("symbol") or k, str(e)[:120]])
            if f["status"] != "stopped":
                f["status"] = "running"
            self._save_fleets()
            self.push()
        threading.Thread(target=arm_all, daemon=True, name=f"fleet-{fid}").start()
        self.push()
        return dict(f, id=fid)

    def stop_fleet(self, fid, close_positions=False):
        f = self.fleets.get(fid)
        if not f:
            raise ValueError("unknown multi-stock run")
        f["status"] = "stopped"
        n_c = n_x = 0
        for b in list(self.bots.values()):
            if b.get("fleet") != fid:
                continue
            with self.lock:
                if b["state"] == "armed" and not b.get("entering_claim"):
                    b["state"], b["msg"] = "cancelled", "Multi-stock run stopped"
                    self.db.save_bot(b)
                    n_c += 1
            if close_positions and b["state"] == "open":
                self._exit_async(b, "multi-stock run stopped")
                n_x += 1
        self._save_fleets()
        self.ctx.on_keys_changed()
        self.push()
        return {"cancelled": n_c, "closing": n_x}

    def _save_fleets(self):
        try:
            keep = dict(sorted(self.fleets.items(), key=lambda kv: -kv[1].get("created", 0))[:20])
            self.db.set_setting("fleets", keep)
        except Exception:
            pass

    # ------------------------------------------------------------------ walk-forward optimizer
    def optimize(self, k, product="INTRADAY", base=None, sizing=None):
        """Try timeframes x strictness on the first 70% of history, then check the winners on the unseen 30%."""
        base = dict(base or {})
        presets = {"Conservative": {"min_conf": 65, "min_rr": 2.0}, "Balanced": {"min_conf": 50, "min_rr": 1.5},
                   "Active": {"min_conf": 40, "min_rr": 1.2}}
        m = self.ctx.meta(k)
        seg, lot = self._segment(m), max(1, m.get("lot") or 1)
        sizing = sizing or {}
        rows = []
        for tf in ("5m", "15m", "30m", "1h", "1D"):
            try:
                bars = self.bars(k, tf, fresh=False)
            except Exception as e:
                rows.append({"tf": tf, "error": str(e)[:100]})
                continue
            if len(bars) < 200:
                rows.append({"tf": tf, "error": f"only {len(bars)} bars"})
                continue
            cut = int(len(bars) * 0.7)
            intr = tf != "1D" and product == "INTRADAY"
            for name, pr in presets.items():
                P = dict(base, **pr)
                kw = dict(capital=self.wallet["start_cash"] or 100000, risk_pct=sizing.get("risk_pct", 1.0), segment=seg,
                          product=product, lot=lot, intraday=intr, amount=sizing.get("amount"), qty_fixed=sizing.get("qty"))
                ins = stg.backtest(bars[:cut], P, **kw)
                oos = stg.backtest(bars, P, start_at=cut, **kw)
                rows.append({"tf": tf, "preset": name, "min_conf": pr["min_conf"], "min_rr": pr["min_rr"],
                             "in": {x: ins[x] for x in ("trades", "win_rate", "net", "profit_factor", "max_dd_pct")},
                             "out": {x: oos[x] for x in ("trades", "win_rate", "net", "profit_factor", "max_dd_pct")}})
        ok = [r for r in rows if "in" in r and r["in"]["trades"] >= 5]
        ok.sort(key=lambda r: (r["in"]["profit_factor"] or 0), reverse=True)
        best = next((r for r in ok if (r["in"]["profit_factor"] or 0) >= 1.1 and r["out"]["net"] > 0 and r["out"]["trades"] >= 2), None)
        return {"rows": ok + [r for r in rows if r not in ok], "best": best,
                "note": "Chosen on the first 70% of history, then checked on the last 30% it never saw (walk-forward)."}

    def _rearm(self, cfg):
        try:
            if cfg.get("_mode") and cfg["_mode"] != self.mode:
                print(f"[trader] auto-repeat skipped: bot was {cfg['_mode']}, app is now {self.mode}", flush=True)
                return
            self.start(cfg)
        except Exception as e:
            print(f"[trader] auto-repeat failed: {e}", flush=True)

    def enter_now(self, bid):
        """Buy now: skip waiting for a pattern, enter at market, then manage the exit by the rules."""
        with self.lock:
            b = self.bots.get(bid)
            if not b or b["state"] != "armed":
                raise ValueError("Bot is not waiting for an entry")
            if b["busy"]:
                raise ValueError("Bot is busy - try again in a second")
            if b["mode"] == "real" and not self.real_allowed():
                raise ValueError("Real trading is locked")
        bars = self.bars(b["k"], b["tf"], fresh=False)
        if len(bars) < 30:
            raise ValueError("Not enough price history yet")
        S = stg.Series(bars, intraday=b["tf"] != "1D")
        t = self.ctx.get_tick(b["k"]) or {}
        px = t.get("ltp") or S.c[-1]
        atr = S.atr[-1] if not math.isnan(S.atr[-1]) else px * 0.01
        side = 1
        sig = {"dir": side, "price": px, "stop": px - side * stg.DEFAULTS["atr_stop"] * atr,
               "primary": "manual", "conf": None, "rr": 2.0}
        sig["target"] = px + side * 2.0 * abs(px - sig["stop"])
        if b["mode"] == "real" or not market_open(b["exch"]):
            if not market_open(b["exch"]) and not b["offhours"]:
                raise ValueError("Market is closed")
        if not self._enter_async(b, sig):
            raise ValueError("The bot is already buying")
        self._ev(b, "Buy now pressed - entering at market")
        return self._pub(b)

    # ------------------------------------------------------------------ Claude second opinion
    def _ai_context(self, k, tf, S, sig):
        m = self.ctx.meta(k)
        ist = lambda t: datetime.fromtimestamp(t, IST).strftime("%d %b %H:%M")
        name = lambda i: stg.CATALOGUE.get(i, (i,))[0]
        last = range(max(0, S.n - 30), S.n)
        return {
            "symbol": m.get("symbol") or k, "timeframe": tf, "price": S.c[-1],
            "bot_signal": {"direction": "SHORT (sell first, buy back lower)" if sig.get("dir", 1) < 0 else "LONG (buy first, sell higher)",
                           "signal": sig.get("signal", "BUY"), "pattern": name(sig.get("primary")), "confidence_pct": sig.get("conf"),
                           "entry": sig.get("entry") or sig.get("price"), "stop": sig.get("stop"), "target": sig.get("target"),
                           "reward_risk": sig.get("rr"), "bot_notes": sig.get("reasons") or []},
            "learned_model": ({"win_chance": sig["ml"]["p"], "expected_R_after_charges": sig["ml"]["er"],
                               "note": "LightGBM trained on years of this engine's replayed NIFTY 50 trades; "
                                       "measured odds from the past, not a promise"} if sig.get("ml") else None),
            "patterns_on_last_bars": [{"pattern": name(t["id"]), "direction": "up" if t["dir"] > 0 else "down",
                                       "detail": t.get("note"), "bars_ago": t.get("lag", 0)} for t in sig.get("triggers") or []],
            "trend_momentum_votes": [{"filter": name(v["id"]), "vote": round(v["vote"], 2), "reading": v["why"]} for v in sig.get("votes") or []],
            "indicators": {n: (round(getattr(S, a)[-1], 2) if not math.isnan(getattr(S, a)[-1]) else None) for n, a in
                           (("EMA21", "ema21"), ("SMA50", "sma50"), ("SMA200", "sma200"), ("RSI14", "rsi"), ("ADX14", "adx"),
                            ("ATR14", "atr"), ("MACD_hist", "macd_hist"), ("VWAP", "vwap"))},
            "candles_oldest_first": [[ist(S.t[i]), round(S.o[i], 2), round(S.h[i], 2), round(S.l[i], 2), round(S.c[i], 2), int(S.v[i])] for i in last],
            "candle_columns": ["time_IST", "open", "high", "low", "close", "volume"],
            "news": ({"score_-1_to_1": (sig.get("news") or {}).get("score"), "summary": (sig.get("news") or {}).get("why"),
                      "headlines": [{"title": h["title"], "sentiment": h["sentiment"], "impact": h["impact"], "hours_ago": h["age_h"]}
                                    for h in (sig.get("news") or {}).get("headlines") or []]}
                     if sig.get("news") else "no news feed"),
        }

    def ai_review(self, k, tf, params=None):
        if not claude_ai or not claude_ai.available():
            raise ValueError("Claude is not set up: add ANTHROPIC_API_KEY to .env and restart")
        bars = self.bars(k, tf, fresh=False)
        if len(bars) < 40:
            raise ValueError(f"Only {len(bars)} closed {tf} bars - need at least 40")
        S = stg.Series(bars, intraday=tf != "1D")
        sig = stg.evaluate(S, S.n - 1, self._with_news(params, k, tf))
        review = claude_ai.review_trade(self._ai_context(k, tf, S, sig))
        return {"review": review, "signal": sig["signal"], "conf": sig.get("conf")}

    def scan(self, keys, tf, params=None):
        """Evaluate many symbols on the same timeframe; best setups first."""
        out = []
        for k in keys[:40]:
            m = self.ctx.meta(k)
            row = {"k": k, "symbol": m.get("symbol") or k}
            try:
                bars = self.bars(k, tf, fresh=False)
                if len(bars) < 40:
                    raise ValueError(f"only {len(bars)} bars")
                S = stg.Series(bars, intraday=tf != "1D")
                sig = stg.evaluate(S, S.n - 1, self._with_news(params, k, tf))
                row.update(signal=sig["signal"], conf=sig.get("conf"), price=sig["price"], rr=sig.get("rr"),
                           primary=sig.get("primary"), reasons=sig.get("reasons")[:1], dir=sig.get("dir"),
                           triggers=[x["id"] for x in sig["triggers"]][:4],
                           news=(sig.get("news") or {}).get("score") if (sig.get("news") or {}).get("n") else None)
            except Exception as e:
                row.update(signal="ERR", error=str(e)[:120])
            out.append(row)
        rank = {"BUY": 0, "SELL": 1, "WAIT": 2, "ERR": 3}
        out.sort(key=lambda r: (rank.get(r["signal"], 4), -(r.get("conf") or 0)))
        return out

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
                if self.cands:
                    self._dispatch_ranked()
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
            if now < b.get("cooldown_until", 0):
                b["msg"] = f"Cooling down after a loss until {datetime.fromtimestamp(b['cooldown_until'], IST).strftime('%H:%M')}"
                return
            if now < b["next_eval"] or b.get("evaluating"):
                return
            b["evaluating"] = True
            self.work.put((self._evaluate_entry, b))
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
            if now >= b["next_eval"] and not b.get("evaluating"):
                b["evaluating"] = True
                self.work.put((self._manage_on_bar, b))
            # 3) real mode: did the broker-side stop already fire?
            if b["mode"] == "real" and b.get("sl_order") and now - b.get("sl_checked", 0) > 5:
                b["sl_checked"] = now
                self._check_broker_sl(b)

    def _worker(self):
        while True:
            fn, b = self.work.get()
            try:
                if b["state"] in ACTIVE:
                    fn(b)
            except Exception:
                traceback.print_exc()
            finally:
                b["evaluating"] = False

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
        sig = stg.evaluate(S, S.n - 1, self._with_news(b["params"], b["k"], b["tf"]))
        b["signal"] = {kk: sig.get(kk) for kk in ("signal", "conf", "score", "bias", "primary", "stop", "target", "rr", "reasons", "price")}
        nw = sig.get("news") or {}
        b["signal"]["news"] = {"score": nw.get("score"), "n": nw.get("n"), "why": nw.get("why")} if nw else None
        b["signal"]["triggers"] = [{"id": x["id"], "dir": x["dir"], "note": x["note"]} for x in sig["triggers"]]
        if sig["signal"] in ("BUY", "SELL"):
            self.db.save_signal(uuid.uuid4().hex[:12], b["k"], b["tf"], sig)
            sig["ml"] = self._ml(S, sig, b["tf"])
            b["signal"]["ml"] = sig["ml"]
            er = self.expected_r(b, sig)
            b["signal"]["er"] = er
            block = self._ml_block(b, sig)
            if block:
                b["msg"] = block
                self._ev(b, block)
            elif b.get("fleet"):
                self._queue_candidate(b, sig)
            elif er <= self._min_er(b):
                b["msg"] = f"Signal found, but expected profit after charges is {er:+.2f}R - skipped, still watching"
                self._ev(b, b["msg"])
            else:
                self._ev(b, f"Expected profit {er:+.2f}R after charges - buying")
                self._enter_async(b, sig)
        elif b["state"] == "armed":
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
        if (b.get("params") or {}).get("swing") and b["side"] > 0:
            ns = tick_round(stg.swing_stop(S, i))
            if ns > b["stop"]:
                b["trailed"] = True
                self._ev(b, f"Stop moved {b['stop']:.2f} → {ns:.2f} (20-day low)")
                b["stop"] = ns
                if b["mode"] == "real":
                    self._modify_broker_sl(b)
        elif b["trail"] and not math.isnan(S.atr[i]):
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
        why = stg.exit_check(S, i, b["side"], self._with_news(b["params"], b["k"], b["tf"]))
        if why:
            self._exit_async(b, why)
        self.db.save_bot(b)

    # ------------------------------------------------------------------ execution
    def _enter_async(self, b, sig):
        """Start an entry exactly once: a candle check and a Buy-now click can never both buy."""
        if not self._claim(b, sig):
            return False
        threading.Thread(target=self._enter, args=(b, sig), daemon=True).start()
        return True

    def _claim(self, b, sig):
        with self.lock:
            if b["state"] != "armed" or b.get("entering_claim"):
                return False
            if sig.get("primary") != "manual":
                lim = b.get("max_losses") or 0
                if lim and self._today_cached_for(b["mode"]).get("losses", 0) >= lim:
                    b["msg"] = f"Stop-loss guard: {lim} losing trades today - no new entries until tomorrow"
                    b["next_eval"] = time.time() + 600
                    return False
                if b.get("fleet"):
                    busy = sum(1 for x in self.bots.values() if x is not b and x.get("fleet") == b["fleet"]
                               and x["state"] in ("entering", "open", "exiting"))
                    if busy >= b.get("fleet_max", 1):
                        b["msg"] = f"Signal found, but the multi-stock run is full ({busy}/{b['fleet_max']} positions) - waiting for a slot"
                        return False
            b["entering_claim"] = True
            b["busy"] = True
            b["state"] = "entering"
        return True

    # ------------------------------------------------------------------ ranking (multi-stock runs)
    def expected_r(self, b, sig):
        """Expected profit of a setup in R (1R = the amount the stop risks), after charges and slippage.
        Win chance: confidence-based prior (backtests here win 25-50% of trades), blended with this pattern's
        own record on this stock when 'learn from history' measured it. Small nudge from the news score."""
        conf = float(sig.get("conf") or 0)
        rr = float(sig.get("rr") or 0)
        ml = sig.get("ml")
        if ml:            # measured on years of replayed trades, already after charges + slippage
            er = float(ml["er"])
            nw = (sig.get("news") or {}).get("score")
            return round(er + (0.2 * float(nw) if nw else 0.0), 3)
        p0 = 0.25 + 0.30 * min(conf, 100) / 100
        er = p0 * rr - (1 - p0)
        per = ((b.get("learned") or {}).get("per") or {}).get(sig.get("primary"))
        if per and per.get("trades", 0) >= 3:
            n, k = per["trades"], 5.0
            er = (n * float(per["avg_r"]) + k * er) / (n + k)
        price, stop = float(sig.get("price") or 0), float(sig.get("stop") or 0)
        risk = abs(price - stop)
        if price > 0 and risk > 0:
            if b.get("sizing") == "amount" and b.get("amount"):
                qty = int(b["amount"] / price)
            elif b.get("sizing") == "qty" and b.get("qty_fixed"):
                qty = int(b["qty_fixed"])
            else:
                qty = max(1, int(10000 / price))
            qty = max(1, qty)
            # round-trip charges include fixed per-order costs (brokerage minimum, DP charge), so they are
            # computed for the real order size - on small amounts they can eat the whole edge
            ch = (stg.charges(b["segment"], b["product"], "BUY", qty, price) +
                  stg.charges(b["segment"], b["product"], "SELL", qty, price))
            slip = 2 * 0.0003 * price * qty
            er -= (ch + slip) / (risk * qty)
        nw = (sig.get("news") or {}).get("score")
        if nw:
            er += 0.2 * float(nw)
        return round(er, 3)

    def _ml(self, S, sig, tf):
        """Learned win chance + expected R for this setup (None if no model for this timeframe)."""
        if not ml_model:
            return None
        m = ml_model.get()
        if not m.ok or m.meta.get("tf") != tf:
            return None
        try:
            return m.predict(S, S.n - 1, sig)
        except Exception as e:
            print(f"[trader] ML predict failed: {e}", flush=True)
            return None

    def _ml_block(self, b, sig):
        """Message if the learned model's win chance is under the user's minimum, else None."""
        ml = sig.get("ml")
        try:
            need = float((b.get("params") or {}).get("min_prob") or 0)
        except (TypeError, ValueError):
            need = 0.0
        if ml and need > 0 and ml["p"] * 100 < need:
            return (f"Signal found, but the learned model gives it only {ml['p'] * 100:.0f}% win chance "
                    f"(you need {need:.0f}%) - skipped, still watching")
        return None

    def _min_er(self, b):
        try:
            return max(0.0, float((b.get("params") or {}).get("min_er") or 0))
        except (TypeError, ValueError):
            return 0.0

    def _queue_candidate(self, b, sig):
        er = self.expected_r(b, sig)
        if er <= self._min_er(b):
            b["msg"] = f"Signal found, but expected profit after charges is {er:+.2f}R - skipped"
            self._ev(b, b["msg"])
            return
        with self.lock:
            q = self.cands.setdefault(b["fleet"], [])
            q[:] = [c for c in q if c["b"] is not b]
            q.append({"b": b, "sig": sig, "er": er, "t": time.time()})
        ml = sig.get("ml")
        tag = f", learned win chance {ml['p'] * 100:.0f}%" if ml else ""
        b["msg"] = f"Signal found (expected {er:+.2f}R{tag}) - ranking it against the other stocks"

    def _dispatch_ranked(self):
        """Every few seconds: once a fleet's signals have had time to arrive (20 s window, or all checks done),
        rank them by expected profit and buy the best first while slots and cash last."""
        now = time.time()
        for fid in list(self.cands):
            with self.lock:
                q = self.cands.get(fid) or []
                if not q:
                    self.cands.pop(fid, None)
                    continue
                waiting = any(b.get("evaluating") for b in self.bots.values() if b.get("fleet") == fid)
                if now - min(c["t"] for c in q) < (20 if waiting else 3):
                    continue
                batch = sorted(q, key=lambda c: -c["er"])
                self.cands[fid] = []
            f = self.fleets.get(fid, {})
            f["last_rank"] = [[c["b"]["symbol"], c["er"]] for c in batch[:12]]
            f["last_rank_ts"] = now
            threading.Thread(target=self._enter_ranked, args=(batch,), daemon=True, name=f"rank-{fid}").start()

    def _enter_ranked(self, batch):
        n = len(batch)
        for rank, c in enumerate(batch, 1):
            b, sig = c["b"], c["sig"]
            if time.time() - c["t"] > 120:
                b["msg"] = "Signal expired before a slot was free - waiting for the next setup"
                continue
            if b["state"] != "armed":
                continue
            if not self._claim(b, sig):
                b["msg"] = f"Ranked #{rank} of {n} (expected {c['er']:+.2f}R) - " + (b.get("msg") or "no free slot")
                continue
            self._ev(b, f"Ranked #{rank} of {n} by expected profit ({c['er']:+.2f}R) - buying")
            self._enter(b, sig)          # sequential: cash is spent before the next one is sized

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
        if b.get("sizing") == "qty" and b["qty_fixed"]:
            qty = b["qty_fixed"]
        elif b.get("sizing") == "amount" and b.get("amount"):
            qty = int(min(b["amount"], cash) / price) if price > 0 else 0
            if qty < b["lot"] and b["lot"] > 1:
                qty = 0
        elif b["qty_fixed"]:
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

    def _ai_gate(self, b, sig):
        """Claude must approve pattern entries when the bot was armed with ai_confirm. True = go ahead."""
        if not b.get("ai_confirm") or sig.get("primary") == "manual":
            return True
        if not claude_ai or not claude_ai.available():
            self._ev(b, "Claude approval skipped: ANTHROPIC_API_KEY not set - using the rules only")
            return True
        try:
            bars = self.bars(b["k"], b["tf"], fresh=False)
            S = stg.Series(bars, intraday=b["tf"] != "1D")
            rv = claude_ai.review_trade(self._ai_context(b["k"], b["tf"], S, sig))
        except Exception as e:
            self._ev(b, f"Claude review unavailable ({str(e)[:120]}) - using the rules only")
            return True
        b["ai"] = {"verdict": rv["verdict"], "confidence": rv["confidence"], "summary": rv["summary"][:300], "ts": time.time()}
        self._ev(b, f"Claude: {rv['verdict']} ({rv['confidence']}%) in {rv['seconds']}s - {rv['summary'][:200]}")
        if rv["verdict"] != "BUY":
            b["state"] = "armed"
            b["msg"] = f"Claude said {rv['verdict']}: {rv['summary'][:160]} - waiting for the next setup"
            return False
        return True

    def _enter(self, b, sig):
        try:
            if not self._ai_gate(b, sig):
                return
            side = sig["dir"]
            t = self.ctx.get_tick(b["k"]) or {}
            ltp = t.get("ltp") or sig["price"]
            ask = ((t.get("asks") or [[None]])[0][0]) or ltp
            bid = ((t.get("bids") or [[None]])[0][0]) or ltp
            ref = ask if side > 0 else bid
            sl_pct, tp_pct = stg._overrides(b["params"])
            stop = tick_round(ref * (1 - side * sl_pct / 100)) if sl_pct else tick_round(sig["stop"])
            # same rule as the backtest: keep the pattern's stop, keep the reward distance from the actual price
            target = tick_round(ref * (1 + side * tp_pct / 100)) if tp_pct else tick_round(sig["target"] + (ref - sig["price"]))
            min_rr = max(1.0, float(b["params"].get("min_rr", stg.DEFAULTS["min_rr"])) * 0.8)
            if (sl_pct and tp_pct) or sig.get("primary") == "manual":
                min_rr = 0.0
            live_rr = (target - ref) * side / ((ref - stop) * side) if (ref - stop) * side > 0 else 0
            if (ref - stop) * side <= 0 or (target - ref) * side <= 0 or live_rr < min_rr:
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
            if qty <= 0 and b.get("fleet") and cash > 0:
                b["state"], b["msg"] = "armed", f"Signal found, but free cash (₹{cash:,.0f}) is too little right now - waiting"
                return
            if qty <= 0:
                unit = 'lot' if b['lot'] > 1 else 'share'
                if b.get("sizing") == "amount" and b.get("amount") and b["amount"] < ref * b["lot"] <= cash:
                    b["state"], b["msg"] = "cancelled", f"₹{b['amount']:,.0f} buys less than 1 {unit} at ₹{ref:.2f} - raise the amount"
                else:
                    b["state"], b["msg"] = "cancelled", f"Not enough capital for even 1 {unit} at ₹{ref:.2f} (cash ₹{cash:,.0f})"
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
            b.pop("entering_claim", None)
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
                fill = self._real_exit_fill(b)          # broker SL or an earlier exit order may already have closed it
                if fill is None:
                    fill = self._real_market(b, "SELL" if side > 0 else "BUY", qty, track="exit_oid")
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
            hit = getattr(self, "_today", None)
            if hit and hit[1] == b["mode"]:            # the trade row is written in the background: count it now
                hit[2]["pnl"] = round(hit[2]["pnl"] + pnl, 2)
                hit[2]["trades"] += 1
                hit[2]["losses"] = hit[2].get("losses", 0) + (1 if pnl < 0 else 0)
            fleet_live = not b.get("fleet") or self.fleets.get(b["fleet"], {}).get("status", "stopped") != "stopped"   # unknown fleet = stopped
            if b.get("cycles_left", 0) > 0 and b.get("cfg") and fleet_live:
                nxt = dict(b["cfg"], cycles=b["cycles_left"], _cycle=b.get("cycle", 1) + 1, learn=False)
                nxt["disabled"] = b["params"].get("disabled") or []
                nxt["_mode"] = b["mode"]                       # a demo bot must never re-arm as a real one
                if pnl < 0 and b.get("cooldown_bars"):        # freqtrade-style CooldownPeriod
                    nxt["_cooldown_until"] = time.time() + b["cooldown_bars"] * TF_SECS[b["tf"]]
                self._ev(b, f"Auto-repeat: arming cycle {nxt['_cycle']}")
                threading.Timer(2.0, self._rearm, args=(nxt,)).start()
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

    def _safe_status(self, oid):
        """Order status that never raises (the order-book API is rate-limited)."""
        for attempt in range(3):
            try:
                return self._order_status(oid)
            except Exception:
                time.sleep(1.0 + attempt)
        return None

    def _real_exit_fill(self, b):
        """Before sending an exit: if the broker stop-loss or a previous exit order already filled, use that fill
        instead of selling again (selling twice on an intraday product would open a short)."""
        sl = b.get("sl_order")
        if sl:
            o = self._safe_status(sl)
            if o and str(o.get("status", "")).lower() == "complete":
                b["sl_order"] = None
                self._ev(b, "Broker stop-loss had already filled - using its price")
                return float(o.get("averageprice") or b["stop"])
            self._cancel_broker_sl(b)
            o = self._safe_status(sl)                    # it may have filled in the meantime
            if o and str(o.get("status", "")).lower() == "complete":
                self._ev(b, "Broker stop-loss filled while being cancelled - using its price")
                return float(o.get("averageprice") or b["stop"])
        pend = b.get("exit_oid")
        if pend:
            o = self._safe_status(pend)
            st = str((o or {}).get("status", "")).lower()
            if st == "complete":
                b["exit_oid"] = None
                self._ev(b, f"Earlier exit order #{pend} had filled - using its price")
                return float(o.get("averageprice") or 0) or None
            if o is None or st not in ("rejected", "cancelled"):
                try:                                     # still working (or unknown): cancel before sending a new one
                    self.ctx.api().cancelOrder(pend, "NORMAL")
                except Exception:
                    pass
                time.sleep(1.0)
                o = self._safe_status(pend)
                if o and str(o.get("status", "")).lower() == "complete":
                    b["exit_oid"] = None
                    return float(o.get("averageprice") or 0) or None
                if not o or str(o.get("status", "")).lower() not in ("rejected", "cancelled"):
                    raise RuntimeError(f"previous exit order #{pend} state unknown - not sending another; check Angel One")
            b["exit_oid"] = None
        return None

    def _real_market(self, b, side, qty, track=None):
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
        if track:
            b[track] = oid
        for _ in range(30):
            time.sleep(1.0)
            o = self._safe_status(oid)
            st = (o or {}).get("status", "").lower()
            if st == "complete":
                if track:
                    b[track] = None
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

    def _pub(self, b, events=None):
        out = {k: v for k, v in b.items() if k not in ("busy", "evaluating", "entering_claim", "cfg")}
        if events is not None:
            out["events"] = (b.get("events") or [])[-events:]
        return out

    def _bot_list(self):
        """Every active bot + the 40 most recent finished ones (events trimmed: pushed every few seconds)."""
        allb = sorted(self.bots.values(), key=lambda x: -x["created"])
        act = [b for b in allb if b["state"] in ACTIVE]
        done = [b for b in allb if b["state"] not in ACTIVE][:40]
        return [self._pub(b, events=12) for b in (act + done)[:250]]

    def _fleet_list(self):
        out = []
        for fid, f in sorted(self.fleets.items(), key=lambda kv: -kv[1].get("created", 0)):
            bs = [b for b in self.bots.values() if b.get("fleet") == fid]
            done = [b for b in bs if b["state"] == "done"]
            out.append(dict(f, id=fid, watching=sum(b["state"] == "armed" for b in bs),
                            open=sum(b["state"] in ("entering", "open", "exiting") for b in bs),
                            closed=len(done), wins=sum((b.get("pnl") or 0) > 0 for b in done),
                            realized=round(sum(b.get("pnl") or 0 for b in done), 2),
                            unrealized=round(sum(b.get("upnl") or 0 for b in bs if b["state"] == "open"), 2)))
        return out[:10]

    def _today_cached_for(self, mode):
        if mode == self.mode:
            return self._today_cached()
        return self.today_pnl(mode)

    def _today_cached(self):
        hit = getattr(self, "_today", None)
        if not hit or time.time() - hit[0] > 60 or hit[1] != self.mode:      # DB read at most once a minute
            self._today = (time.time(), self.mode, self.today_pnl(self.mode))
        return self._today[2]

    def push(self):
        self.last_push = time.time()
        try:
            self.ctx.broadcast({"type": "trader", "mode": self.mode, "wallet": dict(self.wallet), "real_funds": self.real_funds,
                                "today": self._today_cached(),
                                "fleets": self._fleet_list(), "bots": self._bot_list()})
        except Exception:
            pass
