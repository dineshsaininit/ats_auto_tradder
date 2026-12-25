"""
Aasiom Live Market Portal
-------------------------
Logs in to Angel One SmartAPI, opens the SmartWebSocketV2 feed (SnapQuote mode:
LTP + OHLC + volume + OI + 5-level depth) and pushes every tick to the browser
over a local WebSocket the moment it arrives. No polling, no throttling.

Screens: Watchlist, Option Chain (live, all F&O underlyings), Futures (with basis).

Run:  python server.py   ->  open http://localhost:8000
"""
import asyncio
import collections
import json
import logging
import uuid
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pyotp
import requests
import uvicorn
from dotenv import load_dotenv
import logzero
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from SmartApi import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

try:
    import orjson

    def dumps(o):
        return orjson.dumps(o).decode()
except ImportError:  # pragma: no cover
    def dumps(o):
        return json.dumps(o, separators=(",", ":"))

BASE = Path(__file__).parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
load_dotenv(BASE / ".env")
logzero.loglevel(logging.CRITICAL)  # SmartApi logs the PIN in plain text on login errors

import ai  # noqa: E402  (reads model overrides from .env)
import news  # noqa: E402
import db as dbmod  # noqa: E402
import strategies  # noqa: E402
import trader as tradermod  # noqa: E402

API_KEY = os.getenv("ANGEL_API_KEY", "").strip()
CLIENT_CODE = os.getenv("ANGEL_CLIENT_CODE", "").strip()
PIN = os.getenv("ANGEL_PIN", "").strip()
TOTP_SECRET = os.getenv("ANGEL_TOTP_SECRET", "").strip().replace(" ", "")
PORT = int(os.getenv("PORT", "8000"))

SCRIP_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]
SCRIP_FILE = DATA / "scrip_master.json"
WATCH_FILE = DATA / "watchlist.json"
AI_LOG = DATA / "ai_history.jsonl"
MODE = SmartWebSocketV2.SNAP_QUOTE  # 3 = LTP + quote + OI + best-5 depth
CORRELATION_ID = "aasiom0001"
MAX_TOKENS = 1000  # SmartAPI limit per connection

EXCH_TYPE = {"NSE": 1, "NFO": 2, "BSE": 3, "BFO": 4, "MCX": 5, "NCDEX": 7, "CDS": 13}

# Index underlyings -> spot index token (verified against the instrument master)
INDEX_SPOT = {
    "NIFTY": (1, "99926000", "NIFTY 50"),
    "BANKNIFTY": (1, "99926009", "NIFTY BANK"),
    "FINNIFTY": (1, "99926037", "NIFTY FIN SERVICE"),
    "MIDCPNIFTY": (1, "99926074", "NIFTY MID SELECT"),
    "NIFTYNXT50": (1, "99926013", "NIFTY NEXT 50"),
    "SENSEX": (3, "99919000", "SENSEX"),
    "BANKEX": (3, "99919012", "BANKEX"),
}
INDEX_ORDER = list(INDEX_SPOT)

DEFAULT_WATCHLIST = [
    {"exch": 1, "token": "99926000", "symbol": "NIFTY 50", "name": "Nifty 50 Index"},
    {"exch": 1, "token": "99926009", "symbol": "NIFTY BANK", "name": "Nifty Bank Index"},
    {"exch": 1, "token": "99926037", "symbol": "NIFTY FIN SERVICE", "name": "Nifty Financial Services"},
    {"exch": 3, "token": "99919000", "symbol": "SENSEX", "name": "BSE Sensex"},
    {"exch": 1, "token": "2885", "symbol": "RELIANCE-EQ", "name": "RELIANCE"},
    {"exch": 1, "token": "1333", "symbol": "HDFCBANK-EQ", "name": "HDFCBANK"},
    {"exch": 1, "token": "4963", "symbol": "ICICIBANK-EQ", "name": "ICICIBANK"},
    {"exch": 1, "token": "1594", "symbol": "INFY-EQ", "name": "INFY"},
    {"exch": 1, "token": "11536", "symbol": "TCS-EQ", "name": "TCS"},
    {"exch": 1, "token": "3045", "symbol": "SBIN-EQ", "name": "SBIN"},
    {"exch": 1, "token": "1660", "symbol": "ITC-EQ", "name": "ITC"},
    {"exch": 1, "token": "11483", "symbol": "LT-EQ", "name": "LT"},
    {"exch": 1, "token": "5900", "symbol": "AXISBANK-EQ", "name": "AXISBANK"},
    {"exch": 1, "token": "10604", "symbol": "BHARTIARTL-EQ", "name": "BHARTIARTL"},
    {"exch": 1, "token": "1922", "symbol": "KOTAKBANK-EQ", "name": "KOTAKBANK"},
]


def key_of(exch, token):
    return f"{exch}:{token}"


def split_key(k):
    e, t = k.split(":", 1)
    return int(e), t


# --------------------------------------------------------------------------- state
class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.watchlist = self._load_watchlist()
        self.ticks = {}          # key -> last normalized tick
        self.status = {"feed": "starting", "message": "Starting...", "client": CLIENT_CODE}
        self.tick_count = 0
        self.sws = None
        self.connected = False
        self.active = set()      # keys currently subscribed on Angel's socket
        self.scrips = []         # search index
        self.scrip_status = "loading"
        self.fno = {}            # underlying -> F&O contract index
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=4000))  # key -> (ts, ltp)
        self.oi0 = {}            # first OI seen this session (Angel sends no day OI change)
        self.ai_view = set()     # keys the AI analyst needs subscribed
        self.snaps = {}          # snapshot id -> snapshot

    def _load_watchlist(self):
        if WATCH_FILE.exists():
            try:
                return json.loads(WATCH_FILE.read_text())
            except Exception:
                pass
        return list(DEFAULT_WATCHLIST)

    def save_watchlist(self):
        WATCH_FILE.write_text(json.dumps(self.watchlist, indent=1))


S = State()
LOOP: asyncio.AbstractEventLoop | None = None
CLIENTS: set["Client"] = set()
TRADER = None   # auto trader (set up in init_trader)


class Client:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.view: set[str] = set()   # keys this browser is looking at (chain, futures, detail)
        self.q: asyncio.Queue[str] = asyncio.Queue(maxsize=50000)

    def push(self, msg: str):
        if self.q.full():  # slow browser: drop oldest rather than lag behind
            try:
                self.q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.q.put_nowait(msg)


def _fanout(msg: str):
    for c in CLIENTS:
        c.push(msg)


def broadcast(obj):
    """Thread-safe: callable from the SmartAPI feed thread."""
    msg = dumps(obj)
    if LOOP is not None:
        LOOP.call_soon_threadsafe(_fanout, msg)


def set_status(feed, message):
    S.status.update(feed=feed, message=message, ts=time.time())
    broadcast({"type": "status", **S.status})
    print(f"[feed] {feed}: {message}", flush=True)


# --------------------------------------------------------------------------- ticks
def normalize(t):
    exch = t.get("exchange_type")
    div = 1e7 if exch == 13 else 100.0
    g = t.get
    out = {"type": "tick", "k": f"{exch}:{g('token')}", "ltp": g("last_traded_price", 0) / div,
           "ts": g("exchange_timestamp"), "seq": g("sequence_number"), "rx": time.time() * 1000}
    if "open_price_of_the_day" in t:
        out.update(
            ltq=g("last_traded_quantity"), atp=g("average_traded_price", 0) / div,
            vol=g("volume_trade_for_the_day"), tbq=g("total_buy_quantity"), tsq=g("total_sell_quantity"),
            o=g("open_price_of_the_day", 0) / div, h=g("high_price_of_the_day", 0) / div,
            l=g("low_price_of_the_day", 0) / div, c=g("closed_price", 0) / div,
        )
    if "open_interest" in t:
        out.update(
            oi=g("open_interest"), ltt=g("last_traded_timestamp"),
            uc=g("upper_circuit_limit", 0) / div, lc=g("lower_circuit_limit", 0) / div,
            h52=g("52_week_high_price", 0) / div, l52=g("52_week_low_price", 0) / div,
            bids=[[d["price"] / div, d["quantity"], d["no of orders"]] for d in t.get("best_5_buy_data", ())],
            asks=[[d["price"] / div, d["quantity"], d["no of orders"]] for d in t.get("best_5_sell_data", ())],
        )
    return out


def token_list(keys):
    groups = {}
    for k in keys:
        e, t = split_key(k)
        groups.setdefault(e, []).append(t)
    return [{"exchangeType": e, "tokens": toks} for e, toks in groups.items()]


# --------------------------------------------------------------------------- subscription manager
def desired_keys():
    """Watchlist first, then whatever any open browser is viewing. Capped at Angel's 1000 limit."""
    with S.lock:
        keys = [key_of(w["exch"], w["token"]) for w in S.watchlist]
    seen = set(keys)
    bot_keys = TRADER.keys() if TRADER else set()
    for k in bot_keys:                     # running bots must keep their feed even with no browser open
        if k not in seen:
            seen.add(k)
            keys.append(k)
    for view in [c.view for c in list(CLIENTS)] + [S.ai_view]:
        for k in view:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return set(keys[:MAX_TOKENS])


def sync_subscriptions(force=False):
    """Diff wanted vs. active subscriptions and send only the changes to Angel."""
    with S.lock:
        sws = S.sws
        if not (sws and S.connected):
            return
        want = desired_keys()
        if force:
            S.active = set()
        add, rem = want - S.active, S.active - want
        try:
            for chunk in _chunks(sorted(rem)):
                sws.unsubscribe(CORRELATION_ID, MODE, token_list(chunk))
            for chunk in _chunks(sorted(add)):
                sws.subscribe(CORRELATION_ID, MODE, token_list(chunk))
            S.active = want
        except Exception as e:
            print("[feed] subscribe error:", e, flush=True)


def _chunks(seq, n=200):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# --------------------------------------------------------------------------- feed
def login():
    if not (API_KEY and CLIENT_CODE and PIN and TOTP_SECRET):
        raise RuntimeError("Fill ANGEL_CLIENT_CODE, ANGEL_PIN and ANGEL_TOTP_SECRET in the .env file, then restart.")
    api = SmartConnect(api_key=API_KEY, timeout=20)
    totp = pyotp.TOTP(TOTP_SECRET).now()
    res = api.generateSession(CLIENT_CODE, PIN, totp)
    if not res or not res.get("status"):
        raise RuntimeError(f"Login failed: {(res or {}).get('message', res)}")
    S.api = api
    return res["data"]["jwtToken"], api.getfeedToken()


def feed_thread():
    backoff = 2
    while True:
        try:
            set_status("connecting", "Logging in to Angel One SmartAPI...")
            jwt, feed_token = login()
            sws = SmartWebSocketV2(jwt, API_KEY, CLIENT_CODE, feed_token, max_retry_attempt=0)
            sws.input_request_dict = {}  # library default is a shared class-level dict that only grows
            ticks, hist, oi0 = S.ticks, S.hist, S.oi0

            def on_open(ws):
                nonlocal backoff
                backoff = 2
                S.connected = True
                sync_subscriptions(force=True)
                set_status("live", f"Streaming {len(S.active)} instruments (SnapQuote)")

            def on_data(ws, data):
                try:
                    t = normalize(data)
                except Exception:
                    return
                k = t["k"]
                if "oi" in t:
                    t["oi0"] = oi0.setdefault(k, t["oi"])
                if t["ltp"]:
                    hist[k].append((t["ts"] or t["rx"], t["ltp"]))
                ticks[k] = t
                S.tick_count += 1
                LOOP.call_soon_threadsafe(_fanout, dumps(t))

            def on_error(*args):
                set_status("error", f"Feed error: {args[-1] if args else ''}")

            def on_close(ws, *a):
                S.connected = False

            sws.on_open, sws.on_data, sws.on_error, sws.on_close = on_open, on_data, on_error, on_close
            S.sws = sws
            sws.connect()  # blocks until the socket closes
        except Exception as e:
            set_status("error", str(e))
            if "Fill ANGEL_" in str(e):
                return
        S.connected = False
        S.sws = None
        S.active = set()
        set_status("reconnecting", f"Disconnected. Reconnecting in {backoff}s...")
        time.sleep(backoff)
        backoff = min(backoff * 2, 60)


# --------------------------------------------------------------------------- scrip master
def download_scrips():
    """Angel's server is slow (~50-100 KB/s for ~38 MB) and drops mid-way, so
    stream to a .part file and resume with HTTP Range across retries/mirrors."""
    part = SCRIP_FILE.with_suffix(".part")
    if part.exists() and time.time() - part.stat().st_mtime > 3600:
        part.unlink()
    total = None
    for attempt in range(40):
        url = SCRIP_URLS[attempt % len(SCRIP_URLS)]
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as r:
                if r.status_code == 200 and have:
                    have = 0
                    part.unlink(missing_ok=True)
                elif r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                if r.status_code == 200:
                    total = int(r.headers.get("Content-Length") or 0) or None
                with open(part, "ab") as f:
                    for chunk in r.iter_content(256 * 1024):
                        f.write(chunk)
                        have += len(chunk)
                        if not S.scrips:
                            S.scrip_status = (f"downloading {have / 1e6:.1f}/{total / 1e6:.1f} MB" if total
                                              else f"downloading {have / 1e6:.1f} MB")
            if r.status_code == 206 and total is None:
                total = int(r.headers.get("Content-Range", "/0").rsplit("/", 1)[-1] or 0) or None
            if total is None or part.stat().st_size >= total:
                part.replace(SCRIP_FILE)
                return
        except Exception as e:
            print(f"[scrip] download interrupted ({e}); resuming...", flush=True)
            time.sleep(2)
    raise RuntimeError("instrument master download failed")


def load_scrips():
    try:
        if SCRIP_FILE.exists():
            index_scrips()
        if not SCRIP_FILE.exists() or time.time() - SCRIP_FILE.stat().st_mtime > 20 * 3600:
            print("[scrip] downloading instrument master (~38 MB, Angel's server is slow)...", flush=True)
            download_scrips()
            index_scrips()
    except Exception as e:
        if not S.scrips:
            S.scrip_status = f"error: {e}"
        print("[scrip] failed:", e, flush=True)


def _exp(s):
    try:
        return datetime.strptime(s, "%d%b%Y").date()
    except Exception:
        return None


def index_scrips():
    raw = json.loads(SCRIP_FILE.read_text(encoding="utf-8"))
    idx, eq, fno, meta = [], {}, {}, {}
    today = datetime.now().date()
    for s in raw:
        seg = s.get("exch_seg")
        if seg not in EXCH_TYPE:
            continue
        sym, name, itype = s.get("symbol", ""), s.get("name") or "", s.get("instrumenttype", "")
        lot_ = int(float(s.get("lotsize") or 1) or 1)
        idx.append({"exch": EXCH_TYPE[seg], "seg": seg, "token": s.get("token"), "symbol": sym, "name": name,
                    "itype": itype, "expiry": s.get("expiry", ""), "lot": lot_, "_u": sym.upper(), "_n": name.upper()})
        meta[f"{EXCH_TYPE[seg]}:{s.get('token')}"] = {"symbol": sym, "name": name, "exch": EXCH_TYPE[seg], "seg": seg,
                                                     "itype": itype, "lot": lot_}
        if seg == "NSE" and sym.endswith("-EQ"):
            eq[name] = (1, s["token"], sym)
        # Index F&O: NFO for NSE indices, BFO for SENSEX/BANKEX. Stock F&O: NFO only.
        is_idx = itype in ("OPTIDX", "FUTIDX") and name in INDEX_SPOT and seg in ("NFO", "BFO")
        is_stk = itype in ("OPTSTK", "FUTSTK") and seg == "NFO"
        if not (is_idx or is_stk) or "TEST" in name:  # Angel ships dummy NSETEST contracts
            continue
        e = _exp(s.get("expiry", ""))
        if not e or e < today:
            continue
        u = fno.setdefault(name, {"opts": {}, "futs": [], "lot": 0, "kind": "index" if is_idx else "stock"})
        lot = int(float(s.get("lotsize") or 0))
        if itype.startswith("FUT"):
            u["futs"].append({"exch": EXCH_TYPE[seg], "token": s["token"], "symbol": sym,
                              "expiry": e.isoformat(), "lot": lot})
        else:
            strike = float(s.get("strike") or 0) / 100
            side = "ce" if sym.endswith("CE") else "pe"
            row = u["opts"].setdefault(e.isoformat(), {}).setdefault(strike, {"s": strike})
            row[side] = {"exch": EXCH_TYPE[seg], "token": s["token"], "symbol": sym}
            u["lot"] = u["lot"] or lot
    for name, u in fno.items():
        u["futs"].sort(key=lambda f: f["expiry"])
        src = INDEX_SPOT.get(name) or eq.get(name)
        u["spot"] = {"exch": src[0], "token": src[1], "symbol": src[2]} if src else None
        u["expiries"] = sorted(u["opts"])
    S.scrips = idx
    S.fno = fno
    S.eq = eq
    S.meta = meta
    S.scrip_status = f"{len(idx):,} instruments"
    print(f"[scrip] loaded {len(idx):,} instruments, {len(fno)} F&O underlyings", flush=True)


def search(q, limit=30):
    q = q.upper().strip()
    if not q:
        return []
    scored = []
    for s in S.scrips:
        u, n = s["_u"], s["_n"]
        if u.startswith(q) or n.startswith(q):
            score = 0
        elif q in u or q in n:
            score = 2
        else:
            continue
        if s["seg"] == "NSE" and (u.endswith("-EQ") or s["itype"] == "AMXIDX"):
            score -= 1
        elif s["seg"] in ("NFO", "BFO", "MCX", "CDS", "NCDEX"):
            score += 1
        scored.append((score, len(u), s))
        if len(scored) > 4000:
            break
    scored.sort(key=lambda x: (x[0], x[1]))
    return [{k: v for k, v in s.items() if not k.startswith("_")} for _, _, s in scored[:limit]]


# --------------------------------------------------------------------------- web app
@asynccontextmanager
async def lifespan(app):
    global LOOP
    LOOP = asyncio.get_running_loop()
    init_trader()
    threading.Thread(target=feed_thread, daemon=True, name="smartapi-feed").start()
    threading.Thread(target=load_scrips, daemon=True, name="scrip-loader").start()

    def news_loop():
        for _ in range(60):                 # let the instrument list load first so stocks can be tagged
            if S.fno:
                break
            time.sleep(0.5)
        NEWS.run_forever(every=60)
    threading.Thread(target=news_loop, daemon=True, name="news").start()

    async def stats():
        last = 0
        while True:
            await asyncio.sleep(1)
            n = S.tick_count
            _fanout(dumps({"type": "stats", "tps": n - last, "total": n, "subs": len(S.active)}))
            last = n

    task = asyncio.create_task(stats())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(BASE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


# --------------------------------------------------------------------------- historical candles
EXCH_STR = {1: "NSE", 2: "NFO", 3: "BSE", 4: "BFO", 5: "MCX", 7: "NCDEX", 13: "CDS"}
# timeframe -> (Angel interval, seconds per bar, days of history; within Angel's per-request limits)
TF = {"1m": ("ONE_MINUTE", 60, 5), "3m": ("THREE_MINUTE", 180, 12), "5m": ("FIVE_MINUTE", 300, 20),
      "10m": ("TEN_MINUTE", 600, 30), "15m": ("FIFTEEN_MINUTE", 900, 45), "30m": ("THIRTY_MINUTE", 1800, 90),
      "1h": ("ONE_HOUR", 3600, 180), "1D": ("ONE_DAY", 86400, 1500)}
_candle_lock = threading.Lock()
_candle_last = [0.0]
_candle_cache = {}


def fetch_candles(k, tf, fresh=False):
    from datetime import timedelta
    interval, secs, days = TF[tf]
    hit = _candle_cache.get((k, tf))
    if hit and time.time() - hit[0] < (3 if fresh else 20):
        return hit[1]
    api = getattr(S, "api", None)
    if api is None:
        raise RuntimeError("Not logged in to Angel One yet")
    exch, token = split_key(k)
    now = datetime.now()
    params = {"exchange": EXCH_STR.get(exch, "NSE"), "symboltoken": token, "interval": interval,
              "fromdate": (now - timedelta(days=days)).strftime("%Y-%m-%d 09:00"),
              "todate": now.strftime("%Y-%m-%d %H:%M")}
    res, err = None, None
    for attempt in range(5):
        with _candle_lock:                   # Angel allows ~3 historical calls/sec and caps calls per minute
            wait = 0.7 - (time.time() - _candle_last[0])
            if wait > 0:
                time.sleep(wait)
            try:
                res = api.getCandleData(params)
                err = None if res and res.get("status") else ((res or {}).get("message") or "candle request failed")
            except Exception as e:      # SmartAPI raises on its plain-text "exceeding access rate" reply
                res, err = None, str(e)
            _candle_last[0] = time.time()
        if not err:
            break
        if "rate" not in err.lower() and "access" not in err.lower():
            break
        if attempt < 4:
            time.sleep(2.0 * (attempt + 1))  # 2, 4, 6, 8 s: rides out a busy minute (e.g. a 50-stock run)
    if err:
        if hit:                              # serve the last good copy rather than failing the bot/page
            return hit[1]
        raise RuntimeError("Angel One rate limit - try again in a few seconds" if "rate" in err.lower() else err)
    bars = []
    for ts, o, h, l, c, v in res.get("data") or []:
        t = int(datetime.fromisoformat(ts).timestamp())   # exchange time with +05:30 offset -> UTC epoch
        bars.append([t, o, h, l, c, v])
    _candle_cache[(k, tf)] = (time.time(), bars)
    return bars


@app.get("/api/candles")
async def api_candles(k: str, tf: str = "5m"):
    if tf not in TF or ":" not in k:
        return JSONResponse({"error": "bad request"}, status_code=400)
    try:
        bars = await asyncio.to_thread(fetch_candles, k, tf)
    except Exception as e:
        return JSONResponse({"error": str(e), "bars": []}, status_code=502)
    return {"k": k, "tf": tf, "secs": TF[tf][1], "bars": bars}


@app.get("/api/ping")
async def api_ping():
    return {"app": "aasiom-portal", "feed": S.status.get("feed")}


@app.get("/api/search")
async def api_search(q: str = ""):
    return JSONResponse({"status": S.scrip_status, "results": await asyncio.to_thread(search, q)})


@app.get("/api/fno")
async def api_fno():
    """All F&O underlyings: indices first (fixed order), then stocks A-Z."""
    out = []
    for name, u in S.fno.items():
        if not u["expiries"] and not u["futs"]:
            continue
        out.append({"name": name, "kind": u["kind"], "lot": u["lot"], "spot": u["spot"],
                    "expiries": u["expiries"], "futs": u["futs"]})
    out.sort(key=lambda x: (0, INDEX_ORDER.index(x["name"]), "") if x["name"] in INDEX_ORDER else (1, 0, x["name"]))
    return JSONResponse({"status": S.scrip_status, "underlyings": out})


@app.get("/api/chain")
async def api_chain(name: str, expiry: str = ""):
    u = S.fno.get(name.upper())
    if not u or not u["expiries"]:
        return JSONResponse({"error": f"No options for {name}"}, status_code=404)
    expiry = expiry if expiry in u["opts"] else u["expiries"][0]
    rows = [u["opts"][expiry][k] for k in sorted(u["opts"][expiry])]
    # future of the same (or next) expiry: used as the forward for IV/greeks
    fut = next((f for f in u["futs"] if f["expiry"] >= expiry), u["futs"][-1] if u["futs"] else None)
    return JSONResponse({"name": name.upper(), "expiry": expiry, "expiries": u["expiries"], "lot": u["lot"],
                         "spot": u["spot"], "fut": fut, "rows": rows})


# --------------------------------------------------------------------------- AI analyst
STRIP_KEYS = [(f"{e}:{t}", sym) for e, t, sym in INDEX_SPOT.values()]


def _okey(o):
    return f'{o["exch"]}:{o["token"]}'


async def _ensure(keys, need=0.8, wait=4.0):
    """Subscribe `keys` for the analyst and wait briefly until most have a quote."""
    S.ai_view |= set(keys)
    await asyncio.to_thread(sync_subscriptions)
    t0 = time.time()
    while time.time() - t0 < wait and S.connected:
        have = sum(1 for k in keys if k in S.ticks)
        if have >= need * len(keys):
            break
        await asyncio.sleep(0.15)


# --------------------------------------------------------------------------- news
def _sym_keys(items):
    """attach the live-quote key (exch:token) for every stock an item mentions"""
    eq = getattr(S, "eq", {})
    for it in items:
        syms = set(it.get("symbols", [])) | set((it.get("ai") or {}).get("stocks", []))
        it["keys"] = {sym: f"{eq[sym][0]}:{eq[sym][1]}" for sym in syms if sym in eq}
        for ix in it.get("indices", []):
            if ix in INDEX_SPOT:
                e, t, _ = INDEX_SPOT[ix]
                it["keys"][ix] = f"{e}:{t}"
    return items


def _news_ai(items):
    for x in items:
        it = NEWS.items.get(x["id"])
        if it:
            x["keys"] = _sym_keys([it])[0]["keys"]
    broadcast({"type": "news_ai", "items": items})


NEWS = news.NewsHub(DATA, fno_names=lambda: set(S.fno) | {w["name"] for w in S.watchlist if w.get("name")},
                    known=lambda: set(getattr(S, "eq", {})),
                    on_new=lambda items: broadcast({"type": "news", "items": _sym_keys(items)[:80]}),
                    on_ai=_news_ai)


@app.get("/api/news")
async def api_news(limit: int = 300):
    return {"items": _sym_keys(NEWS.latest(min(limit, 600))), "status": NEWS.status}


@app.get("/api/ai/providers")
async def ai_providers():
    return {"providers": ai.available()}


@app.post("/api/ai/snapshot")
async def ai_snapshot(body: dict = Body(...)):
    name = str(body.get("name", "NIFTY")).upper()
    u = S.fno.get(name)
    if not u or not u["expiries"]:
        return JSONResponse({"error": f"No options for {name}"}, status_code=404)
    expiry = body.get("expiry") if body.get("expiry") in u["opts"] else u["expiries"][0]
    width = max(5, min(int(body.get("width", 12)), 25))
    fut = next((f for f in u["futs"] if f["expiry"] >= expiry), u["futs"][-1] if u["futs"] else None)
    base = [k for k, _ in STRIP_KEYS] + ([_okey(u["spot"])] if u["spot"] else []) + ([_okey(fut)] if fut else [])
    S.ai_view = set()
    await _ensure(base, need=1.0, wait=3.0)
    spot = (S.ticks.get(_okey(u["spot"])) if u["spot"] else None) or (S.ticks.get(_okey(fut)) if fut else None)
    rows = [u["opts"][expiry][k] for k in sorted(u["opts"][expiry])]
    ai_i = min(range(len(rows)), key=lambda i: abs(rows[i]["s"] - spot["ltp"])) if spot else len(rows) // 2
    opt_keys = [_okey(r[sd]) for r in rows[max(0, ai_i - width): ai_i + width + 1] for sd in ("ce", "pe") if r.get(sd)]
    await _ensure(base + opt_keys)
    with S.lock:
        watch = list(S.watchlist)
    snap = ai.build_snapshot(name, u, expiry, S.ticks, S.hist, STRIP_KEYS, watch, width)
    sid = uuid.uuid4().hex[:12]
    S.snaps[sid] = snap
    while len(S.snaps) > 20:
        S.snaps.pop(next(iter(S.snaps)))
    return {"id": sid, "snapshot": snap, "feed": S.status.get("feed")}


@app.post("/api/ai/ask")
async def ai_ask(body: dict = Body(...)):
    snap = S.snaps.get(body.get("id"))
    if not snap:
        return JSONResponse({"error": "snapshot expired, analyse again"}, status_code=404)
    prov = body.get("provider")
    if prov not in ai.PROVIDERS:
        return JSONResponse({"error": "unknown provider"}, status_code=400)
    res = await asyncio.to_thread(ai.ask, prov, snap, body.get("risk", "moderate"),
                                  body.get("horizon", "intraday"), str(body.get("question", ""))[:1000])
    try:
        with open(AI_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": snap["time_ist"], "underlying": snap["underlying"], "spot": snap["spot"]["ltp"],
                                "provider": prov, "model": res.get("model"), "result": res.get("result"),
                                "error": res.get("error")}) + chr(10))
    except Exception:
        pass
    return res


@app.post("/api/ai/consensus")
async def ai_consensus(body: dict = Body(...)):
    return {"consensus": ai.consensus(body.get("results", []))}


# --------------------------------------------------------------------------- auto trader
def _meta(k):
    m = dict(getattr(S, "meta", {}).get(k) or {})
    if not m:
        with S.lock:
            w = next((w for w in S.watchlist if key_of(w["exch"], w["token"]) == k), None)
        e, _ = split_key(k)
        m = {"symbol": (w or {}).get("symbol") or k, "exch": e, "itype": "", "lot": 1}
    return m


def _trader_bars(k, tf, fresh=False):
    return fetch_candles(k, tf, fresh)


class _Ctx:
    get_tick = staticmethod(lambda k: S.ticks.get(k))
    get_bars = staticmethod(_trader_bars)
    meta = staticmethod(_meta)
    api = staticmethod(lambda: getattr(S, "api", None))
    broadcast = staticmethod(broadcast)
    feed_live = staticmethod(lambda: S.connected)
    on_keys_changed = staticmethod(lambda: threading.Thread(target=sync_subscriptions, daemon=True).start())
    news = staticmethod(lambda k, daily=False: NEWS.score(_meta(k).get("name") or _meta(k).get("symbol") or "", daily))


def init_trader():
    global TRADER
    store = dbmod.DB(os.getenv("DATABASE_URL", ""), DATA / "trader.sqlite3").open()
    TRADER = tradermod.Trader(store, _Ctx).load()


def _err(e, code=400):
    return JSONResponse({"error": str(e)}, status_code=code)


@app.get("/api/trade/state")
async def trade_state():
    return await asyncio.to_thread(TRADER.state)


@app.post("/api/trade/mode")
async def trade_mode(body: dict = Body(...)):
    try:
        return await asyncio.to_thread(TRADER.set_mode, body.get("mode"), str(body.get("confirm", "")))
    except ValueError as e:
        return _err(e)


@app.post("/api/trade/wallet/reset")
async def trade_reset(body: dict = Body(...)):
    try:
        return await asyncio.to_thread(TRADER.reset_wallet, body.get("capital", 100000))
    except (ValueError, TypeError) as e:
        return _err(e)


@app.post("/api/trade/analyze")
async def trade_analyze(body: dict = Body(...)):
    k, tf = str(body.get("k", "")), body.get("tf", "5m")
    if ":" not in k or tf not in TF:
        return _err("pick a symbol and timeframe")
    await _ensure([k], wait=2.0)
    try:
        return await asyncio.to_thread(TRADER.analyze, k, tf, body.get("params"))
    except Exception as e:
        return _err(e, 502)


@app.post("/api/trade/backtest")
async def trade_backtest(body: dict = Body(...)):
    k, tf = str(body.get("k", "")), body.get("tf", "5m")
    if ":" not in k or tf not in TF:
        return _err("pick a symbol and timeframe")
    try:
        sizing = body.get("sizing") or "risk"
        return await asyncio.to_thread(TRADER.backtest, k, tf, body.get("params"), float(body.get("risk_pct", 1)),
                                       body.get("product", "INTRADAY"),
                                       float(body.get("amount") or 0) or None if sizing == "amount" else None,
                                       int(body.get("qty") or 0) or None if sizing == "qty" else None)
    except Exception as e:
        return _err(e, 502)


@app.post("/api/trade/start")
async def trade_start(body: dict = Body(...)):
    try:
        if _meta(str(body.get("k", ""))).get("itype") == "AMXIDX":
            raise ValueError("An index itself can't be bought - pick its future (e.g. NIFTY FUT) or a stock")
        return await asyncio.to_thread(TRADER.start, body)
    except Exception as e:
        return _err(e)


@app.post("/api/trade/cancel")
async def trade_cancel(body: dict = Body(...)):
    try:
        return await asyncio.to_thread(TRADER.cancel, str(body.get("id")))
    except ValueError as e:
        return _err(e)


@app.post("/api/trade/enter_now")
async def trade_enter_now(body: dict = Body(...)):
    try:
        return await asyncio.to_thread(TRADER.enter_now, str(body.get("id")))
    except Exception as e:
        return _err(e)


@app.post("/api/trade/ai_review")
async def trade_ai_review(body: dict = Body(...)):
    k, tf = str(body.get("k", "")), body.get("tf", "15m")
    if ":" not in k or tf not in TF:
        return _err("pick a symbol and timeframe")
    try:
        return await asyncio.to_thread(TRADER.ai_review, k, tf, body.get("params"))
    except ValueError as e:
        return _err(e)
    except Exception as e:
        return _err(ai.friendly("claude", str(e)), 502)


# ready-made lists for multi-stock runs (index members change - the list stays editable in the UI)
UNIVERSES = {
    "nifty50": ["ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV",
                "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK",
                "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK",
                "LT", "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
                "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TMPV", "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO"],
    "banknifty": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "PNB", "AUBANK",
                  "FEDERALBNK", "IDFCFIRSTB", "CANBK"],
    "it": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT", "COFORGE", "MPHASIS", "OFSS"],
}


def _resolve_names(names):
    eq = getattr(S, "eq", None) or {}            # filled once the instrument master has loaded
    keys, unknown = [], []
    for n in names:
        n = str(n).strip().upper()
        if not n:
            continue
        hit = eq.get(n) or eq.get(n[:-3] if n.endswith("-EQ") else n)
        if hit:
            keys.append(f"{hit[0]}:{hit[1]}")
        else:
            unknown.append(n)
    return keys, unknown


_picks_cache = {"t": 0, "data": None, "busy": False}


def _portfolio_picks():
    from ml import rank as rk
    keys, _ = _resolve_names(UNIVERSES["nifty50"])
    hist = {}
    for name, k in zip(UNIVERSES["nifty50"], keys):
        try:
            bars = fetch_candles(k, "1D")
            if len(bars) > 260:
                hist[name] = bars
        except Exception:
            continue
    if len(hist) < 20:
        raise RuntimeError(f"only {len(hist)} stocks loaded - try again in a minute")
    return rk.picks(hist, top=5)


@app.get("/api/portfolio/picks")
async def portfolio_picks(refresh: int = 0):
    """Quarterly portfolio idea list (ranker + 1-month reversal), cached 6 h - ~40 s to compute fresh."""
    c = _picks_cache
    if c["data"] and not refresh and time.time() - c["t"] < 6 * 3600:
        return c["data"]
    if c["busy"]:
        return {"busy": True, **(c["data"] or {})}
    c["busy"] = True
    try:
        data = await asyncio.to_thread(_portfolio_picks)
        c.update(t=time.time(), data=data)
        return data
    except Exception as e:
        return _err(e)
    finally:
        c["busy"] = False


@app.get("/manifest.webmanifest")
async def manifest():
    return FileResponse(BASE / "static" / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker():
    return FileResponse(BASE / "static" / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/api/trade/universes")
async def trade_universes():
    return {"universes": UNIVERSES}


@app.post("/api/trade/fleet/start")
async def trade_fleet_start(body: dict = Body(...)):
    keys = [str(k) for k in (body.get("keys") or []) if ":" in str(k)]
    k2, unknown = _resolve_names(body.get("names") or [])
    keys = [k for k in dict.fromkeys(keys + k2) if _meta(k).get("itype") != "AMXIDX"]
    if not keys:
        return _err("None of those symbols were found" + (f": {', '.join(unknown[:10])}" if unknown else ""))
    cfg = {kk: v for kk, v in body.items() if kk not in ("keys", "names")}
    try:
        f = await asyncio.to_thread(TRADER.start_fleet, keys, cfg)
    except ValueError as e:
        return _err(e)
    return {"fleet": f, "unknown": unknown, "count": len(keys)}


@app.post("/api/trade/fleet/stop")
async def trade_fleet_stop(body: dict = Body(...)):
    try:
        return await asyncio.to_thread(TRADER.stop_fleet, str(body.get("id")), bool(body.get("close")))
    except ValueError as e:
        return _err(e)


@app.post("/api/trade/optimize")
async def trade_optimize(body: dict = Body(...)):
    k = str(body.get("k", ""))
    if ":" not in k:
        return _err("pick a symbol first")
    sizing = {"amount": float(body.get("amount") or 0) or None if body.get("sizing") == "amount" else None,
              "qty": int(body.get("qty") or 0) or None if body.get("sizing") == "qty" else None,
              "risk_pct": float(body.get("risk_pct") or 1)}
    try:
        return await asyncio.to_thread(TRADER.optimize, k, body.get("product", "INTRADAY"), body.get("params"), sizing)
    except Exception as e:
        return _err(e, 502)


@app.post("/api/trade/scan")
async def trade_scan(body: dict = Body(...)):
    tf = body.get("tf", "15m")
    keys = [str(k) for k in (body.get("keys") or []) if ":" in str(k)]
    keys = [k for k in dict.fromkeys(keys) if _meta(k).get("itype") != "AMXIDX"][:40]
    if tf not in TF or not keys:
        return _err("add some stocks to your watchlist (or pick a symbol) to scan")
    await _ensure(keys, wait=1.0)
    try:
        return {"tf": tf, "results": await asyncio.to_thread(TRADER.scan, keys, tf, body.get("params"))}
    except Exception as e:
        return _err(e, 502)


@app.post("/api/trade/dismiss")
async def trade_dismiss(body: dict = Body(...)):
    await asyncio.to_thread(TRADER.dismiss, str(body.get("id")))
    return {"ok": True}


@app.get("/api/trade/history")
async def trade_history(mode: str = "demo", limit: int = 100):
    try:
        return {"trades": await asyncio.to_thread(TRADER.history, mode, min(limit, 500))}
    except Exception as e:
        return _err(e, 502)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    c = Client(ws)
    CLIENTS.add(c)
    with S.lock:
        wl = list(S.watchlist)
    wl_keys = {key_of(w["exch"], w["token"]) for w in wl}
    await ws.send_text(dumps({"type": "snapshot", "watchlist": wl, "status": S.status,
                              "ticks": [t for k, t in list(S.ticks.items()) if k in wl_keys]}))

    async def sender():
        while True:
            msg = await c.q.get()
            await ws.send_text(msg)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            m = json.loads(await ws.receive_text())
            act = m.get("action")
            if act == "view":
                new = {str(k) for k in m.get("keys", [])[:MAX_TOKENS]}
                fresh = new - c.view
                c.view = new
                await asyncio.to_thread(sync_subscriptions)
                cached = [S.ticks[k] for k in fresh if k in S.ticks]  # instant fill from cache
                if cached:
                    await ws.send_text(dumps({"type": "ticks", "ticks": cached}))
            elif act == "add":
                it = m["item"]
                item = {"exch": int(it["exch"]), "token": str(it["token"]),
                        "symbol": it.get("symbol", ""), "name": it.get("name", "")}
                k = key_of(item["exch"], item["token"])
                with S.lock:
                    if any(key_of(w["exch"], w["token"]) == k for w in S.watchlist) or len(S.watchlist) >= MAX_TOKENS:
                        continue
                    S.watchlist.append(item)
                    S.save_watchlist()
                    wl = list(S.watchlist)
                await asyncio.to_thread(sync_subscriptions)
                broadcast({"type": "watchlist", "watchlist": wl})
                if k in S.ticks:
                    await ws.send_text(dumps(S.ticks[k]))
            elif act == "remove":
                k = m["key"]
                with S.lock:
                    S.watchlist = [w for w in S.watchlist if key_of(w["exch"], w["token"]) != k]
                    S.save_watchlist()
                    wl = list(S.watchlist)
                await asyncio.to_thread(sync_subscriptions)
                broadcast({"type": "watchlist", "watchlist": wl})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        send_task.cancel()
        CLIENTS.discard(c)
        await asyncio.to_thread(sync_subscriptions)


def _port_free(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        return sk.connect_ex(("127.0.0.1", port)) != 0


def _already_running(port):
    try:
        return requests.get(f"http://127.0.0.1:{port}/api/ping", timeout=2).json().get("app") == "aasiom-portal"
    except Exception:
        return False


if __name__ == "__main__":
    import sys
    import webbrowser
    port = PORT
    if not _port_free(port):
        if _already_running(port):
            print(f"\n  Portal is already running ->  http://localhost:{port}  (opening browser)\n", flush=True)
            webbrowser.open(f"http://localhost:{port}")
            sys.exit(0)
        while not _port_free(port):          # some other program owns the port: use the next free one
            port += 1
        print(f"  Port {PORT} is used by another program, using {port} instead.", flush=True)
    print(f"\n  Aasiom Live Market Portal ->  http://localhost:{port}\n", flush=True)
    if "--open" in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", ws_ping_interval=20)
