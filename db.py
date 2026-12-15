"""
Storage for the auto trader.

Uses Neon Postgres (DATABASE_URL) and falls back to a local SQLite file when the
URL is missing or unreachable, so the portal never fails to start. Reads are
synchronous; writes go through a background queue so a slow network round-trip
never stalls the trading loop.

SQL is written with %s placeholders; they are rewritten to ? for SQLite.
"""
import json
import queue
import sqlite3
import threading
import time

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)""",
    """CREATE TABLE IF NOT EXISTS wallets (mode TEXT PRIMARY KEY, cash DOUBLE PRECISION, start_cash DOUBLE PRECISION,
         realized DOUBLE PRECISION, charges DOUBLE PRECISION, updated DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS bots (id TEXT PRIMARY KEY, mode TEXT, k TEXT, symbol TEXT, state TEXT,
         data TEXT, created DOUBLE PRECISION, updated DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS trades (id TEXT PRIMARY KEY, bot_id TEXT, mode TEXT, k TEXT, symbol TEXT, side TEXT,
         qty DOUBLE PRECISION, entry_px DOUBLE PRECISION, exit_px DOUBLE PRECISION, entry_ts DOUBLE PRECISION,
         exit_ts DOUBLE PRECISION, pnl DOUBLE PRECISION, charges DOUBLE PRECISION, reason TEXT, trig TEXT, data TEXT)""",
    """CREATE TABLE IF NOT EXISTS candles (k TEXT, tf TEXT, t BIGINT, o DOUBLE PRECISION, h DOUBLE PRECISION,
         l DOUBLE PRECISION, c DOUBLE PRECISION, v DOUBLE PRECISION, PRIMARY KEY (k, tf, t))""",
    """CREATE TABLE IF NOT EXISTS signals (id TEXT PRIMARY KEY, ts DOUBLE PRECISION, k TEXT, tf TEXT, signal TEXT,
         score DOUBLE PRECISION, data TEXT)""",
    """CREATE TABLE IF NOT EXISTS pattern_stats (k TEXT, tf TEXT, trig TEXT, trades INTEGER, wins INTEGER,
         avg_r DOUBLE PRECISION, updated DOUBLE PRECISION, PRIMARY KEY (k, tf, trig))""",
    """CREATE INDEX IF NOT EXISTS trades_mode_exit ON trades (mode, exit_ts)""",
]


class DB:
    def __init__(self, url, sqlite_path):
        self.url = (url or "").strip()
        self.sqlite_path = str(sqlite_path)
        self.kind = None
        self.error = None
        self.q = queue.Queue(maxsize=20000)
        self._lock = threading.Lock()
        self._pool = None
        self._sq = None
        self._last_t = {}  # (k, tf) -> newest stored candle time

    # ------------------------------------------------------------------ setup
    def open(self):
        if self.url:
            try:
                from psycopg_pool import ConnectionPool
                self._pool = ConnectionPool(self.url, min_size=1, max_size=4, timeout=20,
                                            kwargs={"autocommit": True, "connect_timeout": 15}, open=True)
                with self._pool.connection() as c:
                    for s in SCHEMA:
                        c.execute(s)
                self.kind = "postgres"
            except Exception as e:  # unreachable / bad URL -> keep working locally
                self.error = f"Postgres unavailable ({e.__class__.__name__}: {str(e)[:160]}); using local SQLite"
                self._pool = None
        if not self.kind:
            self._sq = sqlite3.connect(self.sqlite_path, check_same_thread=False, isolation_level=None)
            self._sq.execute("PRAGMA journal_mode=WAL")
            for s in SCHEMA:
                self._sq.execute(s.replace("DOUBLE PRECISION", "REAL"))
            self.kind = "sqlite"
        threading.Thread(target=self._writer, daemon=True, name="db-writer").start()
        print(f"[db] {self.kind}" + (f" - {self.error}" if self.error else ""), flush=True)
        return self

    def _sql(self, sql):
        return sql if self.kind == "postgres" else sql.replace("%s", "?")

    # ------------------------------------------------------------------ primitives
    def query(self, sql, params=()):
        sql = self._sql(sql)
        if self.kind == "postgres":
            with self._pool.connection() as c:
                cur = c.execute(sql, params)
                cols = [d.name for d in cur.description] if cur.description else []
                return [dict(zip(cols, r)) for r in cur.fetchall()] if cols else []
        with self._lock:
            cur = self._sq.execute(sql, params)
            cols = [d[0] for d in cur.description] if cur.description else []
            return [dict(zip(cols, r)) for r in cur.fetchall()] if cols else []

    def execute(self, sql, params=(), many=False):
        sql = self._sql(sql)
        if self.kind == "postgres":
            with self._pool.connection() as c:
                if many:
                    with c.cursor() as cur:
                        cur.executemany(sql, params)
                else:
                    c.execute(sql, params)
            return
        with self._lock:
            (self._sq.executemany if many else self._sq.execute)(sql, params)

    def submit(self, sql, params=(), many=False):
        """Fire-and-forget write (ordered)."""
        try:
            self.q.put_nowait((sql, params, many))
        except queue.Full:
            pass

    def _writer(self):
        while True:
            sql, params, many = self.q.get()
            for attempt in range(3):
                try:
                    self.execute(sql, params, many)
                    break
                except Exception as e:
                    if attempt == 2:
                        print("[db] write failed:", str(e)[:200], flush=True)
                    time.sleep(1 + attempt)

    # ------------------------------------------------------------------ helpers
    def get_setting(self, key, default=None):
        try:
            r = self.query("SELECT value FROM settings WHERE key=%s", (key,))
            return json.loads(r[0]["value"]) if r else default
        except Exception:
            return default

    def set_setting(self, key, value):
        self.submit("INSERT INTO settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value=excluded.value",
                    (key, json.dumps(value)))

    def save_wallet(self, w):
        self.submit("""INSERT INTO wallets (mode, cash, start_cash, realized, charges, updated) VALUES (%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (mode) DO UPDATE SET cash=excluded.cash, start_cash=excluded.start_cash,
                       realized=excluded.realized, charges=excluded.charges, updated=excluded.updated""",
                    (w["mode"], w["cash"], w["start_cash"], w["realized"], w["charges"], time.time()))

    def save_bot(self, b):
        self.submit("""INSERT INTO bots (id, mode, k, symbol, state, data, created, updated) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (id) DO UPDATE SET state=excluded.state, data=excluded.data, updated=excluded.updated""",
                    (b["id"], b["mode"], b["k"], b["symbol"], b["state"], json.dumps(b, default=str), b["created"], time.time()))

    def save_trade(self, t):
        self.submit("""INSERT INTO trades (id, bot_id, mode, k, symbol, side, qty, entry_px, exit_px, entry_ts, exit_ts,
                       pnl, charges, reason, trig, data) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (id) DO NOTHING""",
                    (t["id"], t["bot_id"], t["mode"], t["k"], t["symbol"], t["side"], t["qty"], t["entry_px"], t["exit_px"],
                     t["entry_ts"], t["exit_ts"], t["pnl"], t["charges"], t["reason"], t.get("trig", ""), json.dumps(t, default=str)))

    def save_signal(self, sid, k, tf, sig):
        self.submit("INSERT INTO signals (id, ts, k, tf, signal, score, data) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                    (sid, time.time(), k, tf, sig["signal"], sig.get("score", 0), json.dumps(sig, default=str)))

    def save_candles(self, k, tf, bars):
        """Store only bars newer than what we already stored (the forming bar is excluded by the caller)."""
        last = self._last_t.get((k, tf))
        if last is None:
            try:
                r = self.query("SELECT MAX(t) AS m FROM candles WHERE k=%s AND tf=%s", (k, tf))
                last = int(r[0]["m"]) if r and r[0]["m"] is not None else 0
            except Exception:
                last = 0
        new = [(k, tf, int(b[0]), b[1], b[2], b[3], b[4], b[5] or 0) for b in bars if int(b[0]) > last]
        if not new:
            self._last_t[(k, tf)] = last
            return
        self._last_t[(k, tf)] = new[-1][2]
        self.submit("""INSERT INTO candles (k, tf, t, o, h, l, c, v) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (k, tf, t) DO UPDATE SET o=excluded.o, h=excluded.h, l=excluded.l, c=excluded.c, v=excluded.v""",
                    new, many=True)

    def load_candles(self, k, tf, limit=5000):
        try:
            rows = self.query("SELECT t, o, h, l, c, v FROM candles WHERE k=%s AND tf=%s ORDER BY t DESC LIMIT %s", (k, tf, limit))
            return [[int(r["t"]), r["o"], r["h"], r["l"], r["c"], r["v"]] for r in reversed(rows)]
        except Exception:
            return []

    def save_pattern_stats(self, k, tf, stats):
        rows = [(k, tf, trig, s["trades"], s["wins"], s["avg_r"], time.time()) for trig, s in stats.items()]
        if rows:
            self.submit("""INSERT INTO pattern_stats (k, tf, trig, trades, wins, avg_r, updated) VALUES (%s,%s,%s,%s,%s,%s,%s)
                           ON CONFLICT (k, tf, trig) DO UPDATE SET trades=excluded.trades, wins=excluded.wins,
                           avg_r=excluded.avg_r, updated=excluded.updated""", rows, many=True)
