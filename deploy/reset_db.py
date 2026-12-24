"""Wipe every table (bots, trades, wallet, settings, signals, learned stats, cached candles).
Run ONLY while the server is stopped:  sudo systemctl stop ats && .venv/bin/python deploy/reset_db.py && sudo systemctl start ats
Your Angel One account is not touched."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
TABLES = ("settings", "wallets", "bots", "trades", "signals", "pattern_stats", "candles")
url = os.environ.get("DATABASE_URL", "").strip()
if url:
    import psycopg
    with psycopg.connect(url) as c:
        for t in TABLES:
            c.execute(f"TRUNCATE {t}")
        c.commit()
        left = {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
else:
    import sqlite3
    db = Path(__file__).resolve().parent.parent / "data" / "trader.sqlite3"
    with sqlite3.connect(db) as c:
        for t in TABLES:
            c.execute(f"DELETE FROM {t}")
        left = {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
print("database cleared:", left)
