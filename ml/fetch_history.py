"""Download long candle history straight from Angel One (data APIs need no static IP).
   python ml/fetch_history.py [tf=1h] [years=3]   ->  data/history_<tf>.pkl  {symbol: [[t,o,h,l,c,v], ...]}
Run on a market-closed day: it logs in once, so the trading server should be idle."""
import json
import os
import pickle
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pyotp
from dotenv import load_dotenv
from SmartApi import SmartConnect

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

INTERVAL = {"1h": ("ONE_HOUR", 180), "15m": ("FIFTEEN_MINUTE", 90), "30m": ("THIRTY_MINUTE", 90), "1D": ("ONE_DAY", 1800)}


def universe():
    import re
    src = (ROOT / "server.py").read_text(encoding="utf-8")
    block = src[src.index('"nifty50": ['):]
    block = block[:block.index("]") + 1]
    return re.findall(r'"([A-Z&\-]+)"', block)[1:]


def tokens(names):
    sm = json.loads((ROOT / "data" / "scrip_master.json").read_text(encoding="utf-8"))
    want = {n + "-EQ": n for n in names}
    return {want[x["symbol"]]: x["token"] for x in sm if x.get("exch_seg") == "NSE" and x.get("symbol") in want}


def main():
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    years = float(sys.argv[2]) if len(sys.argv) > 2 else 3
    interval, chunk = INTERVAL[tf]
    api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"], timeout=30)
    res = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"],
                              pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
    if not res or not res.get("status"):
        raise SystemExit(f"login failed: {res}")
    names = universe()
    tok = tokens(names)
    print(f"{len(tok)} of {len(names)} symbols resolved", flush=True)
    out_path = ROOT / "data" / f"history_{tf}.pkl"
    out = pickle.loads(out_path.read_bytes()) if out_path.exists() else {}
    end = datetime.now()
    start = end - timedelta(days=int(365 * years))
    last = 0.0
    for n, t in tok.items():
        if n in out and len(out[n]) > 100:
            continue
        bars, a = {}, start
        while a < end:
            b = min(a + timedelta(days=chunk), end)
            params = {"exchange": "NSE", "symboltoken": t, "interval": interval,
                      "fromdate": a.strftime("%Y-%m-%d 09:00"), "todate": b.strftime("%Y-%m-%d 15:30")}
            for attempt in range(6):
                wait = 1.5 - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
                try:
                    r = api.getCandleData(params)
                except Exception as e:
                    r = {"status": False, "message": str(e)}
                last = time.time()
                if r and r.get("status"):
                    for ts, o, h, l, c, v in r.get("data") or []:
                        bars[int(datetime.fromisoformat(ts).timestamp())] = [o, h, l, c, v]
                    break
                print(f"  {n} {params['fromdate'][:10]}: {str((r or {}).get('message'))[:80]} (retry {attempt + 1})", flush=True)
                time.sleep(20 * (attempt + 1) if 'rate' in str((r or {}).get('message')).lower() or 'Access' in str((r or {}).get('message')) else 3)
            a = b + timedelta(days=1)
        out[n] = [[k] + bars[k] for k in sorted(bars)]
        out_path.write_bytes(pickle.dumps(out))
        print(f"{n}: {len(out[n])} bars", flush=True)
    print("saved", out_path, sum(len(v) for v in out.values()), "bars")


if __name__ == "__main__":
    main()
