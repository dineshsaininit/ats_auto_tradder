"""Hourly NSE history from Yahoo Finance (about 2-3 years for 1h), no broker login or rate limit.
   python ml/fetch_yahoo.py  ->  data/history_1h.pkl  {symbol: [[t,o,h,l,c,v], ...]}"""
import pickle
import sys
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.fetch_history import universe  # noqa: E402


def main():
    out = {}
    for n in universe():
        try:
            d = yf.download(n + ".NS", period="730d", interval="1h", progress=False, auto_adjust=False, multi_level_index=False)
        except Exception as e:
            print(n, "failed", e, flush=True)
            continue
        bars = []
        for ts, r in d.iterrows():
            o, h, l, c, v = (float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"]), float(r["Volume"] or 0))
            if c != c or o != o:      # NaN rows
                continue
            bars.append([int(ts.timestamp()), o, h, l, c, v])
        if len(bars) > 300:
            out[n] = bars
        print(f"{n}: {len(bars)} bars", flush=True)
    (ROOT / "data" / "history_1h.pkl").write_bytes(pickle.dumps(out))
    print("saved", len(out), "stocks", sum(len(v) for v in out.values()), "bars")


if __name__ == "__main__":
    main()
