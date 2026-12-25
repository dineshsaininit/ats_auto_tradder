"""Daily NSE history from Yahoo Finance (10 years) -> data/history_1D.pkl"""
import pickle, sys
from pathlib import Path
import yfinance as yf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.fetch_history import universe  # noqa: E402
out = {}
for n in universe():
    d = yf.download(n + ".NS", period="10y", interval="1d", progress=False, auto_adjust=True, multi_level_index=False)
    bars = [[int(ts.timestamp()) + 9 * 3600 + 15 * 60, float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"]),
             float(r["Volume"] or 0)] for ts, r in d.iterrows() if r["Close"] == r["Close"]]
    if len(bars) > 300:
        out[n] = bars
    print(n, len(bars), flush=True)
(ROOT / "data" / "history_1D.pkl").write_bytes(pickle.dumps(out))
print("saved", len(out), sum(len(v) for v in out.values()))
