"""
AI Analyst: turns the live market snapshot into a prompt, asks several LLM
providers in parallel, and merges their answers into a consensus.

Providers (keys read from .env):
  gemini  -> GOOGLE_API_KEY
  groq    -> GROQ_API_KEY
  claude  -> ANTHROPIC_API_KEY  (calls go through claude_ai.py, the official Anthropic SDK)

Model names can be overridden in .env: GEMINI_MODEL, GROQ_MODEL.
This is decision support, not financial advice. Nothing here places orders.
"""
import json
import math
import os
import re
import statistics
import time

import requests

import claude_ai  # noqa: E402

PROVIDERS = {
    "claude": {"label": "Anthropic Claude", "env": "ANTHROPIC_API_KEY", "models": [claude_ai.MODEL]},
    "gemini": {"label": "Google Gemini", "env": "GOOGLE_API_KEY",
               "models": [os.getenv("GEMINI_MODEL") or "gemini-3.5-flash", "gemini-2.5-flash", "gemini-flash-latest"]},
    "groq": {"label": "Groq", "env": "GROQ_API_KEY", "url": "https://api.groq.com/openai/v1/chat/completions",
             "models": [os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]},
}
TIMEOUT = 90
R = 0.065


def available():
    return [{"id": k, "label": v["label"], "model": v["models"][0]} for k, v in PROVIDERS.items() if os.getenv(v["env"])]


# --------------------------------------------------------------------------- option maths
def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _b76(F, K, T, v, call):
    sq = v * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v * T) / sq
    d2 = d1 - sq
    df = math.exp(-R * T)
    return df * (F * _ncdf(d1) - K * _ncdf(d2)) if call else df * (K * _ncdf(-d2) - F * _ncdf(-d1))


def implied_vol(P, F, K, T, call):
    if not (P and F and T > 0):
        return None
    intr = math.exp(-R * T) * max(0.0, F - K if call else K - F)
    if P <= intr:
        return None
    lo, hi = 0.005, 4.0
    if _b76(F, K, T, hi, call) < P:
        return None
    for _ in range(40):
        m = (lo + hi) / 2
        if _b76(F, K, T, m, call) > P:
            hi = m
        else:
            lo = m
    return (lo + hi) / 2


# --------------------------------------------------------------------------- snapshot
def _r(v, n=2):
    return None if v is None else round(v, n)


def _chg(t):
    return _r((t["ltp"] - t["c"]) / t["c"] * 100) if t and t.get("c") else None


def build_snapshot(name, u, expiry, ticks, history, index_keys, watch, width=12):
    """Compact, model-friendly JSON of everything the portal knows about `name`."""
    from datetime import datetime, timezone, timedelta
    ist = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(ist)
    exp_dt = datetime.fromisoformat(expiry).replace(hour=15, minute=30, tzinfo=ist)
    T = max((exp_dt - now).total_seconds(), 60) / (365 * 86400)
    market_open = now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) <= (15, 30)

    spot_k = f'{u["spot"]["exch"]}:{u["spot"]["token"]}' if u.get("spot") else None
    sp = ticks.get(spot_k) or {}
    futs = u.get("futs", [])
    fut = next((f for f in futs if f["expiry"] >= expiry), futs[-1] if futs else None)
    fk = f'{fut["exch"]}:{fut["token"]}' if fut else None
    ft = ticks.get(fk) or {}
    S = sp.get("ltp") or ft.get("ltp")
    F = ft["ltp"] if fut and fut["expiry"] == expiry and ft.get("ltp") else (S * math.exp(R * T) if S else None)

    rows = [u["opts"][expiry][k] for k in sorted(u["opts"][expiry])]
    ai = min(range(len(rows)), key=lambda i: abs(rows[i]["s"] - S)) if S and rows else len(rows) // 2
    win = rows[max(0, ai - width): ai + width + 1]

    chain, ce_oi, pe_oi, ce_vol, pe_vol = [], 0, 0, 0, 0
    missing = 0
    for r in win:
        row = {"strike": r["s"]}
        for side in ("ce", "pe"):
            o = r.get(side)
            t = ticks.get(f'{o["exch"]}:{o["token"]}') if o else None
            if not t:
                missing += 1
                continue
            iv = implied_vol(t.get("ltp"), F, r["s"], T, side == "ce") if F else None
            row[side] = {"ltp": t.get("ltp"), "chg_pct": _chg(t), "oi": t.get("oi"), "vol": t.get("vol"),
                         "iv_pct": _r(iv * 100, 1) if iv else None,
                         "bid": (t.get("bids") or [[None]])[0][0], "ask": (t.get("asks") or [[None]])[0][0]}
            if t.get("oi0") is not None and t.get("oi") is not None:
                row[side]["oi_chg_session"] = t["oi"] - t["oi0"]
            if side == "ce":
                ce_oi += t.get("oi") or 0; ce_vol += t.get("vol") or 0
            else:
                pe_oi += t.get("oi") or 0; pe_vol += t.get("vol") or 0
        chain.append(row)

    def top(side, n=3):
        xs = [(r[side]["oi"], r["strike"]) for r in chain if side in r and r[side].get("oi")]
        return [s for _, s in sorted(xs, reverse=True)[:n]]

    # max pain over the window
    mp, best = None, float("inf")
    for K in (r["strike"] for r in chain):
        pay = sum((r.get("ce", {}).get("oi") or 0) * max(0, K - r["strike"]) +
                  (r.get("pe", {}).get("oi") or 0) * max(0, r["strike"] - K) for r in chain)
        if pay < best:
            best, mp = pay, K

    atm = chain[min(len(chain) - 1, ai - max(0, ai - width))] if chain else {}
    straddle = (atm.get("ce", {}).get("ltp") or 0) + (atm.get("pe", {}).get("ltp") or 0) if atm else None
    otm_put_iv = [r["pe"]["iv_pct"] for r in chain if r["strike"] < (S or 0) and r.get("pe", {}).get("iv_pct")]
    otm_call_iv = [r["ce"]["iv_pct"] for r in chain if r["strike"] > (S or 0) and r.get("ce", {}).get("iv_pct")]

    def trend(k):
        h = history.get(k)
        if not h:
            return None
        last_ts, last = h[-1]
        out = {}
        for mins in (5, 15, 30, 60):
            cut = last_ts - mins * 60000
            past = next((p for ts, p in h if ts >= cut), None)
            if past and h[0][0] <= cut:
                out[f"{mins}m_pct"] = _r((last - past) / past * 100, 3)
        prices = [p for _, p in h]
        out["session_ticks"] = len(h)
        out["session_high"], out["session_low"] = max(prices), min(prices)
        return out

    snap = {
        "time_ist": now.strftime("%Y-%m-%d %H:%M:%S"),
        "market_open": market_open,
        "underlying": name,
        "expiry": expiry,
        "days_to_expiry": round(T * 365, 2),
        "lot_size": u.get("lot"),
        "spot": {"ltp": sp.get("ltp"), "chg_pct": _chg(sp), "open": sp.get("o"), "high": sp.get("h"),
                 "low": sp.get("l"), "prev_close": sp.get("c"), "trend": trend(spot_k)},
        "future": ({"symbol": fut["symbol"], "expiry": fut["expiry"], "ltp": ft.get("ltp"), "chg_pct": _chg(ft),
                    "basis": _r(ft["ltp"] - S) if ft.get("ltp") and S else None, "vwap": ft.get("atp"),
                    "oi": ft.get("oi"), "volume": ft.get("vol"),
                    "oi_chg_session": (ft["oi"] - ft["oi0"]) if ft.get("oi0") is not None and ft.get("oi") is not None else None}
                   if fut else None),
        "chain_summary": {
            "atm_strike": atm.get("strike"),
            "pcr_oi": _r(pe_oi / ce_oi) if ce_oi else None,
            "pcr_volume": _r(pe_vol / ce_vol) if ce_vol else None,
            "total_call_oi": ce_oi, "total_put_oi": pe_oi,
            "max_pain": mp,
            "highest_call_oi_strikes": top("ce"),
            "highest_put_oi_strikes": top("pe"),
            "atm_straddle": _r(straddle),
            "expected_move_pct_by_expiry": _r(straddle / S * 100) if straddle and S else None,
            "atm_iv_pct": atm.get("ce", {}).get("iv_pct") or atm.get("pe", {}).get("iv_pct"),
            "iv_skew_put_minus_call": _r(statistics.mean(otm_put_iv) - statistics.mean(otm_call_iv), 1)
            if otm_put_iv and otm_call_iv else None,
            "strikes_shown": len(chain), "quotes_missing": missing,
        },
        "option_chain": chain,
        "indices": {lbl: {"ltp": (ticks.get(k) or {}).get("ltp"), "chg_pct": _chg(ticks.get(k))}
                    for k, lbl in index_keys if ticks.get(k)},
        "watchlist_movers": sorted(
            [{"symbol": w["symbol"].replace("-EQ", ""), "chg_pct": _chg(ticks.get(f'{w["exch"]}:{w["token"]}'))}
             for w in watch if ticks.get(f'{w["exch"]}:{w["token"]}') and not str(w["token"]).startswith("999")],
            key=lambda x: -(x["chg_pct"] or 0)),
        "notes": ("OI change fields are since the portal started today (Angel's feed does not send day OI change). "
                  "IV is Black-76 at 6.5% rate. Trend fields are from live ticks received this session."),
    }
    return snap


# --------------------------------------------------------------------------- prompt
SYSTEM = """You are a senior Indian equity-derivatives (NSE/BSE F&O) analyst.
You receive a live JSON snapshot from a trading terminal: spot, futures, option chain (OI, volume, IV,
bid/ask), PCR, max pain, index breadth and short-term trend. Analyse ONLY this data — do not invent prices,
news or events. Reason about: OI walls (support = high put OI, resistance = high call OI), PCR and its level,
futures basis/premium and VWAP, IV level and skew, expected move from the ATM straddle, days to expiry
(theta), and trend/breadth. If data is thin (market closed, quotes missing) lower your confidence.

Reply with ONE JSON object and nothing else, exactly this shape:
{
 "bias": "BULLISH" | "BEARISH" | "NEUTRAL" | "VOLATILE",
 "confidence": <integer 0-100>,
 "summary": "<2-3 sentences, cite the numbers that matter>",
 "support": [<strike>, ...], "resistance": [<strike>, ...],
 "expected_range": {"low": <number>, "high": <number>},
 "signals": ["<short evidence bullet with numbers>", ...],
 "trade": {
   "strategy": "<name, e.g. Bull Put Spread / Long Call / Iron Condor / No trade>",
   "legs": [{"action": "BUY"|"SELL", "type": "CE"|"PE"|"FUT", "strike": <number or null>, "price": <number or null>, "lots": <int>}],
   "entry": "<condition>", "stop_loss": "<level/rule>", "target": "<level/rule>",
   "max_risk": "<rupees per lot or 'unlimited'>", "rationale": "<1-2 sentences>"
 },
 "alternative": "<what to do if the view is wrong>",
 "risks": ["<risk>", ...],
 "horizon": "<intraday | 1-3 days | till expiry>"
}
Use strikes that exist in the chain. Respect the user's risk profile: conservative = defined-risk spreads or no trade;
aggressive may use naked options/futures. Never promise profit."""


def user_prompt(snap, risk, horizon, question):
    q = f"\nUser question: {question.strip()}" if question and question.strip() else ""
    return (f"Risk profile: {risk}. Preferred horizon: {horizon}.{q}\n"
            f"Live snapshot:\n{json.dumps(snap, separators=(',', ':'))}")


# --------------------------------------------------------------------------- providers
def _extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model did not return JSON")
    return json.loads(text[start:end + 1])


def _openai_style(p, key, model, system, user):
    body = {"model": model, "temperature": 0.2, "max_tokens": 2500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"}}
    r = requests.post(p["url"], headers={"Authorization": f"Bearer {key}"}, json=body, timeout=TIMEOUT)
    if r.status_code == 400 and "response_format" in r.text:  # some routed models reject JSON mode
        body.pop("response_format")
        r = requests.post(p["url"], headers={"Authorization": f"Bearer {key}"}, json=body, timeout=TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def _gemini(p, key, model, system, user):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json", "maxOutputTokens": 8000,
                                 # keep "thinking" short so answers come back fast and the JSON isn't cut off
                                 "thinkingConfig": ({"thinkingLevel": "low"} if re.match(r"gemini-[3-9]", model)
                                                    else {"thinkingBudget": 1024})}}
    r = requests.post(url, params={"key": key}, json=body, timeout=TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    cand = r.json().get("candidates") or [{}]
    return "".join(part.get("text", "") for part in cand[0].get("content", {}).get("parts", []))


def _claude(p, key, model, system, user):
    return claude_ai.complete(system, user, effort="medium", model=model)[0]


def ask(provider, snap, risk="moderate", horizon="intraday", question=""):
    p = PROVIDERS[provider]
    key = os.getenv(p["env"])
    if not key:
        return {"provider": provider, "label": p["label"], "error": f"{p['env']} not set in .env"}
    user = user_prompt(snap, risk, horizon, question)
    last_err = None
    for model in dict.fromkeys(p["models"]):          # try preferred model, then fallbacks
        t0 = time.time()
        try:
            fn = _gemini if provider == "gemini" else _claude if provider == "claude" else _openai_style
            text = fn(p, key, model, SYSTEM, user)
            out = _extract_json(text)
            return {"provider": provider, "label": p["label"], "model": model,
                    "seconds": round(time.time() - t0, 1), "result": normalize(out)}
        except Exception as e:
            last_err = f"{model}: {e}"
            if account_problem(str(e)):  # same account for every model: no point trying fallbacks
                break
    return {"provider": provider, "label": p["label"], "error": friendly(provider, last_err)}


def account_problem(err):
    return any(s in err for s in ("HTTP 401", "HTTP 402", "HTTP 403")) or ("HTTP 429" in err and "rate_limited" in err)


def friendly(provider, err):
    err = err or "failed"
    if "HTTP 401" in err or "HTTP 403" in err:
        return f"API key rejected — check the key in .env. ({err[:160]})"
    if "HTTP 402" in err:
        return f"Account out of credits. ({err[:160]})"
    if "HTTP 429" in err:
        return f"Rate limit hit — wait a minute and retry. ({err[:160]})"
    if "HTTP 503" in err:
        return f"Model overloaded on the provider's side — retry shortly. ({err[:160]})"
    if "timed out" in err.lower():
        return f"No answer within {TIMEOUT}s — provider is slow right now."
    return err[:400]


def normalize(o):
    bias = str(o.get("bias", "NEUTRAL")).upper()
    o["bias"] = bias if bias in ("BULLISH", "BEARISH", "NEUTRAL", "VOLATILE") else "NEUTRAL"
    try:
        o["confidence"] = max(0, min(100, int(float(o.get("confidence", 0)))))
    except Exception:
        o["confidence"] = 0
    for k in ("support", "resistance", "signals", "risks"):
        v = o.get(k)
        o[k] = v if isinstance(v, list) else ([] if v is None else [v])
    o["support"] = [x for x in (_num(v) for v in o["support"]) if x is not None]
    o["resistance"] = [x for x in (_num(v) for v in o["resistance"]) if x is not None]
    if not isinstance(o.get("trade"), dict):
        o["trade"] = {"strategy": str(o.get("trade") or "No trade"), "legs": []}
    return o


def _num(v):
    try:
        return float(str(v).replace(",", ""))
    except Exception:
        return None


# --------------------------------------------------------------------------- consensus
def consensus(results):
    ok = [r["result"] for r in results if r.get("result")]
    if not ok:
        return None
    score = {"BULLISH": 0.0, "BEARISH": 0.0, "NEUTRAL": 0.0, "VOLATILE": 0.0}
    for o in ok:
        score[o["bias"]] += max(o["confidence"], 1)
    bias = max(score, key=score.get)
    agree = sum(1 for o in ok if o["bias"] == bias)
    conf = round(statistics.mean(o["confidence"] for o in ok if o["bias"] == bias) * agree / len(ok))

    def med(key, pick):
        xs = [pick(o[key]) for o in ok if o.get(key)]
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 2) if xs else None

    lows = [_num((o.get("expected_range") or {}).get("low")) for o in ok]
    highs = [_num((o.get("expected_range") or {}).get("high")) for o in ok]
    strategies = [o["trade"].get("strategy") for o in ok if o["bias"] == bias and o["trade"].get("strategy")]
    return {
        "bias": bias, "confidence": conf, "agreement": f"{agree}/{len(ok)}",
        "votes": {k: sum(1 for o in ok if o["bias"] == k) for k in score},
        "support": med("support", lambda v: max(v) if v else None),
        "resistance": med("resistance", lambda v: min(v) if v else None),
        "range_low": round(statistics.median([x for x in lows if x]), 2) if any(lows) else None,
        "range_high": round(statistics.median([x for x in highs if x]), 2) if any(highs) else None,
        "strategies": strategies,
    }
