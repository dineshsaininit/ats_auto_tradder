"""
Market news: polls Indian market RSS feeds, SEBI news and NSE corporate
announcements every minute, tags the stocks each item is about, and asks the
AI (Groq, falling back to Gemini) how each item is likely to affect them.
"""
import concurrent.futures as cf
import hashlib
import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

import requests

IST = timezone(timedelta(hours=5, minutes=30))
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AasiomPortal/1.0"}
FEEDS = [
    # id, source label, category, url
    ("et_mkts", "Economic Times", "markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("et_stocks", "Economic Times", "stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("bs", "Business Standard", "markets", "https://www.business-standard.com/rss/markets-106.rss"),
    ("mint", "Livemint", "markets", "https://www.livemint.com/rss/markets"),
    ("sebi", "SEBI", "sebi", "https://news.google.com/rss/search?q=SEBI+when:7d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("sebi_circ", "SEBI", "sebi", "https://news.google.com/rss/search?q=SEBI+circular+OR+order+OR+penalty+when:14d&hl=en-IN&gl=IN&ceid=IN:en"),
    ("nse", "NSE Announcement", "corporate", "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"),
]
# NSE posts hundreds of routine filings; keep the ones that can move a stock
NSE_SKIP = re.compile(r"newspaper|trading window|loss of share|duplicate share|certificate under reg|"
                      r"compliance certificate|closure of trading|record date|book closure|esop|esos|"
                      r"change in address|change in rta|intimation of .*call|statement of investor complaints|"
                      r"reg\.? ?74|regulation 74|74\(5\)", re.I)
ALIASES = {
    "reliance": "RELIANCE", "infosys": "INFY", "hdfc bank": "HDFCBANK", "icici bank": "ICICIBANK", "state bank": "SBIN",
    "sbi": "SBIN", "tata motors": "TATAMOTORS", "airtel": "BHARTIARTL", "bharti": "BHARTIARTL", "kotak": "KOTAKBANK",
    "axis bank": "AXISBANK", "larsen": "LT", "l&t": "LT", "maruti": "MARUTI", "bajaj finance": "BAJFINANCE",
    "bajaj finserv": "BAJAJFINSV", "hul": "HINDUNILVR", "hindustan unilever": "HINDUNILVR", "tata steel": "TATASTEEL",
    "sun pharma": "SUNPHARMA", "asian paints": "ASIANPAINT", "adani ports": "ADANIPORTS", "adani enterprises": "ADANIENT",
    "power grid": "POWERGRID", "ntpc": "NTPC", "ongc": "ONGC", "coal india": "COALINDIA", "hcl tech": "HCLTECH",
    "tech mahindra": "TECHM", "mahindra & mahindra": "M&M", "m&m": "M&M", "ultratech": "ULTRACEMCO", "titan": "TITAN",
    "nestle": "NESTLEIND", "zomato": "ETERNAL", "eternal": "ETERNAL", "paytm": "PAYTM", "nykaa": "NYKAA",
    "jio financial": "JIOFIN", "indusind": "INDUSINDBK", "bank of baroda": "BANKBARODA", "pnb": "PNB", "dr reddy": "DRREDDY",
    "cipla": "CIPLA", "hero motocorp": "HEROMOTOCO", "eicher": "EICHERMOT", "bpcl": "BPCL", "ioc": "IOC", "gail": "GAIL",
    "vedanta": "VEDL", "hindalco": "HINDALCO", "jsw steel": "JSWSTEEL", "grasim": "GRASIM", "britannia": "BRITANNIA",
    "wipro": "WIPRO", "tcs": "TCS", "itc": "ITC", "hdfc life": "HDFCLIFE", "sbi life": "SBILIFE", "lic": "LICI",
    "irctc": "IRCTC", "hal": "HAL", "bel": "BEL", "dmart": "DMART", "avenue supermarts": "DMART", "trent": "TRENT",
}
INDEX_WORDS = {"nifty": "NIFTY", "sensex": "SENSEX", "bank nifty": "BANKNIFTY", "banknifty": "BANKNIFTY", "fin nifty": "FINNIFTY"}
STOP = {"IT", "ONE", "ALL", "NEW", "ACC", "ARE", "CAN", "FOR", "AND", "THE", "GOLD", "IDEA", "NAM", "BSE", "NSE", "SEBI", "RBI",
        "IPO", "FII", "DII", "GDP", "CEO", "USA", "OIL", "INDIA", "BANK", "CDSL"}


def _text(el, tag):
    x = el.find(tag)
    return (x.text or "").strip() if x is not None and x.text else ""


def _clean(s, n=320):
    s = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:n] + ("…" if len(s) > n else "")


def _when(s):
    s = (s or "").strip()
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
        return (d if d.tzinfo else d.replace(tzinfo=IST)).timestamp()
    except Exception:
        pass
    for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S"):
        try:
            d = datetime.strptime(s, fmt)
            return (d if d.tzinfo else d.replace(tzinfo=IST)).timestamp()
        except Exception:
            continue
    return None


def fetch_feed(fid, source, cat, url):
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for it in root.iter("item"):
        title = _clean(_text(it, "title"), 300)
        link = _text(it, "link")
        if not title or not link:
            continue
        src = source
        if fid.startswith("sebi"):            # Google News: "Headline - Publisher"
            s_el = it.find("source")
            pub = (s_el.text or "").strip() if s_el is not None and s_el.text else ""
            if pub and title.endswith(" - " + pub):
                title = title[: -len(pub) - 3]
            src = f"SEBI · {pub}" if pub else "SEBI"
            if "sebi" not in title.lower():
                continue
        desc = _clean(_text(it, "description"))
        item = {"id": hashlib.md5(link.encode()).hexdigest()[:12], "title": title, "link": link,
                "ts": _when(_text(it, "pubDate")) or time.time(), "source": src, "cat": cat, "summary": desc}
        if fid == "nse":
            m = re.search(r"/([A-Z0-9&\-]+)_\d{8}", link)  # e.g. /corporate/INFY_16112026...pdf
            subj = desc.split("SUBJECT:")[-1].strip() if "SUBJECT:" in desc else desc
            if NSE_SKIP.search(subj) or NSE_SKIP.search(desc):
                continue
            item["title"] = f"{title}: {subj}"
            item["summary"] = desc.split("|SUBJECT:")[0].strip()
            item["nse_symbol"] = m.group(1) if m else None
        out.append(item)
    return out


class NewsHub:
    def __init__(self, data_dir, fno_names=lambda: set(), known=lambda: set(), on_new=lambda items: None, on_ai=lambda items: None):
        self.items = {}            # id -> item
        self.ai_cache_file = data_dir / "news_ai.json"
        try:
            self.ai = json.loads(self.ai_cache_file.read_text(encoding="utf-8"))
        except Exception:
            self.ai = {}
        self.fno_names, self.known, self.on_new, self.on_ai = fno_names, known, on_new, on_ai
        self.status = {"feeds": {}, "last": None, "ai": "idle"}
        self._sym_re = None

    # ---------------------------------------------------------------- tagging
    def _symbols_re(self):
        names = {n for n in self.fno_names() if len(n) >= 3 and n.isalnum() and n not in STOP}
        if not names:
            return None
        if self._sym_re is None or self._sym_re[0] != len(names):
            self._sym_re = (len(names), re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b"))
        return self._sym_re[1]

    def tag(self, item):
        text = item["title"] + " " + item.get("summary", "")
        low = text.lower()
        syms = set()
        if item.get("cat") == "corporate":
            item["symbols"] = [item["nse_symbol"]] if item.get("nse_symbol") else []
            item["indices"] = []
            return
        for k, v in ALIASES.items():
            if re.search(r"\b" + re.escape(k) + r"\b", low):
                syms.add(v)
        rx = self._symbols_re()
        if rx:
            syms.update(rx.findall(item["title"].upper()))   # symbol-like words in the headline only (fewer false hits)
        idx = {v for k, v in INDEX_WORDS.items() if k in low}
        item["symbols"] = sorted(syms)[:8]
        item["indices"] = sorted(idx)

    # ---------------------------------------------------------------- polling
    def poll(self):
        fresh = []
        with cf.ThreadPoolExecutor(len(FEEDS)) as ex:
            futs = {ex.submit(fetch_feed, *f): f for f in FEEDS}
            for fu in cf.as_completed(futs):
                fid = futs[fu][0]
                try:
                    got = fu.result()
                    self.status["feeds"][fid] = {"ok": True, "n": len(got)}
                except Exception as e:
                    self.status["feeds"][fid] = {"ok": False, "error": str(e)[:120]}
                    continue
                for it in got:
                    if it["id"] in self.items:
                        continue
                    self.tag(it)
                    if it["id"] in self.ai:
                        it["ai"] = self.ai[it["id"]]
                    self.items[it["id"]] = it
                    fresh.append(it)
        # keep the newest 600
        if len(self.items) > 600:
            for it in sorted(self.items.values(), key=lambda x: x["ts"])[: len(self.items) - 600]:
                self.items.pop(it["id"], None)
        self.status["last"] = time.time()
        fresh.sort(key=lambda x: -x["ts"])
        return fresh

    def latest(self, limit=300):
        return sorted(self.items.values(), key=lambda x: -x["ts"])[:limit]

    # ---------------------------------------------------------------- AI impact
    PROMPT = """You are an Indian stock-market news analyst. For EACH news item below, judge the likely
short-term price impact on the Indian stocks/indices it concerns. Reply with ONE JSON object:
{"items":[{"id":"<id>","sentiment":"positive"|"negative"|"neutral","impact":"high"|"medium"|"low",
"stocks":["<NSE symbols directly affected, e.g. RELIANCE, HDFCBANK; [] if none>"],
"sectors":["<sector names>"],"why":"<max 18 words: how and why it moves the stock/market>"}]}
Rules: use real NSE trading symbols; SEBI rules affecting brokers/AMCs/exchanges -> name listed ones
(e.g. ANGELONE, CDSL, BSE, MCX, CAMS, KFINTECH) when relevant; routine filings -> neutral/low.
Items:
"""

    def _ask(self, batch):
        lines = "\n".join(json.dumps({"id": it["id"], "source": it["source"], "title": it["title"],
                                      "summary": it.get("summary", "")[:200]}, ensure_ascii=False) for it in batch)
        prompt = self.PROMPT + lines
        gk, gm = os.getenv("GROQ_API_KEY"), os.getenv("GOOGLE_API_KEY")
        errs = []
        if gk:
            try:
                r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {gk}"},
                                  json={"model": os.getenv("NEWS_GROQ_MODEL", "openai/gpt-oss-20b"), "temperature": 0.1,
                                        "response_format": {"type": "json_object"}, "max_tokens": 6000,
                                        "messages": [{"role": "user", "content": prompt}]}, timeout=60)
                if r.status_code == 200:
                    return json.loads(r.json()["choices"][0]["message"]["content"])
                errs.append(f"groq {r.status_code}")
            except Exception as e:
                errs.append(f"groq {e}")
        if gm:
            try:
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{os.getenv('NEWS_GEMINI_MODEL', 'gemini-2.5-flash')}:generateContent",
                                  params={"key": gm}, timeout=90,
                                  json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json",
                                                             "maxOutputTokens": 8000, "thinkingConfig": {"thinkingBudget": 0}}})
                if r.status_code == 200:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    return json.loads("".join(p.get("text", "") for p in parts))
                errs.append(f"gemini {r.status_code}")
            except Exception as e:
                errs.append(f"gemini {e}")
        raise RuntimeError("; ".join(errs) or "no AI key configured")

    def _valid(self, it, stocks):
        known = self.known()
        out = [s for s in it.get("symbols", []) if not known or s in known]
        for s in stocks or []:
            s = str(s).upper().replace("NSE:", "").replace(".NS", "").strip()
            if s and s not in out and (not known or s in known):
                out.append(s)
        return out[:8]

    def enrich(self, max_items=120, batch_size=20):
        todo = sorted((it for it in self.latest(400) if "ai" not in it), key=lambda x: (x["cat"] == "corporate", -x["ts"]))[:max_items]
        done = []
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            self.status["ai"] = f"analysing {i + len(batch)}/{len(todo)}"
            try:
                res = self._ask(batch)
            except Exception as e:
                self.status["ai"] = f"error: {str(e)[:120]}"
                break
            got = []
            for r in res.get("items", []):
                it = self.items.get(str(r.get("id")))
                if not it:
                    continue
                sent = str(r.get("sentiment", "neutral")).lower()
                imp = str(r.get("impact", "low")).lower()
                a = {"sentiment": sent if sent in ("positive", "negative", "neutral") else "neutral",
                     "impact": imp if imp in ("high", "medium", "low") else "low",
                     "stocks": self._valid(it, r.get("stocks")),
                     "sectors": [str(s) for s in (r.get("sectors") or [])][:4], "why": str(r.get("why", ""))[:200]}
                it["ai"] = self.ai[it["id"]] = a
                got.append({"id": it["id"], "ai": a})
            done += got
            if got:
                self.on_ai(got)
            time.sleep(2)              # stay inside free-tier rate limits
        else:
            self.status["ai"] = "up to date"
        if done:
            if len(self.ai) > 3000:
                self.ai = dict(list(self.ai.items())[-2000:])
            try:
                self.ai_cache_file.write_text(json.dumps(self.ai), encoding="utf-8")
            except Exception:
                pass
        return done

    def run_forever(self, every=60):
        while True:
            try:
                fresh = self.poll()
                if fresh:
                    self.on_new(fresh)
                self.enrich()
            except Exception as e:
                print("[news] error:", e, flush=True)
            time.sleep(every)
