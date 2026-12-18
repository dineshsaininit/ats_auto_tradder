"""
Claude (Anthropic) for the portal, using the official `anthropic` SDK.

  * complete()      - free-form answer; used by the AI Analyst (ai.py registers Claude as a provider)
  * review_trade()  - fast second opinion on an Auto Trader setup, returned as validated JSON

Credentials: ANTHROPIC_API_KEY in .env (never commit it). Model: CLAUDE_MODEL (default claude-opus-5-5).
Speed: CLAUDE_FAST=true (default) uses fast mode on Claude Opus 5.5 - about 2x faster output at 2x the token
price ($8 / $40 per million tokens instead of $4 / $20). If fast mode is rate-limited, the call is retried at
standard speed automatically. Set CLAUDE_FAST=false to always use standard speed.
Refusal fallbacks are enabled: if the model declines a request, the API retries it on a fallback model
inside the same call (server-side, beta "server-side-fallback-2026-07-01").
"""
import json
import os
import threading
import time

import anthropic

MODEL = os.getenv("CLAUDE_MODEL") or "claude-opus-5-5"
# models that accept the server-side `fallbacks: "default"` form
_FALLBACK_OK = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1"}
FAST = (os.getenv("CLAUDE_FAST", "true").strip().lower() in ("1", "true", "yes", "on"))
_FAST_OK = {"claude-opus-5-5"}
_client = None
LAST_SPEED = None
_lock = threading.Lock()


def available():
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _get():
    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(timeout=90.0, max_retries=2)
        return _client


def _create(model, **kw):
    if model in _FALLBACK_OK:
        return _get().beta.messages.create(model=model, betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
    return _get().messages.create(model=model, **kw)


def _call(model, **kw):
    """One request (fast mode when enabled, standard speed if fast is rate-limited)."""
    if FAST and model in _FAST_OK:
        try:
            return _call_once(model, speed="fast", **kw)
        except RuntimeError as e:
            msg = str(e).lower()
            if not ("http 429" in msg or "speed" in msg or "fast" in msg):    # rate limit / no fast-mode access
                raise
            print(f"[claude] fast mode unavailable ({str(e)[:120]}) - using standard speed", flush=True)
    return _call_once(model, **kw)


def _call_once(model, **kw):
    """SDK errors are turned into 'HTTP <code>' messages the rest of the portal already understands."""
    try:
        r = _create(model, **kw)
    except anthropic.AuthenticationError as e:
        raise RuntimeError(f"HTTP 401 Anthropic key rejected: {e.message}") from None
    except anthropic.PermissionDeniedError as e:
        raise RuntimeError(f"HTTP 403 {e.message}") from None
    except anthropic.NotFoundError as e:
        raise RuntimeError(f"HTTP 404 model {model} not available to this key: {e.message}") from None
    except anthropic.RateLimitError as e:
        raise RuntimeError(f"HTTP 429 rate_limited {e.message}") from None
    except anthropic.APIStatusError as e:
        if e.status_code == 402 or "credit" in str(e.message).lower():
            raise RuntimeError(f"HTTP 402 {e.message}") from None
        raise RuntimeError(f"HTTP {e.status_code} {e.message}") from None
    except anthropic.APITimeoutError:
        raise RuntimeError("Claude timed out") from None
    except anthropic.APIConnectionError as e:
        raise RuntimeError(f"cannot reach Anthropic: {e}") from None
    if r.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request")
    if r.stop_reason == "max_tokens":
        raise RuntimeError("Claude's answer was cut off (max_tokens)")
    text = "".join(b.text for b in r.content if b.type == "text")
    global LAST_SPEED
    LAST_SPEED = getattr(r.usage, "speed", None) or "standard"
    return text, r.model


def complete(system, user, effort="medium", max_tokens=16000, model=None):
    """Plain text answer. Returns (text, model_that_answered)."""
    return _call(model or MODEL, max_tokens=max_tokens, system=system, output_config={"effort": effort},
                 messages=[{"role": "user", "content": user}])


# --------------------------------------------------------------------------- Auto Trader review
REVIEW_SYSTEM = """You are a disciplined risk manager reviewing ONE proposed long trade from a rules-based
Indian-market trading bot. You get the bot's signal (pattern, confidence, stop, target, reward:risk), the
trend/momentum filter votes, indicator readings and the last ~30 closed candles. Use ONLY this data - no news,
no invented facts. Approve only when the setup is clean: the pattern fits the candles, the stop sits beyond a
logical level, the target is realistic for recent volatility, and the trend or momentum does not clearly fight
the trade. Otherwise say WAIT (setup not ready) or AVOID (setup is poor or risky). Be brief and concrete,
cite numbers. Never promise profit."""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["BUY", "WAIT", "AVOID"]},
        "confidence": {"type": "integer"},
        "summary": {"type": "string"},
        "reasons": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "better_stop": {"type": ["number", "null"]},
        "better_target": {"type": ["number", "null"]},
    },
    "required": ["verdict", "confidence", "summary", "reasons", "risks", "better_stop", "better_target"],
    "additionalProperties": False,
}


def review_trade(context, effort="low"):
    """Fast second opinion on a setup. `context` is a JSON-able dict. Returns a dict (+ model, seconds)."""
    t0 = time.time()
    text, model = _call(MODEL, max_tokens=4000, system=REVIEW_SYSTEM,
                        output_config={"effort": effort, "format": {"type": "json_schema", "schema": REVIEW_SCHEMA}},
                        messages=[{"role": "user", "content": json.dumps(context, separators=(",", ":"), default=str)}])
    out = json.loads(text)
    out["confidence"] = max(0, min(100, int(out.get("confidence") or 0)))
    out["model"], out["seconds"], out["speed"] = model, round(time.time() - t0, 1), LAST_SPEED
    return out
