"""One call() for the three providers (Anthropic, Gemini, Groq).

effort=None  -> "standard" run: reasoning/thinking turned off where the model
               allows it (used for the zs / fs / cot prompting comparison).
effort="low" / "high" -> reasoning run at that effort level (RQ2: low vs high).

Returns a dict: text, input_tokens, output_tokens, thinking_tokens,
stop_reason, error.
"""
import os
import threading
import random
import time
from functools import lru_cache

from dotenv import load_dotenv

from data import ROOT

load_dotenv(ROOT / ".env")

MAX_TOKENS_STANDARD = 1024   # enough for a label or a CoT paragraph
MAX_TOKENS_REASONING = 16000


# ---------------------------------------------------------------- clients
# lru_cache alone is not thread-safe on first use: parallel workers could each
# build a client, and the discarded ones get closed while still in use.
_LOCK = threading.Lock()


def _once(f):
    f = lru_cache(f)
    def wrapper():
        with _LOCK:
            return f()
    return wrapper


@_once
def _anthropic():
    import anthropic
    return anthropic.Anthropic(max_retries=6)


@_once
def _gemini():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                        http_options=types.HttpOptions(timeout=120_000))  # ms


@_once
def _groq():
    from groq import Groq
    return Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=6)


# ---------------------------------------------------------------- providers
def _call_anthropic(model, prompt, effort):
    import anthropic
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}])
    if effort is None:
        kw.update(max_tokens=MAX_TOKENS_STANDARD, thinking={"type": "disabled"})
    else:
        kw.update(max_tokens=MAX_TOKENS_REASONING, thinking={"type": "adaptive"},
                  output_config={"effort": effort})
    r = _anthropic().messages.create(**kw)
    text = "".join(b.text for b in r.content if b.type == "text")
    return dict(text=text, input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens,
                thinking_tokens=None, stop_reason=r.stop_reason)


def _call_gemini(model, prompt, effort):
    from google.genai import types
    if effort is None:
        think = types.ThinkingConfig(thinking_budget=0)   # off, where the model allows it
        max_out = MAX_TOKENS_STANDARD
    else:
        think = types.ThinkingConfig(thinking_level=effort)
        max_out = MAX_TOKENS_REASONING
    cfg = types.GenerateContentConfig(temperature=0, max_output_tokens=max_out, thinking_config=think)
    r = _gemini().models.generate_content(model=model, contents=prompt, config=cfg)
    u = r.usage_metadata
    reason = r.candidates[0].finish_reason if r.candidates else None
    return dict(text=r.text or "", input_tokens=u.prompt_token_count, output_tokens=u.candidates_token_count,
                thinking_tokens=u.thoughts_token_count, stop_reason=str(reason))


def _call_groq(model, prompt, effort):
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=0)
    if effort is None:
        kw["max_completion_tokens"] = MAX_TOKENS_STANDARD
    else:
        kw.update(max_completion_tokens=MAX_TOKENS_REASONING, reasoning_effort=effort)
    r = _groq().chat.completions.create(**kw)
    c = r.choices[0]
    return dict(text=c.message.content or "", input_tokens=r.usage.prompt_tokens,
                output_tokens=r.usage.completion_tokens, thinking_tokens=None,
                stop_reason=c.finish_reason)


PROVIDERS = {"anthropic": _call_anthropic, "gemini": _call_gemini, "groq": _call_groq}


def _retryable(e: Exception) -> bool:
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    if isinstance(code, int):
        return code == 429 or code >= 500
    name = type(e).__name__
    return any(s in name for s in ("RateLimit", "Timeout", "Connection", "Overloaded", "ServerError"))


def call(provider: str, model: str, prompt: str, effort: str | None = None, tries: int = 8) -> dict:
    fn = PROVIDERS[provider]
    for attempt in range(tries):
        try:
            out = fn(model, prompt, effort)
            out["error"] = None
            return out
        except Exception as e:  # noqa: BLE001 - record any failure, keep the run going
            if attempt < tries - 1 and _retryable(e):
                time.sleep(min(60, 2 ** attempt) + random.random())
                continue
            return dict(text=None, input_tokens=None, output_tokens=None, thinking_tokens=None,
                        stop_reason=None, error=f"{type(e).__name__}: {e}"[:500])
