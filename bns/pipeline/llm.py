"""LLM backends.

One interface, two servers:
  * Ollama (local Mac): native /api/chat with a JSON-schema `format` for structured output.
  * vLLM / any OpenAI-compatible server (GPU later): /v1/chat/completions with a
    json_schema response format. vLLM's automatic prefix caching applies because every
    specialist prompt starts with the byte-identical shared case prefix.

Switching from the Mac to a GPU is configuration only:
    BNS_BACKEND=ollama  BNS_MODEL=medgemma:4b         BNS_BASE_URL=http://localhost:11434
    BNS_BACKEND=openai  BNS_MODEL=google/medgemma-27b-text-it  BNS_BASE_URL=http://gpu:8000
"""

from __future__ import annotations

import json
import os
import re
import time

import httpx

DEFAULTS = {
    "ollama": {"base_url": "http://localhost:11434", "model": "medgemma:4b"},
    "openai": {"base_url": "http://localhost:8000", "model": "google/medgemma-27b-text-it"},
}


class LLMError(RuntimeError):
    pass


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group())
        raise


class Client:
    def __init__(self, backend: str | None = None, model: str | None = None, base_url: str | None = None,
                 timeout: float = 600.0, num_ctx: int = 8192):
        self.backend = backend or os.environ.get("BNS_BACKEND", "ollama")
        d = DEFAULTS[self.backend]
        self.model = model or os.environ.get("BNS_MODEL", d["model"])
        self.base_url = (base_url or os.environ.get("BNS_BASE_URL", d["base_url"])).rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.calls: list[dict] = []

    # ------------------------------------------------------------------ health
    def available(self) -> tuple[bool, str]:
        try:
            if self.backend == "ollama":
                r = httpx.get(f"{self.base_url}/api/tags", timeout=3)
                names = [m["name"] for m in r.json().get("models", [])]
                ok = any(n == self.model or n.startswith(self.model + ":") for n in names)
                return ok, ("ready" if ok else f"model {self.model} not pulled (have: {', '.join(names)})")
            r = httpx.get(f"{self.base_url}/v1/models", timeout=3)
            return r.status_code == 200, "ready"
        except Exception as e:  # noqa: BLE001 - surfaced to the status endpoint
            return False, f"server not reachable at {self.base_url} ({type(e).__name__})"

    # ------------------------------------------------------------------- calls
    def chat_json(self, messages: list[dict], schema: dict, tag: str = "", max_tokens: int = 1200,
                  retries: int = 2) -> dict:
        """One structured call, retried on dropped connections (e.g. server restart)."""
        for attempt in range(retries + 1):
            try:
                return self._chat_json(messages, schema, tag, max_tokens)
            except (httpx.TransportError, LLMError) as e:
                if attempt == retries:
                    raise LLMError(f"{tag}: {type(e).__name__}: {e}") from e
                time.sleep(5 * (attempt + 1))
        return {}

    def _chat_json(self, messages: list[dict], schema: dict, tag: str, max_tokens: int) -> dict:
        t0 = time.time()
        if self.backend == "ollama":
            body = {"model": self.model, "messages": messages, "stream": False, "format": schema,
                    "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
                    "keep_alive": "30m"}
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
            if r.status_code != 200:
                raise LLMError(f"ollama {r.status_code}: {r.text[:300]}")
            j = r.json()
            content = j["message"]["content"]
            meta = {"prompt_tokens": j.get("prompt_eval_count"), "completion_tokens": j.get("eval_count"),
                    "prompt_seconds": (j.get("prompt_eval_duration") or 0) / 1e9,
                    "gen_seconds": (j.get("eval_duration") or 0) / 1e9}
        else:
            body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": tag or "out", "schema": schema}}}
            r = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout)
            if r.status_code != 200:
                raise LLMError(f"openai-compatible {r.status_code}: {r.text[:300]}")
            j = r.json()
            content = j["choices"][0]["message"]["content"]
            u = j.get("usage", {})
            meta = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                    "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
        meta.update(tag=tag, seconds=round(time.time() - t0, 2))
        try:
            obj = _parse_json(content)
            meta["parse_ok"] = True
        except Exception:  # noqa: BLE001
            obj = {"_raw": content}
            meta["parse_ok"] = False
            meta["raw"] = content[:500]
        self.calls.append(meta)
        return obj
