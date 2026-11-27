"""
Dual-provider LLM client: Google Gemini API (fast, deep study quality) + Ollama fallback.

Provider selection (`DUK_LLM_PROVIDER`):
    - "auto"   (default): uses Gemini whenever `DUK_GEMINI_API_KEY` is configured,
                          automatically falling back to Ollama if Gemini errors or key is absent.
    - "gemini" : always use Gemini REST API (supports both `AQ.` and `AIza` keys).
    - "ollama" : always use local Ollama server.

Production features:
- Zero extra SDK dependencies (uses `httpx` already bundled with FastAPI/Ollama).
- Supports both Google AI Studio (`generativelanguage.googleapis.com`) and Vertex AI
  Express (`aiplatform.googleapis.com`) endpoints transparently.
- Cooperative stream cancellation via `cancel_event` and explicit HTTP timeouts.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator

import httpx
import ollama

from .config import Settings, get_settings

log = logging.getLogger(__name__)

_AI_STUDIO_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_VERTEX_EXPRESS_BASE = "https://aiplatform.googleapis.com/v1/publishers/google/models"


def _to_gemini_payload(
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> dict:
    """Convert OpenAI/Ollama-style chat messages to Gemini REST payload."""
    sys_parts: list[str] = []
    contents: list[dict] = []

    for m in messages:
        role = m.get("role", "user")
        text = (m.get("content") or "").strip()
        if not text:
            continue
        if role == "system":
            sys_parts.append(text)
            continue
        g_role = "model" if role == "assistant" else "user"
        # Gemini expects alternating user/model turns; merge consecutive same-role turns
        if contents and contents[-1]["role"] == g_role:
            contents[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            contents.append({"role": g_role, "parts": [{"text": text}]})

    # Gemini requires conversation to start with a user turn
    while contents and contents[0]["role"] != "user":
        contents.pop(0)
    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Hello"}]}]

    gen_cfg: dict = {
        "temperature": temperature,
        "topP": 0.9,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload: dict = {"contents": contents, "generationConfig": gen_cfg}
    if sys_parts:
        payload["system_instruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    return payload


def _extract_gemini_text(chunk: dict) -> str:
    """Extract non-thought text from a Gemini response/SSE JSON chunk."""
    pieces: list[str] = []
    for cand in chunk.get("candidates") or []:
        parts = (cand.get("content") or {}).get("parts") or []
        for p in parts:
            if p.get("thought"):
                continue
            if "text" in p:
                pieces.append(p["text"])
    return "".join(pieces)


class LLM:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = ollama.Client(
            host=self.settings.ollama_host,
            timeout=self.settings.llm_timeout_s,
        )
        self._gemini_base: str | None = None
        self.last_provider_used: str = "gemini" if self.use_gemini else "ollama"
        self.last_model_used: str = self.model

    @property
    def use_gemini(self) -> bool:
        prov = (self.settings.llm_provider or "auto").strip().lower()
        has_key = bool((self.settings.gemini_api_key or "").strip())
        if prov == "gemini":
            return True
        if prov == "ollama":
            return False
        return has_key

    @property
    def model(self) -> str:
        return self.settings.gemini_model if self.use_gemini else self.settings.llm_model

    def _gemini_models(self) -> list[str]:
        models = [self.settings.gemini_model]
        fb = (getattr(self.settings, "gemini_fallback_model", "") or "").strip()
        if fb and fb not in models:
            models.append(fb)
        return models

    def _gemini_chat(
        self, messages: list[dict], temperature: float | None, json_mode: bool
    ) -> str:
        key = self.settings.gemini_api_key.strip()
        temp = self.settings.temperature if temperature is None else temperature
        payload = _to_gemini_payload(
            messages,
            temperature=temp,
            max_tokens=self.settings.gemini_max_tokens,
            json_mode=json_mode,
        )
        last_err: Exception | None = None
        for model_name in self._gemini_models():
            url = f"{_AI_STUDIO_BASE}/{model_name}:generateContent"
            try:
                with httpx.Client(timeout=self.settings.llm_timeout_s) as hc:
                    resp = hc.post(url, params={"key": key}, json=payload)
                if resp.status_code in (404, 429, 503):
                    last_err = RuntimeError(f"{model_name} HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                resp.raise_for_status()
                self._gemini_base = f"{_AI_STUDIO_BASE}/{model_name}"
                return _extract_gemini_text(resp.json())
            except Exception as e:
                last_err = e
        raise last_err or RuntimeError("Gemini request failed")

    def _gemini_stream(
        self,
        messages: list[dict],
        temperature: float | None,
        cancel_event: threading.Event | None,
    ) -> Iterator[str]:
        key = self.settings.gemini_api_key.strip()
        temp = self.settings.temperature if temperature is None else temperature
        payload = _to_gemini_payload(
            messages,
            temperature=temp,
            max_tokens=self.settings.gemini_max_tokens,
            json_mode=False,
        )
        last_err: Exception | None = None
        for model_name in self._gemini_models():
            url = f"{_AI_STUDIO_BASE}/{model_name}:streamGenerateContent"
            try:
                with httpx.Client(timeout=self.settings.llm_timeout_s) as hc:
                    with hc.stream("POST", url, params={"alt": "sse", "key": key}, json=payload) as resp:
                        if resp.status_code in (404, 429, 503):
                            body = resp.read().decode("utf-8", errors="ignore")[:200]
                            last_err = RuntimeError(f"{model_name} HTTP {resp.status_code}: {body}")
                            continue
                        resp.raise_for_status()
                        self._gemini_base = f"{_AI_STUDIO_BASE}/{model_name}"
                        for line in resp.iter_lines():
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                text = _extract_gemini_text(json.loads(raw))
                            except json.JSONDecodeError:
                                continue
                            if text:
                                yield text
                        return
            except Exception as e:
                last_err = e
        raise last_err or RuntimeError("Gemini streaming request failed")

    def _options(self, temperature: float | None) -> dict:
        options = {
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
            "num_ctx": self.settings.num_ctx,
            "num_predict": self.settings.max_answer_tokens,
        }
        if self.settings.llm_threads > 0:
            options["num_thread"] = self.settings.llm_threads
        return options

    def _want_gemini(self, provider_override: str | None) -> bool:
        if provider_override == "ollama":
            return False
        if provider_override == "gemini":
            return bool((self.settings.gemini_api_key or "").strip())
        return self.use_gemini

    def chat(
        self,
        messages: list[dict],
        temperature: float | None = None,
        json_mode: bool = False,
        provider_override: str | None = None,
    ) -> str:
        """Blocking call: uses Gemini when enabled, with automatic Ollama fallback in 'auto' mode."""
        if self._want_gemini(provider_override):
            try:
                out = self._gemini_chat(messages, temperature, json_mode)
                self.last_provider_used = "gemini"
                self.last_model_used = (self._gemini_base or "").rsplit("/", 1)[-1] or self.settings.gemini_model
                return out
            except Exception as e:
                log.warning("Gemini chat failed (%s); falling back to Ollama", e)
                if (self.settings.llm_provider or "auto").lower() == "gemini" and provider_override != "ollama":
                    raise
        self.last_provider_used = "ollama"
        self.last_model_used = self.settings.llm_model
        response = self.client.chat(
            model=self.settings.llm_model,
            messages=messages,
            options=self._options(temperature),
            format="json" if json_mode else "",
        )
        return response["message"]["content"]

    def stream(
        self,
        messages: list[dict],
        temperature: float | None = None,
        cancel_event: threading.Event | None = None,
        provider_override: str | None = None,
    ) -> Iterator[str]:
        """Streaming call: yields tokens from Gemini (or Ollama), respecting cancel_event."""
        if self._want_gemini(provider_override):
            emitted = False
            try:
                for piece in self._gemini_stream(messages, temperature, cancel_event):
                    if not emitted:
                        self.last_provider_used = "gemini"
                        self.last_model_used = (self._gemini_base or "").rsplit("/", 1)[-1] or self.settings.gemini_model
                    emitted = True
                    yield piece
                return
            except Exception as e:
                log.warning("Gemini stream failed (%s); falling back to Ollama", e)
                if emitted or ((self.settings.llm_provider or "auto").lower() == "gemini" and provider_override != "ollama"):
                    raise

        self.last_provider_used = "ollama"
        self.last_model_used = self.settings.llm_model
        response_stream = self.client.chat(
            model=self.settings.llm_model,
            messages=messages,
            options=self._options(temperature),
            stream=True,
        )
        try:
            for part in response_stream:
                if cancel_event is not None and cancel_event.is_set():
                    break
                yield part["message"]["content"]
                if part.get("done") and part.get("done_reason") == "length":
                    yield '…\n\n*(Answer shortened to keep replies fast. Say "continue" for more.)*'
        finally:
            close_fn = getattr(response_stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def is_available(self) -> bool:
        if self.use_gemini:
            return bool((self.settings.gemini_api_key or "").strip())
        try:
            self.client.show(self.settings.llm_model)
            return True
        except Exception:
            return False
