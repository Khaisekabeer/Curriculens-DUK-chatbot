"""
Thin wrapper around the Ollama HTTP API.

Ollama runs the LLM as a separate server (default port 11434). We talk to
it over HTTP, which is why the same code works when Ollama runs on the host,
in another Docker container, or on another machine: only DUK_OLLAMA_HOST
changes.
"""

from __future__ import annotations

from collections.abc import Iterator

import ollama

from .config import Settings, get_settings


class LLM:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = ollama.Client(host=self.settings.ollama_host)
        self.model = self.settings.llm_model

    def _options(self, temperature: float | None) -> dict:
        options = {
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": 0.9,
            "num_ctx": self.settings.num_ctx,
            "num_predict": self.settings.max_answer_tokens,
        }
        if self.settings.llm_threads > 0:
            options["num_thread"] = self.settings.llm_threads
        return options

    def chat(self, messages: list[dict], temperature: float | None = None, json_mode: bool = False) -> str:
        """Blocking call: returns the whole answer at once."""
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options=self._options(temperature),
            format="json" if json_mode else "",
        )
        return response["message"]["content"]

    def stream(self, messages: list[dict], temperature: float | None = None) -> Iterator[str]:
        """
        Streaming call: yields text pieces as the model produces them.

        This is a *generator* (it uses `yield`), so the caller can print each
        token immediately instead of waiting 10+ seconds for the full answer.
        """
        for part in self.client.chat(
            model=self.model,
            messages=messages,
            options=self._options(temperature),
            stream=True,
        ):
            yield part["message"]["content"]
            if part.get("done") and part.get("done_reason") == "length":
                # Hit max_answer_tokens: say so instead of stopping mid-sentence silently.
                yield '…\n\n*(Answer shortened to keep replies fast. Say "continue" for more.)*'

    def is_available(self) -> bool:
        try:
            self.client.show(self.model)
            return True
        except Exception:
            return False
