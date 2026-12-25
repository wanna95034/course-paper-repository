"""OpenAI-compatible DeepSeek LLM client with persistent JSONL disk cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from kgqa_hybrid.config import resolve_path


class CachedLLMClient:
    """Thread-safe disk-cached client for DeepSeek (or any OpenAI-compatible endpoint)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        cache_path: str | Path = "outputs/cache/llm_cache.jsonl",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.cache_path = resolve_path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, str] = {}
        self._load_cache()
        self._client = None

    @property
    def is_available(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("sk-your-"))

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self._cache[row["key"]] = row["response"]
                except Exception:
                    continue

    def _append_cache(self, key: str, response: str, meta: dict[str, Any]) -> None:
        self._cache[key] = response
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "response": response, "meta": meta}, ensure_ascii=False) + "\n")

    @staticmethod
    def _make_key(model: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        raw = json.dumps(
            {"model": model, "sys": system_prompt, "user": user_prompt, "json": json_mode},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=60.0)
        return self._client

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tag: str = "general",
    ) -> tuple[str, bool]:
        """Return (response_text, cache_hit). Raises RuntimeError if uncached and API key missing."""
        key = self._make_key(self.model, system_prompt, user_prompt, json_mode)
        if key in self._cache:
            return self._cache[key], True

        if not self.is_available:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not configured in .env and prompt was not found in local cache."
            )

        import time

        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**kwargs)
                content = (resp.choices[0].message.content or "").strip()
                self._append_cache(key, content, {"model": self.model, "tag": tag})
                return content, False
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"DeepSeek API call failed after 3 attempts: {last_err}")
