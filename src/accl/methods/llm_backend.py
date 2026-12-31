"""OpenAI-compatible LLM API backend -- used by both Gemini and Qwen adapters."""
import json
import os
import time
from pathlib import Path

import requests


def _load_env():
    env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_env()

API_BASE = os.environ.get("LLM_API_BASE", "")
API_KEY = os.environ.get("LLM_API_KEY", "")
DEFAULT_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "180"))
DEFAULT_RETRIES = int(os.environ.get("LLM_RETRIES", "3"))

def resolve_model(canonical: str) -> str:
    """Return the exact configured provider identifier without silent aliasing."""
    return canonical


class LLMBackend:
    def __init__(self, model_name: str = "qwen3.5-plus-2026-02-15", api_key: str | None = None):
        self.returned_model = None
        self._model = resolve_model(model_name)
        self._api_key = api_key or API_KEY
        self._api_base = API_BASE
        self._timeout = DEFAULT_TIMEOUT
        self._retries = DEFAULT_RETRIES
        self._session = requests.Session()
        _verify_mode = os.environ.get("LLM_SSL_VERIFY", "1")
        self._session.verify = _verify_mode != "0"

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        top_p: float | None = None,
        attempts: int | None = None,
    ) -> str:
        if not self._api_key:
            raise RuntimeError("LLM_API_KEY is not set -- cannot call LLM. Set it in .env or environment.")
        if not self._api_base:
            raise RuntimeError("LLM_API_BASE is not set -- configure the provider's chat-completions endpoint.")
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        self.returned_model = None
        if self._model.lower().startswith("qwen3.5"):
            body["enable_thinking"] = False
        if top_p is not None:
            body["top_p"] = top_p
        last_error = None
        retries = self._retries if attempts is None else attempts
        for attempt in range(retries):
            try:
                resp = self._session.post(
                    self._api_base,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                self.returned_model = data.get("model")
                choice = data["choices"][0]
                content = choice.get("message", {}).get("content", "")
                if not content:
                    raise RuntimeError("LLM returned empty content")
                return content.strip()
            except requests.RequestException as e:
                last_error = f"API_ERROR:{e}"
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
            except (KeyError, json.JSONDecodeError, ValueError) as e:
                raise RuntimeError(f"LLM response parse failure: {e}") from e
        raise RuntimeError(f"LLM request failed after {retries} attempts: {last_error}")


