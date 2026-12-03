"""LLM provider abstraction. Works with any OpenAI-compatible gateway."""
import os
from dataclasses import dataclass
from typing import Optional

import httpx
import os
from dotenv import load_dotenv
load_dotenv()  # read .env



@dataclass
class LLMResponse:
    text: str
    model: str
    tokens_in: int
    tokens_out: int


class LLMError(Exception):
    """Base error for all LLM failures."""

class RetryableLLMError(LLMError):
    """LLM errors that are safe to retry (429, 5xx, timeout)."""


class OpenAICompatibleProvider:
    """Works with any OpenAI-compatible gateway (Hugging Face, etc.)."""

    def __init__(self, model: str, base_url: str, api_key_env: str):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.getenv(api_key_env)
        if not self.api_key:
            raise LLMError(f"{api_key_env} not set in .env")

    def complete(self, prompt: str, system: Optional[str] = None,
                 timeout: float = 60.0) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "text-explorer/0.3.0",
                },
                json={"model": self.model, "messages": messages},
                timeout=timeout,
            )
            resp.raise_for_status()
        except httpx.TimeoutException as e:
            raise RetryableLLMError(f"timeout: {e}") from e
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 429 or status >= 500:
                raise RetryableLLMError(
                    f"retryable HTTP {status}: {e.response.text[:200]}"
                ) from e
            raise LLMError(
                f"HTTP {status}: {e.response.text[:200]}"
            ) from e
        except httpx.HTTPError as e:
            raise LLMError(f"HTTP error: {e}") from e

        data = resp.json()
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            model=data.get("model", self.model),
            tokens_in=data.get("usage", {}).get("prompt_tokens", 0),
            tokens_out=data.get("usage", {}).get("completion_tokens", 0),
        )


def get_provider(name: Optional[str] = None):
    """Factory: pick a provider by name, or from env."""
    name = name or os.getenv("LLM_PROVIDER", "cloudflare")
    if name == "cloudflare":
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        if not account_id:
            raise LLMError("CLOUDFLARE_ACCOUNT_ID not set in .env")
        return OpenAICompatibleProvider(
            model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
            api_key_env="CLOUDFLARE_API_TOKEN",
        )
    raise LLMError(f"unknown provider: {name}")