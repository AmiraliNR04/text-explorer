"""Embed text into vectors. Uses Cloudflare Workers AI (BGE)."""

import os
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

from retry import retry

load_dotenv()


@dataclass
class Embedding:
    vector: list[float]
    model: str
    tokens_in: int


class EmbedError(Exception):
    """Base error for embedding failures."""


class RetryableEmbedError(EmbedError):
    """Transient embedding errors (429, 5xx, timeout)."""


class CloudflareEmbedder:
    """Cloudflare Workers AI — BGE embeddings."""

    def __init__(self, model: str = "@cf/baai/bge-base-en-v1.5"):
        self.model = model
        self.account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        self.api_key = os.getenv("CLOUDFLARE_API_TOKEN")
        if not self.account_id:
            raise EmbedError("CLOUDFLARE_ACCOUNT_ID not set in .env")
        if not self.api_key:
            raise EmbedError("CLOUDFLARE_API_TOKEN not set in .env")

    @retry(times=3, delay=1.0, backoff=2.0, exceptions=(RetryableEmbedError,))
    def _post(self, text: str) -> dict:
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self.account_id}/ai/run/{self.model}"
        )
        try:
            resp = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "text-explorer/0.3.0",
                },
                json={"text": [text]},
                timeout=30.0,
            )
            resp.raise_for_status()
        except httpx.TimeoutException as e:
            raise RetryableEmbedError(f"timeout: {e}") from e
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 429 or status >= 500:
                raise RetryableEmbedError(
                    f"retryable HTTP {status}: {e.response.text[:200]}"
                ) from e
            raise EmbedError(f"HTTP {status}: {e.response.text[:200]}") from e
        except httpx.HTTPError as e:
            raise EmbedError(f"HTTP error: {e}") from e
        return resp.json()

    def embed(self, text: str) -> Embedding:
        """Embed a single string. Returns a vector."""
        if not text or not text.strip():
            raise EmbedError("cannot embed empty text")
        data = self._post(text)
        # Cloudflare response: {"result": {"data": [[...]], "shape": [...]}}
        try:
            vector = data["result"]["data"][0]
        except (KeyError, IndexError) as e:
            raise EmbedError(f"unexpected response shape: {data}") from e
        return Embedding(
            vector=vector,
            model=self.model,
            tokens_in=0,  # Cloudflare doesn't report token count for embeddings
        )


def get_embedder(name: str = "cloudflare"):
    """Factory for embedders."""
    if name == "cloudflare":
        return CloudflareEmbedder()
    raise EmbedError(f"unknown embedder: {name}")