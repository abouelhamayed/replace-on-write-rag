"""Tiny LLM client wrapper for the OpenAI-compatible HTTP shim.

Just an OpenAI-style chat-completion + embedding endpoint. Anything
that exposes the OpenAI v1 API works (vLLM, our `local_oai_server.py`
shim, OpenAI itself).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class LLMConfig:
    endpoint: str = "http://127.0.0.1:9090/v1"
    api_key: str = "local-no-auth"
    chat_model: str = "qwen3-14b-instruct"
    embed_model: str = "bge-small-en-v1.5"


class LLM:
    def __init__(self, config: LLMConfig | None = None) -> None:
        from openai import OpenAI

        self.cfg = config or LLMConfig(
            endpoint=os.environ.get("LWWRAG_ENDPOINT", "http://127.0.0.1:9090/v1"),
            chat_model=os.environ.get("LWWRAG_CHAT_MODEL", "qwen3-14b-instruct"),
            embed_model=os.environ.get("LWWRAG_EMBED_MODEL", "bge-small-en-v1.5"),
        )
        self._client = OpenAI(base_url=self.cfg.endpoint, api_key=self.cfg.api_key)

    def chat(self, system: str, user: str, *, max_tokens: int = 256, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.cfg.chat_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return (len(texts), dim) array of unit-norm embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        # OpenAI-compatible endpoints accept a list of inputs in one call.
        resp = self._client.embeddings.create(model=self.cfg.embed_model, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        # Normalize for cosine similarity.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
