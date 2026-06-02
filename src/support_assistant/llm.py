"""Pluggable answer generation.

Backends (select via ``LLM_BACKEND`` = ``auto`` | ``offline`` | ``openai`` | ``ollama``):

* ``OfflineExtractiveLLM`` — no external dependency. Composes the answer purely
  from retrieved sentences, so it physically cannot introduce facts that are not
  in the knowledge base. Lower fluency, near-zero extrinsic hallucination. Default
  for CI and zero-config demos.
* ``OpenAILLM`` — calls the OpenAI Chat Completions API with a grounded,
  cite-your-sources system prompt. Used when ``OPENAI_API_KEY`` is set.
* ``OllamaLLM`` — calls a local Ollama server for a fully self-hosted LLM.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .retriever import RetrievedChunk

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"\w+")


@dataclass
class LLMResponse:
    answer: str
    backend: str
    used_context: bool = True


class BaseLLM:
    name = "base"

    def generate(self, query: str, contexts: Sequence[RetrievedChunk]) -> LLMResponse:
        raise NotImplementedError


class OfflineExtractiveLLM(BaseLLM):
    name = "offline-extractive"

    def generate(self, query: str, contexts: Sequence[RetrievedChunk]) -> LLMResponse:
        if not contexts:
            return LLMResponse(
                answer="I don't have information about that in the knowledge base.",
                backend=self.name,
                used_context=False,
            )
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        scored: list[tuple[int, str]] = []
        for rc in list(contexts)[:3]:
            for sent in _SENT_SPLIT.split(rc.chunk.text):
                sent = sent.strip()
                if not sent:
                    continue
                overlap = len(q_tokens & set(_TOKEN_RE.findall(sent.lower())))
                scored.append((overlap, sent))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [s for ov, s in scored if ov > 0][:3]
        if not chosen:
            chosen = [s for _, s in scored[:2]]
        return LLMResponse(answer=" ".join(chosen), backend=self.name, used_context=True)


def _format_context(contexts: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {rc.chunk.source})\n{rc.chunk.text}"
        for i, rc in enumerate(contexts)
    )


_SYSTEM_PROMPT = (
    "You are Nimbus's customer-support assistant. Answer ONLY using the provided "
    "context. If the answer is not contained in the context, say you don't know and "
    "suggest contacting human support. Cite sources inline as [n]. Be concise and "
    "friendly."
)


class OpenAILLM(BaseLLM):
    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, query: str, contexts: Sequence[RetrievedChunk]) -> LLMResponse:
        user = f"Context:\n{_format_context(contexts)}\n\nQuestion: {query}"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
        )
        return LLMResponse(answer=resp.choices[0].message.content.strip(), backend=self.name)


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")

    def generate(self, query: str, contexts: Sequence[RetrievedChunk]) -> LLMResponse:
        import requests

        prompt = (
            f"{_SYSTEM_PROMPT}\n\nContext:\n{_format_context(contexts)}\n\n"
            f"Question: {query}\nAnswer:"
        )
        resp = requests.post(
            f"{self.host}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        resp.raise_for_status()
        return LLMResponse(answer=resp.json().get("response", "").strip(), backend=self.name)


def get_llm(backend: str | None = None) -> BaseLLM:
    backend = (backend or os.getenv("LLM_BACKEND", "auto")).lower()
    if backend == "openai":
        return OpenAILLM()
    if backend == "ollama":
        return OllamaLLM()
    if backend == "offline":
        return OfflineExtractiveLLM()
    # auto: prefer OpenAI when a key is present, else the always-available offline path.
    if os.getenv("OPENAI_API_KEY"):
        try:
            return OpenAILLM()
        except Exception:
            pass
    return OfflineExtractiveLLM()
