"""Agentic routing layer.

Instead of blindly calling the LLM on every turn, the agent inspects retrieval
confidence and decides between three actions:

* ``ANSWER``   — confident match, generate a grounded answer.
* ``RERANK``   — borderline match, run a hybrid re-rank then re-evaluate.
* ``ESCALATE`` — no confident match, hand off to a human instead of guessing.

This is what keeps hallucinations and bad answers low: the system declines to
answer when the knowledge base does not support a confident response.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from .llm import BaseLLM
from .retriever import RetrievedChunk, Retriever

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Non-discriminative tokens. "nimbus" is the product name and appears in nearly every
# document, so it carries no signal about whether a question is actually answerable.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "is", "are", "was", "be", "in", "on", "at", "for",
    "and", "or", "but", "with", "you", "your", "i", "we", "it", "that", "this", "do",
    "does", "did", "how", "what", "when", "where", "which", "who", "can", "could",
    "will", "would", "should", "may", "might", "my", "our", "their", "up", "own",
    "use", "get", "have", "has", "about", "from", "into", "any", "some", "nimbus",
}


def _salient_terms(text: str) -> set[str]:
    """Content terms a real answer would need to address (drops stopwords/brand/short)."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def _term_coverage(query: str, contexts: Sequence[RetrievedChunk]) -> float | None:
    """Fraction of the query's salient terms that appear in the retrieved context.

    Returns ``None`` when the query has no salient terms (nothing to gate on).
    """
    terms = _salient_terms(query)
    if not terms:
        return None
    context_text = " ".join(rc.chunk.text for rc in contexts).lower()
    context_tokens = set(_TOKEN_RE.findall(context_text))
    return sum(term in context_tokens for term in terms) / len(terms)


class Action(str, Enum):
    ANSWER = "answer"
    RERANK = "rerank"
    ESCALATE = "escalate"


@dataclass
class AgentDecision:
    action: Action
    reason: str
    top_score: float


@dataclass
class AgentResult:
    answer: str
    sources: list[str]
    decision: AgentDecision
    contexts: list[RetrievedChunk] = field(default_factory=list)
    llm_backend: str = ""


_ESCALATION_MESSAGE = (
    "I'm not fully confident I can answer that from our help center, so I'm "
    "escalating this to a human support agent who'll follow up with you shortly."
)


class SupportAgent:
    def __init__(
        self,
        retriever: Retriever,
        llm: BaseLLM,
        k: int = 4,
        answer_threshold: float = 0.25,
        escalate_threshold: float = 0.12,
        min_term_coverage: float = 0.34,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.answer_threshold = answer_threshold
        self.escalate_threshold = escalate_threshold
        self.min_term_coverage = min_term_coverage

    def decide(self, top_score: float) -> tuple[Action, str]:
        if top_score < self.escalate_threshold:
            return Action.ESCALATE, (
                f"top similarity {top_score:.3f} < escalate threshold "
                f"{self.escalate_threshold}"
            )
        if top_score < self.answer_threshold:
            return Action.RERANK, (
                f"top similarity {top_score:.3f} below answer threshold "
                f"{self.answer_threshold}; re-ranking candidates"
            )
        return Action.ANSWER, (
            f"top similarity {top_score:.3f} >= answer threshold {self.answer_threshold}"
        )

    def run(self, query: str) -> AgentResult:
        contexts = self.retriever.search(query, k=self.k)
        top_score = contexts[0].score if contexts else 0.0
        action, reason = self.decide(top_score)

        if action is Action.RERANK:
            contexts = self.retriever.search(query, k=self.k, rerank=True)
            top_score = contexts[0].score if contexts else 0.0
            if top_score < self.escalate_threshold:
                action = Action.ESCALATE
                reason += f"; still low after re-rank ({top_score:.3f})"

        # Answerability gate: even when vector similarity is high, refuse to answer if
        # the query's salient terms are absent from the retrieved context. This catches
        # out-of-scope questions that share only common words with the knowledge base
        # (e.g. asking about an integration the docs never mention).
        if action is not Action.ESCALATE and contexts:
            coverage = _term_coverage(query, contexts)
            if coverage is not None and coverage < self.min_term_coverage:
                action = Action.ESCALATE
                reason += (
                    f"; salient-term coverage {coverage:.2f} < {self.min_term_coverage} "
                    "(knowledge base does not cover the question)"
                )

        decision = AgentDecision(action=action, reason=reason, top_score=top_score)

        if action is Action.ESCALATE:
            return AgentResult(
                answer=_ESCALATION_MESSAGE,
                sources=[],
                decision=decision,
                contexts=contexts,
                llm_backend="(escalated)",
            )

        response = self.llm.generate(query, contexts)
        sources: list[str] = []
        for rc in contexts:
            if rc.chunk.source not in sources:
                sources.append(rc.chunk.source)
        return AgentResult(
            answer=response.answer,
            sources=sources,
            decision=decision,
            contexts=contexts,
            llm_backend=response.backend,
        )
