#!/usr/bin/env python3
"""Evaluate the support assistant against a labelled question set and write a report.

Metrics (measured live against whatever backend is configured; default = offline):

* ``retrieval_hit@k``  fraction of in-scope questions whose labelled source document
  appears among the top-k retrieved chunks.
* ``grounding``        fraction of answer content-words that are present in the
  retrieved context. A simple, transparent faithfulness proxy: 1.0 means every word
  the answer used came from retrieved sources (i.e. nothing was invented).
* ``keyword_coverage`` fraction of expected keywords present in the answer.
* ``escalation``       precision / recall of the agent's decision to escalate on
  out-of-scope questions (it should escalate those and only those).

Usage:
    python eval/run_eval.py            # run and write eval/report.md
    python eval/run_eval.py --check    # also exit non-zero if quality gates fail
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from support_assistant import build_agent  # noqa: E402
from support_assistant.agent import Action  # noqa: E402

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = set(
    "the a an of to is are was be been being in on at for and or but with you your i we "
    "it that this these those do does did how what when where which who can could will "
    "would should may might my our their".split()
)


def content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    check = "--check" in sys.argv
    eval_path = Path(__file__).with_name("eval_set.jsonl")
    cases = load_cases(eval_path)

    agent = build_agent()
    k = agent.k

    runs = [(case, agent.run(case["question"])) for case in cases]
    in_scope = [(c, r) for c, r in runs if c.get("relevant_source")]
    out_scope = [(c, r) for c, r in runs if not c.get("relevant_source")]

    hits = 0
    grounding_scores: list[float] = []
    keyword_scores: list[float] = []
    rows: list[tuple[str, str, str, str, str]] = []

    for case, res in in_scope:
        sources = [rc.chunk.source for rc in res.contexts]
        hit = case["relevant_source"] in sources
        hits += int(hit)

        ctx_tokens = set(content_tokens(" ".join(rc.chunk.text for rc in res.contexts)))
        ans_tokens = content_tokens(res.answer)
        grounding = (sum(t in ctx_tokens for t in ans_tokens) / len(ans_tokens)) if ans_tokens else 1.0
        grounding_scores.append(grounding)

        keywords = [kw.lower() for kw in case.get("answer_keywords", [])]
        coverage = (sum(kw in res.answer.lower() for kw in keywords) / len(keywords)) if keywords else None
        if coverage is not None:
            keyword_scores.append(coverage)

        rows.append(
            (
                case["question"],
                "HIT" if hit else "MISS",
                res.decision.action.value,
                f"{grounding:.2f}",
                "-" if coverage is None else f"{coverage:.2f}",
            )
        )

    tp = sum(1 for _, r in out_scope if r.decision.action is Action.ESCALATE)
    fp = sum(1 for _, r in in_scope if r.decision.action is Action.ESCALATE)
    esc_recall = tp / len(out_scope) if out_scope else float("nan")
    esc_precision = tp / (tp + fp) if (tp + fp) else float("nan")

    hit_rate = hits / len(in_scope) if in_scope else float("nan")
    mean_grounding = sum(grounding_scores) / len(grounding_scores) if grounding_scores else float("nan")
    mean_keyword = sum(keyword_scores) / len(keyword_scores) if keyword_scores else float("nan")

    # ---- report ----
    lines = [
        "# Evaluation Report",
        "",
        f"- Backend: `LLM={agent.llm.name}`, "
        f"`embeddings={type(agent.retriever.embeddings).__name__}`, "
        f"`store={agent.retriever.store.backend}`",
        f"- Knowledge base: {len(agent.retriever.chunks)} chunks, top_k = {k}",
        f"- Questions: {len(in_scope)} in-scope, {len(out_scope)} out-of-scope",
        "",
        "## Headline metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| retrieval_hit@{k} | {hit_rate:.0%} |",
        f"| grounding (faithfulness proxy) | {mean_grounding:.0%} |",
        f"| keyword_coverage | {mean_keyword:.0%} |",
        f"| escalation_recall (out-of-scope caught) | {esc_recall:.0%} |",
        f"| escalation_precision (no false escalations) | {esc_precision:.0%} |",
        "",
        "## Per-question (in-scope)",
        "",
        "| Question | Retrieval | Action | Grounding | Keywords |",
        "|---|---|---|---|---|",
    ]
    for q, hit, action, grounding, coverage in rows:
        lines.append(f"| {q} | {hit} | {action} | {grounding} | {coverage} |")
    lines.append("")
    lines.append("## Out-of-scope handling")
    lines.append("")
    lines.append("| Question | Action (want: escalate) |")
    lines.append("|---|---|")
    for case, res in out_scope:
        lines.append(f"| {case['question']} | {res.decision.action.value} |")
    lines.append("")
    report = "\n".join(lines)

    out_path = Path(__file__).with_name("report.md")
    out_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nReport written to {out_path}")

    if check:
        ok = (hit_rate >= 0.7) and (esc_recall >= 0.6) and (mean_grounding >= 0.6)
        if not ok:
            print("\nQUALITY GATE FAILED", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
