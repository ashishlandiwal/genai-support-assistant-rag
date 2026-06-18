<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=170&section=header&text=GenAI%20Support%20Assistant&fontSize=40&fontColor=ffffff&animation=fadeIn&desc=RAG%20%2B%20Agentic%20AI%20%C2%B7%20LangChain%20%C2%B7%20FAISS%20%C2%B7%20Flask&descAlignY=72&descSize=16" width="100%"/>
</div>

# Nimbus Support Assistant — RAG + Agentic AI

[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-HF%20Spaces-blue)](https://huggingface.co/spaces/ashishjangra284/genai-support-assistant-rag)

**🚀 Try it live:** https://huggingface.co/spaces/ashishjangra284/genai-support-assistant-rag *(offline-extractive backend — zero hallucination by construction)*

[![CI](https://github.com/ashishlandiwal/genai-support-assistant-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ashishlandiwal/genai-support-assistant-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A production-shaped **Retrieval-Augmented Generation** customer-support assistant with an
**agentic routing layer** that decides whether to answer, re-rank, or escalate to a human —
plus a **measurable evaluation harness** that quantifies retrieval quality, answer
faithfulness, and out-of-scope handling.

It runs **with zero API keys** out of the box (a dependency-free extractive backend), and
scales up to OpenAI or a self-hosted Ollama model by flipping one environment variable.

---

## 🖥️ Preview

<p align="center"><a href="https://huggingface.co/spaces/ashishjangra284/genai-support-assistant-rag"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Live_Demo-Try_it_now-22C55E?style=for-the-badge"/></a></p>

<p align="center">
  <img src="assets/preview.png" width="760" alt="RAG eval suite: 100% retrieval hit@4, grounding, escalation recall"/>
</p>

## Why this project

Most RAG demos answer *everything* — including questions the knowledge base can't support,
which is exactly how support bots hallucinate. The interesting engineering problem isn't
"retrieve and generate"; it's **knowing when not to answer**. This project treats that as a
first-class concern: an agent inspects retrieval confidence *and* whether the question's
salient terms are actually covered, and escalates when they aren't.

## Architecture

```mermaid
flowchart LR
    U[User] -->|POST /api/chat| API[Flask API]
    API --> AG[SupportAgent]
    AG --> R[Retriever]
    R --> E[Embeddings\nTF-IDF · or · SBERT]
    R --> V[Vector store\nNumPy · or · FAISS]
    AG -->|confident| LLM[LLM backend\noffline · OpenAI · Ollama]
    AG -->|borderline| RR[Hybrid re-rank]
    RR --> AG
    AG -->|low confidence /\nuncovered terms| ESC[Escalate to human]
    LLM --> RESP[Answer + sources + decision trace]
    ESC --> RESP
    RESP --> U
```

Every component is an interface with two interchangeable implementations, so the same code
runs on a laptop with no dependencies **and** in production with FAISS + a hosted LLM.

| Layer | Lightweight default | Production option |
|---|---|---|
| Embeddings | TF-IDF + Truncated SVD (scikit-learn) | `sentence-transformers` (MiniLM) |
| Vector store | NumPy cosine search | FAISS `IndexFlatIP` |
| LLM | Offline extractive (no key) | OpenAI Chat / local Ollama |

## The agentic decision

On each query the agent:

1. Retrieves the top-k chunks and reads the **top similarity score**.
2. **Escalates** if the score is below the escalate threshold (nothing relevant).
3. **Re-ranks** with a hybrid vector + lexical score if the match is borderline, then
   re-evaluates.
4. Applies an **answerability gate** — if the query's salient terms (ignoring stopwords and
   the brand name) don't appear in the retrieved context, it escalates *even when the vector
   score is high*. This is what stops "Does Nimbus integrate with Salesforce?" (cosine 0.65,
   because "Nimbus" is everywhere) from being answered off-topic.
5. Otherwise **answers**, returning the answer, its source documents, and the full decision
   trace so every response is auditable.

## Evaluation

RAG quality is measured, not asserted. `eval/run_eval.py` runs a labelled question set
(`eval/eval_set.jsonl`, 15 in-scope + 3 out-of-scope) and writes [`eval/report.md`](eval/report.md).

**Latest run — default offline backend (TF-IDF + NumPy + extractive LLM):**

| Metric | Value |
|---|---|
| `retrieval_hit@4` — labelled source in top-4 | **100%** |
| `grounding` — answer words found in retrieved context (faithfulness proxy) | **100%** |
| `keyword_coverage` — expected keywords present in answer | **80%** |
| `escalation_recall` — out-of-scope questions correctly escalated | **100%** |
| `escalation_precision` — in-scope questions *not* wrongly escalated | **100%** |

Metric definitions:

- **grounding** = fraction of the answer's content words that appear in the retrieved
  context. The offline backend scores 100% by construction (it only re-surfaces retrieved
  sentences and therefore cannot introduce facts the KB doesn't contain) — this is the honest
  version of "low hallucination": the system declines rather than invents.
- **keyword_coverage** is intentionally strict (exact substring match). The 80% reflects a
  real limitation of the *extractive* backend: it sometimes selects a correct but
  differently-phrased sentence (e.g. answering a "how much storage?" question with the Pro
  plan's feature line rather than the exact "2 TB" line). Swapping in the OpenAI/Ollama
  backend, which is prompted to answer specifically and cite sources, addresses phrasing.

## Quickstart (no API key required)

```bash
# 1. Install core deps
pip install -r requirements.txt

# 2. Sanity-check the index
python scripts/build_index.py

# 3. Run the server
#    Windows (PowerShell):  $env:PYTHONPATH="src"; python -m support_assistant.app
#    macOS / Linux:
PYTHONPATH=src python -m support_assistant.app
# open http://localhost:8000
```

Or with Docker:

```bash
docker compose up --build
# open http://localhost:8000
```

### Switching to a real LLM

```bash
# OpenAI
export OPENAI_API_KEY=sk-...
export LLM_BACKEND=openai

# or a local, self-hosted model via Ollama
export LLM_BACKEND=ollama OLLAMA_MODEL=llama3.2

# higher-quality semantic retrieval (optional)
pip install -r requirements-optional.txt
export EMBEDDINGS_BACKEND=sbert
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + active backends and chunk count |
| `GET` | `/` | Minimal chat UI |
| `POST` | `/api/chat` | `{"message": "..."}` → answer, sources, decision trace |

```bash
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"message":"How do I reset my password?"}'
```

```json
{
  "answer": "Go to the sign-in page and choose \"Forgot password\". We email a reset link that is valid for 60 minutes...",
  "sources": ["account-and-security.md"],
  "decision": {"action": "answer", "reason": "top similarity 0.890 >= answer threshold 0.25", "top_score": 0.89},
  "llm_backend": "offline-extractive"
}
```

## Project structure

```
src/support_assistant/
  embeddings.py    # TF-IDF / SBERT, same interface
  vector_store.py  # FAISS with NumPy fallback
  ingest.py        # load + chunk markdown KB
  retriever.py     # dense search + hybrid re-rank
  llm.py           # offline / OpenAI / Ollama backends
  agent.py         # routing + answerability gate
  app.py           # Flask REST API + UI
data/knowledge_base/   # original sample SaaS docs (no copyrighted content)
eval/                  # labelled question set + metrics harness
tests/                 # 16 pytest cases
```

## Tech stack

Python · Flask · scikit-learn · NumPy · FAISS (optional) · sentence-transformers (optional) ·
OpenAI / Ollama (optional) · pytest · ruff · Docker · GitHub Actions.

## Limitations & roadmap

- **Extractive phrasing** — see `keyword_coverage` above; the offline backend favours safety
  over fluency. Use an LLM backend for natural answers.
- **Single-turn** — no conversation memory yet. Next: a short rolling history + query
  rewriting for follow-ups.
- **Faithfulness metric is a proxy** — token overlap, not entailment. Roadmap: add a
  RAGAS-style LLM-graded faithfulness/answer-relevance score for the LLM backends.
- **Static index** — rebuilt on startup. Roadmap: persist embeddings + incremental updates.

## License

MIT © Ashish Jangra
