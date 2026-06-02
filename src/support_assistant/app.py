"""Flask REST API + static chat UI for the support assistant."""
from __future__ import annotations

import os

from flask import Flask, jsonify, request, send_from_directory

from . import config
from .pipeline import build_agent


def create_app(agent=None) -> Flask:
    app = Flask(__name__, static_folder=None)
    agent = agent or build_agent()

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "llm_backend": agent.llm.name,
            "embeddings": type(agent.retriever.embeddings).__name__,
            "vector_store": agent.retriever.store.backend,
            "chunks": len(agent.retriever.chunks),
        }

    @app.get("/")
    def index():
        return send_from_directory(config.web_dir(), "index.html")

    @app.post("/api/chat")
    def chat():
        data = request.get_json(force=True, silent=True) or {}
        message = (data.get("message") or "").strip()
        if not message:
            return jsonify({"error": "field 'message' is required"}), 400
        result = agent.run(message)
        return jsonify(
            {
                "answer": result.answer,
                "sources": result.sources,
                "decision": {
                    "action": result.decision.action.value,
                    "reason": result.decision.reason,
                    "top_score": round(result.decision.top_score, 4),
                },
                "llm_backend": result.llm_backend,
            }
        )

    return app


def main() -> None:
    application = create_app()
    application.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        debug=bool(os.getenv("FLASK_DEBUG")),
    )


if __name__ == "__main__":
    main()
