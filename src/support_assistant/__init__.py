"""Nimbus Support Assistant — a production-shaped RAG + agentic customer-support system.

Public API:
    build_agent(...)      -> SupportAgent ready to answer queries
    SupportAgent.run(q)   -> AgentResult (answer, sources, decision trace)
"""
from .agent import Action, AgentDecision, AgentResult, SupportAgent
from .pipeline import build_agent

__all__ = ["build_agent", "SupportAgent", "AgentResult", "AgentDecision", "Action"]
__version__ = "0.1.0"
