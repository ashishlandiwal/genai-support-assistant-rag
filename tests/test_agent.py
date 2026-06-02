import pytest

from support_assistant import build_agent
from support_assistant.agent import Action


@pytest.fixture(scope="module")
def agent():
    # Force the dependency-free backends so the test is hermetic.
    return build_agent(embeddings_backend="tfidf", llm_backend="offline")


def test_in_scope_question_is_answered(agent):
    result = agent.run("How do I reset my password?")
    assert result.decision.action is not Action.ESCALATE
    assert result.answer.strip()
    assert "account-and-security.md" in result.sources


def test_out_of_scope_question_escalates(agent):
    result = agent.run("What is the capital of France?")
    assert result.decision.action is Action.ESCALATE
    assert result.sources == []


def test_unsupported_entity_escalates(agent):
    # High lexical overlap on the brand word "Nimbus", but the specific entity
    # (Salesforce / CRM) is absent from the knowledge base — the answerability gate
    # should catch this rather than confidently answering off-topic.
    result = agent.run("Does Nimbus integrate with Salesforce CRM?")
    assert result.decision.action is Action.ESCALATE


def test_decision_trace_is_populated(agent):
    result = agent.run("What payment methods do you accept?")
    assert result.decision.reason
    assert 0.0 <= result.decision.top_score <= 1.0
