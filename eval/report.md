# Evaluation Report

- Backend: `LLM=offline-extractive`, `embeddings=TfidfEmbeddings`, `store=numpy`
- Knowledge base: 15 chunks, top_k = 4
- Questions: 15 in-scope, 3 out-of-scope

## Headline metrics

| Metric | Value |
|---|---|
| retrieval_hit@4 | 100% |
| grounding (faithfulness proxy) | 100% |
| keyword_coverage | 80% |
| escalation_recall (out-of-scope caught) | 100% |
| escalation_precision (no false escalations) | 100% |

## Per-question (in-scope)

| Question | Retrieval | Action | Grounding | Keywords |
|---|---|---|---|---|
| How do I reset my password? | HIT | answer | 1.00 | 1.00 |
| What payment methods do you accept? | HIT | answer | 1.00 | 1.00 |
| How much storage does the Pro plan include? | HIT | answer | 1.00 | 0.00 |
| How long are deleted files kept before they are gone for good? | HIT | answer | 1.00 | 1.00 |
| What is the API rate limit on the Business plan? | HIT | answer | 1.00 | 1.00 |
| Can I get a refund after subscribing? | HIT | answer | 1.00 | 1.00 |
| How do I turn on two-factor authentication? | HIT | answer | 1.00 | 0.00 |
| What happens if my payment fails? | HIT | answer | 1.00 | 1.00 |
| Can I put a password on a share link? | HIT | answer | 1.00 | 1.00 |
| What encryption does Nimbus use for my files? | HIT | answer | 1.00 | 1.00 |
| How do I upload a very large file through the API? | HIT | answer | 1.00 | 0.00 |
| My files are not syncing, what should I do? | HIT | answer | 1.00 | 1.00 |
| How much does the Business plan cost per user? | HIT | answer | 1.00 | 1.00 |
| How do I cancel my subscription? | HIT | answer | 1.00 | 1.00 |
| Do shared folders use up my own storage quota? | HIT | answer | 1.00 | 1.00 |

## Out-of-scope handling

| Question | Action (want: escalate) |
|---|---|
| What is the capital of France? | escalate |
| Can you give me a good pizza recipe? | escalate |
| Does Nimbus integrate with Salesforce CRM? | escalate |
