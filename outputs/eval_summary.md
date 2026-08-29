# Observability Metrics Summary

Total cases: 11

Success rate: 10/11 = 90.9%
Partial success: 0/11 = 0.0%
Failure rate: 1/11 = 9.1%

Groundedness good: 10/11 = 90.9%
Groundedness partial: 1/11
Groundedness bad: 0/11

Average latency: 1 ms
Max latency: 1 ms

Route distribution:

- `RAG`: 5
- `tool`: 3
- `clarification`: 2
- `fallback`: 1

Error types:

- `none`: 10
- `wrong_retrieval`: 1

Notes:

- Latency is measured locally on a deterministic mock chatbot, so it is useful for pipeline tracing but not representative of a real LLM/API deployment.
- `none` means the case met the expected route, source/tool, and answer-term checks.
