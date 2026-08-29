# Quality Report - Household Emergency Assistant

## What Was Tested

The eval set contains 11 questions covering direct knowledge-base answers, retrieval-dependent questions, local tool calls, task-tool calls, fallback behavior, clarification behavior, and one deliberately difficult adjacent-domain question.

The chatbot is deterministic. It uses a rule-based router, a small mock knowledge base, two operational tools (`lookup_local_resource`, `create_household_task`), a retrieval threshold, and explicit traces for route, retrieval, tool calls, and final answer.

## Results

- Success rate: 10/11 = 90.9%
- Partial success: 0/11 = 0.0%
- Failure rate: 1/11 = 9.1%
- Groundedness good rate: 10/11 = 90.9%
- Average latency: 1 ms
- Top error types: {"none": 10, "wrong_retrieval": 1}

## Where The System Works Well

- Direct single-topic preparedness questions route to RAG and retrieve the intended chunk.
- Dynamic local questions with explicit location and resource type use the tool instead of static retrieval.
- Broad or incomplete questions route to clarification instead of making unsupported tool calls.
- Out-of-domain factual questions with no matching chunk trigger fallback.

## Where The System Works Poorly

- Adjacent-domain questions can pass the retrieval threshold because they share words with valid emergency documents. The hospital-routing case is the clearest example.
- The router is keyword-based, so it cannot understand subtle intent or distinguish all local-resource questions from general guidance.
- The knowledge base is tiny and single-chunk retrieval cannot support complex multi-part emergency planning questions.

## 3 Main Problems

1. Wrong retrieval on adjacent-domain questions: the system can answer from a related evacuation chunk even when the user asks for unsupported hospital routing.
2. Weak intent classification: simple keyword routing works for the eval set, but it would confuse more natural phrasing, mixed intents, or questions that mention both tools and policy.
3. Limited context depth: the system retrieves only a small number of chunks and builds answers from the top chunk, so multi-document synthesis is not evaluated or supported well.

## Next Steps

- Add stricter fallback logic with a retrieval confidence margin and an unsupported-topic classifier.
- Add metadata filters by document type and route before retrieval to reduce false positives.
- Evaluate citation correctness separately from answer correctness.
- Add more ambiguous and multi-hop cases to the eval set.
- Replace mock latency with real timing once an LLM or external API is connected.

## Cases Needing Review

- Case 10: `wrong_retrieval` - The system answered from a related chunk, but the expected behavior was to refuse or retrieve a more specific source.

## Wrong Retrieval Detail

- Case 10 retrieved `evacuation_plan_chunk_002, pets_service_animals_chunk_003` for: I need evacuation route hospital guidance. Where should I go?
