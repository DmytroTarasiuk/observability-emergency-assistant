# Observability And Evaluation Layer

This standalone project adds a minimal observability and quality evaluation layer
for a household emergency preparedness chatbot.

The goal is not to build a perfect chatbot. The goal is to make the chatbot
observable: run a fixed eval set, collect traces, store results in a structured
table, calculate metrics, and write a short quality report that explains what
works and what fails.

No OpenAI key and no third-party packages are required.

## What Is Evaluated

Domain area: household emergency preparedness assistant.

The chatbot supports four modes:

| Mode | Purpose |
|---|---|
| `RAG` | Answer from a small mock emergency knowledge base |
| `tool` | Use a mock local resource lookup or task creation tool |
| `fallback` | Say the available documents do not contain enough information |
| `clarification` | Ask for missing details before acting |

The eval set contains 11 test questions covering:

- simple knowledge-base questions;
- questions requiring retrieval;
- a case where retrieval can choose a related but wrong chunk;
- fallback for unavailable information;
- local-resource tool usage;
- task-tool usage;
- broad or incomplete questions requiring clarification.

The eval set is stored in:

```text
data/eval_set.jsonl
```

## How To Run

Run the full evaluation:

```bash
python3 scripts/run_evaluation.py
```

Run a single question and print its trace:

```bash
python3 scripts/run_evaluation.py --question "Which shelter is open tonight?"
```

Use another eval set file:

```bash
python3 scripts/run_evaluation.py --eval-set data/eval_set.jsonl
```

## Eval Table

The main result table is written to:

```text
outputs/eval_results.csv
```

A Markdown copy is also written to:

```text
outputs/eval_results.md
```

Each row contains all required columns:

| Column | Meaning |
|---|---|
| `id` | Eval case number |
| `question` | User question |
| `expected_behavior` | What the chatbot should do |
| `answer` | Actual answer |
| `retrieved_chunks` | Chunks or structured sources used |
| `route_or_mode` | `RAG`, `tool`, `fallback`, or `clarification` |
| `tools_used` | Tool names, or `none` |
| `task_success` | `yes`, `partial`, or `no` |
| `groundedness` | `good`, `partial`, or `bad` |
| `answer_quality` | `good`, `partial`, or `bad` |
| `latency_ms` | Local execution latency |
| `errors` | `none`, `wrong_retrieval`, `missing_context`, etc. |
| `notes` | Short reviewer comment |

## Observability Traces

Structured traces are written to:

```text
outputs/traces.jsonl
```

Each trace records:

- route decision;
- retrieval scores and retrieved chunks;
- tool calls and tool inputs;
- tool observations;
- final answer;
- measured latency.

This is the minimal observability layer: it makes the system behavior inspectable
after the run instead of only showing final answers.

## Metrics

The metrics summary is written to:

```text
outputs/eval_summary.md
```

The script calculates:

| Metric | Formula |
|---|---|
| `total_cases` | Count of eval rows |
| `success_rate` | `task_success == yes` divided by total cases |
| `partial_rate` | `task_success == partial` divided by total cases |
| `failure_rate` | `task_success == no` divided by total cases |
| `groundedness_good_rate` | `groundedness == good` divided by total cases |
| `average_latency_ms` | Average measured local latency |
| `max_latency_ms` | Maximum measured local latency |
| `top_error_types` | Count of error labels |
| `route_counts` | Count of selected modes/routes |

Current generated result:

```text
Total cases: 11
Success rate: 10/11 = 90.9%
Groundedness good: 10/11 = 90.9%
Top error type besides none: wrong_retrieval
```

## Quality Report

The quality report is written to:

```text
outputs/quality_report.md
```

It explains:

- what was tested;
- aggregate results;
- where the system works well;
- where the system works poorly;
- 3 main problems;
- next improvements.

The main finding is that the chatbot performs well on direct KB questions, tool
questions with explicit inputs, fallback, and clarification. The key failure is
an adjacent-domain retrieval case: a hospital-routing question shares terms with
the evacuation chunk, so the system answers from related context instead of
saying it does not have hospital guidance.

## 3 Main Problems Found

1. Wrong retrieval on adjacent-domain questions.
2. Weak keyword-only intent classification.
3. Limited context depth because answers are built from the top retrieved chunk.

## Implementation Notes

The chatbot in `scripts/run_evaluation.py` is intentionally deterministic:

- routing is rule-based;
- retrieval is simple keyword overlap;
- tools use fixed mock data;
- evaluation labels are computed from expected route, expected tools, expected
  sources, and required answer terms.

This makes the observability layer easy to inspect and easy to grade. In a real
system, the same structure could wrap a real RAG pipeline, LangGraph workflow,
OpenAI model call, API tool, or database tool.

## Checklist

| Requirement | Where implemented |
|---|---|
| Eval set with 8-12 questions | `data/eval_set.jsonl` contains 11 questions |
| Full eval table | `outputs/eval_results.csv` and `outputs/eval_results.md` |
| Observability metrics | `outputs/eval_summary.md` |
| Quality report | `outputs/quality_report.md` |
| 3 main problems | README and `outputs/quality_report.md` |
| Structured traces | `outputs/traces.jsonl` |
