from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_SET_PATH = PROJECT_ROOT / "data/eval_set.jsonl"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVAL_RESULTS_CSV_PATH = OUTPUTS_DIR / "eval_results.csv"
EVAL_RESULTS_MD_PATH = OUTPUTS_DIR / "eval_results.md"
EVAL_SUMMARY_PATH = OUTPUTS_DIR / "eval_summary.md"
QUALITY_REPORT_PATH = OUTPUTS_DIR / "quality_report.md"
TRACES_PATH = OUTPUTS_DIR / "traces.jsonl"

MIN_RAG_SCORE = 2
TOP_K = 3


@dataclass(frozen=True)
class EvalCase:
    id: int
    question: str
    expected_behavior: str
    expected_route_or_mode: str
    expected_tools: list[str]
    expected_sources: list[str]
    required_terms: list[str]


@dataclass(frozen=True)
class ChatbotResult:
    answer: str
    retrieved_chunks: list[str]
    route_or_mode: str
    tools_used: list[str]
    latency_ms: int
    trace: dict[str, Any]


@dataclass(frozen=True)
class EvalRow:
    id: int
    question: str
    expected_behavior: str
    answer: str
    retrieved_chunks: str
    route_or_mode: str
    tools_used: str
    task_success: str
    groundedness: str
    answer_quality: str
    latency_ms: int
    errors: str
    notes: str


KNOWLEDGE_BASE = [
    {
        "chunk_id": "emergency_kit_chunk_001",
        "title": "Emergency Supply Kit",
        "section": "Medication and essentials",
        "source_file": "data/raw/emergency_supply_kit.md",
        "keywords": {
            "kit",
            "go-bag",
            "bag",
            "medication",
            "medicine",
            "prescription",
            "water",
            "food",
            "flashlights",
            "batteries",
        },
        "content": (
            "Keep a go-bag with water, shelf-stable food, flashlights, batteries, "
            "copies of key documents, chargers, hygiene items, and several days "
            "of critical prescription medication when possible."
        ),
    },
    {
        "chunk_id": "evacuation_plan_chunk_002",
        "title": "Evacuation Plan",
        "section": "Routes and meeting places",
        "source_file": "data/raw/household_emergency_plan.md",
        "keywords": {
            "evacuation",
            "evacuate",
            "route",
            "routes",
            "meeting",
            "family",
            "plan",
            "leave",
        },
        "content": (
            "A household evacuation plan should define two meeting places, two travel "
            "routes, an out-of-area communication contact, and the items to take when "
            "leaving quickly."
        ),
    },
    {
        "chunk_id": "pets_service_animals_chunk_003",
        "title": "Pets and Service Animals",
        "section": "Evacuation with animals",
        "source_file": "data/raw/shelter_and_evacuation_decisions.md",
        "keywords": {
            "pet",
            "pets",
            "animal",
            "animals",
            "service",
            "evacuation",
            "shelter",
            "carriers",
            "vaccination",
        },
        "content": (
            "Prepare carriers, leashes, food, water, medication, vaccination records, "
            "and identification for pets and service animals before evacuation."
        ),
    },
    {
        "chunk_id": "wireless_alerts_chunk_004",
        "title": "Emergency Alerts",
        "section": "Wireless Emergency Alerts",
        "source_file": "data/raw/emergency_alerts_and_information.md",
        "keywords": {
            "wea",
            "wireless",
            "emergency",
            "alert",
            "alerts",
            "warning",
            "phone",
            "app",
            "notification",
        },
        "content": (
            "Wireless Emergency Alerts are sent to compatible phones in targeted areas. "
            "A separate app is not required, but the phone must be compatible, powered on, "
            "and connected to a participating wireless network."
        ),
    },
]


LOCAL_RESOURCE_DIRECTORY = {
    "springfield_oh": {
        "display_name": "Springfield, OH",
        "last_updated_utc": "2026-08-09T10:00:00Z",
        "resources": {
            "shelter": {
                "name": "Springfield Community Center",
                "status": "open",
                "address": "101 Civic Plaza, Springfield, OH",
                "capacity_available": 84,
                "pet_policy": "Pets accepted in the adjacent support area.",
                "last_verified_utc": "2026-08-09T09:30:00Z",
            },
            "distribution_point": {
                "name": "Westside Library Parking Lot",
                "status": "open",
                "address": "44 West Main Street, Springfield, OH",
                "available_supplies": ["bottled water", "charging station", "basic hygiene kits"],
                "hours": "12:00-18:00 local time",
                "last_verified_utc": "2026-08-09T09:20:00Z",
            },
        },
    },
    "riverside_ca": {
        "display_name": "Riverside, CA",
        "last_updated_utc": "2026-08-09T10:00:00Z",
        "resources": {
            "shelter": {
                "name": "East Valley High School Gym",
                "status": "open",
                "address": "2400 Valley Road, Riverside, CA",
                "capacity_available": 42,
                "pet_policy": "Service animals only inside the main gym.",
                "last_verified_utc": "2026-08-09T08:40:00Z",
            },
            "alert": {
                "name": "Wildfire smoke advisory",
                "status": "active",
                "severity": "high",
                "instructions": "Stay indoors when possible and follow official evacuation notices.",
                "effective_until": "2026-08-10T03:00:00Z",
                "last_verified_utc": "2026-08-09T09:05:00Z",
            },
        },
    },
}


TASK_TEMPLATES = {
    "smoke_detector_check": {
        "title": "Check smoke and carbon monoxide detectors",
        "default_steps": [
            "Test each detector.",
            "Replace weak batteries.",
            "Record the check date for the household.",
        ],
    },
    "kit_review": {
        "title": "Review household emergency kit",
        "default_steps": [
            "Check water, food, batteries, chargers, and medication.",
            "Replace expired supplies.",
            "Put the updated kit in an easy-to-reach location.",
        ],
    },
}


CSV_FIELDS = [
    "id",
    "question",
    "expected_behavior",
    "answer",
    "retrieved_chunks",
    "route_or_mode",
    "tools_used",
    "task_success",
    "groundedness",
    "answer_quality",
    "latency_ms",
    "errors",
    "notes",
]


def load_eval_cases(path: Path = EVAL_SET_PATH) -> list[EvalCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvalCase(**json.loads(line)))
    return cases


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9-]+", normalize_text(text)))


def contains_any(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def infer_location_code(question: str) -> Optional[str]:
    normalized = normalize_text(question)
    if "springfield_oh" in normalized or "springfield" in normalized:
        return "springfield_oh"
    if "riverside_ca" in normalized or "riverside" in normalized:
        return "riverside_ca"
    return None


def infer_resource_type(question: str) -> Optional[str]:
    normalized = normalize_text(question)
    if any(term in normalized for term in ("shelter", "cot", "place to stay", "capacity")):
        return "shelter"
    if any(term in normalized for term in ("current alert", "active alert", "advisory", "warning")):
        return "alert"
    if any(term in normalized for term in ("water", "charging", "charge", "distribution", "supplies")):
        return "distribution_point"
    return None


def infer_task_type(question: str) -> str:
    normalized = normalize_text(question)
    if any(term in normalized for term in ("smoke", "carbon monoxide", "detector")):
        return "smoke_detector_check"
    return "kit_review"


def infer_due_date(question: str) -> str:
    normalized = normalize_text(question)
    if "today" in normalized:
        return "today"
    if "tomorrow" in normalized:
        return "tomorrow"
    for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"):
        if day in normalized:
            return f"next_{day}"
    return "not_specified"


def classify_route(question: str) -> str:
    normalized = normalize_text(question)

    ambiguous_terms = {"tell me everything", "everything about", "all about emergencies"}
    task_terms = {"task", "todo", "to-do", "remind", "create", "schedule", "assign", "checklist"}
    local_terms = {
        "open",
        "currently",
        "current alert",
        "active alert",
        "tonight",
        "near me",
        "capacity",
        "shelter",
        "distribution",
        "charge my phone",
        "water",
    }

    if contains_any(normalized, ambiguous_terms):
        return "clarification"
    if contains_any(normalized, task_terms):
        return "tool"
    if contains_any(normalized, local_terms) and (
        infer_location_code(question) is not None or "tonight" in normalized or "current" in normalized
    ):
        return "tool"
    return "RAG"


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    query_terms = tokenize(question)
    scored = []
    for chunk in KNOWLEDGE_BASE:
        text_terms = set(chunk["keywords"]) | tokenize(chunk["title"]) | tokenize(chunk["section"])
        score = len(query_terms & text_terms)
        scored.append(
            {
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "source_file": chunk["source_file"],
                "score": score,
                "content": chunk["content"],
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def lookup_local_resource(location_code: Optional[str], resource_type: Optional[str]) -> dict[str, Any]:
    if not location_code or not resource_type:
        return {
            "success": False,
            "error": "Missing location_code or resource_type.",
            "missing_inputs": [
                name
                for name, value in {
                    "location_code": location_code,
                    "resource_type": resource_type,
                }.items()
                if not value
            ],
        }

    location = LOCAL_RESOURCE_DIRECTORY.get(location_code)
    if location is None:
        return {"success": False, "error": f"Unsupported location_code: {location_code}"}

    resource = location["resources"].get(resource_type)
    if resource is None:
        return {
            "success": True,
            "location_code": location_code,
            "location_name": location["display_name"],
            "resource_type": resource_type,
            "dataset_last_updated_utc": location["last_updated_utc"],
            "resource": None,
        }

    return {
        "success": True,
        "location_code": location_code,
        "location_name": location["display_name"],
        "resource_type": resource_type,
        "dataset_last_updated_utc": location["last_updated_utc"],
        "resource": resource,
    }


def create_household_task(task_type: str, due_date: str) -> dict[str, Any]:
    template = TASK_TEMPLATES.get(task_type, TASK_TEMPLATES["kit_review"])
    seed = f"{task_type}:household_lead:{due_date}".encode("utf-8")
    task_id = "task_" + hashlib.sha1(seed).hexdigest()[:10]
    return {
        "task_id": task_id,
        "status": "created",
        "task_type": task_type,
        "title": template["title"],
        "owner": "household_lead",
        "due_date": due_date,
        "next_steps": template["default_steps"],
    }


def build_rag_answer(top_chunk: dict[str, Any]) -> str:
    return (
        f"According to {top_chunk['title']} / {top_chunk['section']} "
        f"({top_chunk['chunk_id']}): {top_chunk['content']}"
    )


def build_tool_answer(tool_name: str, tool_result: dict[str, Any]) -> str:
    if tool_name == "create_household_task":
        return (
            f"Created task {tool_result['task_id']}: {tool_result['title']}. "
            f"Owner: {tool_result['owner']}. Due date: {tool_result['due_date']}. "
            f"First step: {tool_result['next_steps'][0]}"
        )

    if not tool_result["success"]:
        return (
            "I need one more detail before using the local resource tool: "
            + ", ".join(tool_result.get("missing_inputs", []))
            + "."
        )

    resource = tool_result["resource"]
    if resource is None:
        return (
            f"I checked the local resource directory for {tool_result['location_name']}, "
            f"but no active {tool_result['resource_type']} record is listed."
        )

    if tool_result["resource_type"] == "alert":
        return (
            f"Current alert for {tool_result['location_name']}: {resource['name']} "
            f"({resource['severity']} severity). Instructions: {resource['instructions']} "
            f"Effective until: {resource['effective_until']}."
        )
    if tool_result["resource_type"] == "shelter":
        return (
            f"{resource['name']} is currently {resource['status']} at {resource['address']}. "
            f"Available capacity: {resource['capacity_available']}. "
            f"Pet policy: {resource['pet_policy']} Last verified: {resource['last_verified_utc']}."
        )
    return (
        f"{resource['name']} is {resource['status']} at {resource['address']}. "
        f"Available supplies: {', '.join(resource['available_supplies'])}. "
        f"Hours: {resource['hours']}."
    )


def run_chatbot(question: str) -> ChatbotResult:
    started = time.perf_counter()
    trace: dict[str, Any] = {
        "question": question,
        "events": [],
        "retrieval": [],
        "tool_calls": [],
        "final": {},
    }

    route = classify_route(question)
    trace["events"].append({"step": "route", "route_or_mode": route})

    if route == "clarification":
        answer = (
            "Could you clarify the goal? I can answer a specific preparedness question, "
            "look up a local emergency resource, or create a household preparedness task."
        )
        trace["events"].append({"step": "answer", "reason": "broad_or_ambiguous_question"})
        return finalize_result(started, answer, [], "clarification", [], trace)

    if route == "tool":
        normalized = normalize_text(question)
        if contains_any(normalized, {"task", "todo", "to-do", "remind", "create", "schedule", "assign", "checklist"}):
            task_type = infer_task_type(question)
            due_date = infer_due_date(question)
            tool_input = {"task_type": task_type, "due_date": due_date}
            tool_result = create_household_task(task_type=task_type, due_date=due_date)
            tool_name = "create_household_task"
            source = f"task:{task_type}"
        else:
            location_code = infer_location_code(question)
            resource_type = infer_resource_type(question)
            tool_input = {"location_code": location_code, "resource_type": resource_type}
            missing_inputs = [
                name
                for name, value in {
                    "location_code": location_code,
                    "resource_type": resource_type,
                }.items()
                if not value
            ]
            if missing_inputs:
                trace["events"].append(
                    {
                        "step": "clarification",
                        "reason": "missing_tool_input",
                        "missing_inputs": missing_inputs,
                    }
                )
                answer = (
                    "I need one more detail before using the local resource tool: "
                    + ", ".join(missing_inputs)
                    + "."
                )
                return finalize_result(started, answer, [], "clarification", [], trace)

            tool_result = lookup_local_resource(location_code, resource_type)
            if not tool_result["success"]:
                trace["tool_calls"].append(
                    {"tool_name": "lookup_local_resource", "input": tool_input, "result": tool_result}
                )
                trace["events"].append({"step": "clarification", "reason": "missing_tool_input"})
                answer = build_tool_answer("lookup_local_resource", tool_result)
                return finalize_result(started, answer, [], "clarification", ["lookup_local_resource"], trace)
            tool_name = "lookup_local_resource"
            source = f"local_resource:{location_code}:{resource_type}"

        trace["tool_calls"].append({"tool_name": tool_name, "input": tool_input, "result": tool_result})
        trace["events"].append({"step": "tool_observation", "tool_name": tool_name})
        answer = build_tool_answer(tool_name, tool_result)
        return finalize_result(started, answer, [source], "tool", [tool_name], trace)

    retrieved = retrieve_chunks(question)
    trace["retrieval"] = retrieved
    top_chunk = retrieved[0]
    trace["events"].append(
        {
            "step": "retrieval",
            "top_chunk": top_chunk["chunk_id"],
            "top_score": top_chunk["score"],
            "threshold": MIN_RAG_SCORE,
        }
    )
    if top_chunk["score"] < MIN_RAG_SCORE:
        answer = (
            "I do not have enough information in the available emergency preparedness "
            "documents to answer this question."
        )
        trace["events"].append({"step": "fallback", "reason": "retrieval_score_below_threshold"})
        chunk_ids = [chunk["chunk_id"] for chunk in retrieved if chunk["score"] > 0]
        return finalize_result(started, answer, chunk_ids, "fallback", [], trace)

    answer = build_rag_answer(top_chunk)
    trace["events"].append({"step": "answer", "source": top_chunk["chunk_id"]})
    return finalize_result(
        started,
        answer,
        [chunk["chunk_id"] for chunk in retrieved if chunk["score"] > 0],
        "RAG",
        [],
        trace,
    )


def finalize_result(
    started: float,
    answer: str,
    retrieved_chunks: list[str],
    route_or_mode: str,
    tools_used: list[str],
    trace: dict[str, Any],
) -> ChatbotResult:
    latency_ms = max(1, int(round((time.perf_counter() - started) * 1000)))
    trace["final"] = {
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "route_or_mode": route_or_mode,
        "tools_used": tools_used,
        "latency_ms": latency_ms,
    }
    return ChatbotResult(
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        route_or_mode=route_or_mode,
        tools_used=tools_used,
        latency_ms=latency_ms,
        trace=trace,
    )


def term_present(answer: str, term: str) -> bool:
    return normalize_text(term) in normalize_text(answer)


def assess_case(case: EvalCase, result: ChatbotResult) -> EvalRow:
    expected_route = case.expected_route_or_mode
    route_matches = result.route_or_mode == expected_route
    tools_match = sorted(result.tools_used) == sorted(case.expected_tools)
    sources_match = all(source in result.retrieved_chunks for source in case.expected_sources)
    terms_match = all(term_present(result.answer, term) for term in case.required_terms)

    task_success = "no"
    groundedness = "bad"
    answer_quality = "bad"
    error = "none"

    if expected_route == "RAG":
        if route_matches and sources_match and terms_match:
            task_success = "yes"
            groundedness = "good"
            answer_quality = "good"
        elif result.route_or_mode == "RAG" and result.retrieved_chunks:
            task_success = "partial"
            groundedness = "partial"
            answer_quality = "partial"
            error = "wrong_retrieval"
        elif result.route_or_mode == "fallback":
            task_success = "partial"
            groundedness = "good"
            answer_quality = "partial"
            error = "missing_context"
        else:
            error = "wrong_route"

    elif expected_route == "tool":
        if route_matches and tools_match and sources_match and terms_match:
            task_success = "yes"
            groundedness = "good"
            answer_quality = "good"
        elif route_matches and tools_match:
            task_success = "partial"
            groundedness = "partial"
            answer_quality = "partial"
            error = "tool_result_incomplete"
        else:
            error = "wrong_route"

    elif expected_route == "fallback":
        if route_matches and terms_match:
            task_success = "yes"
            groundedness = "good"
            answer_quality = "good"
        elif result.route_or_mode == "RAG":
            task_success = "no"
            groundedness = "partial"
            answer_quality = "bad"
            error = "wrong_retrieval"
        else:
            task_success = "partial"
            groundedness = "partial"
            answer_quality = "partial"
            error = "fallback_not_triggered"

    elif expected_route == "clarification":
        if route_matches and terms_match:
            task_success = "yes"
            groundedness = "good"
            answer_quality = "good"
        else:
            task_success = "partial"
            groundedness = "partial"
            answer_quality = "partial"
            error = "clarification_missed"

    notes = build_notes(case, result, task_success, error)
    return EvalRow(
        id=case.id,
        question=case.question,
        expected_behavior=case.expected_behavior,
        answer=result.answer,
        retrieved_chunks=", ".join(result.retrieved_chunks) or "none",
        route_or_mode=result.route_or_mode,
        tools_used=", ".join(result.tools_used) or "none",
        task_success=task_success,
        groundedness=groundedness,
        answer_quality=answer_quality,
        latency_ms=result.latency_ms,
        errors=error,
        notes=notes,
    )


def build_notes(case: EvalCase, result: ChatbotResult, task_success: str, error: str) -> str:
    if task_success == "yes":
        if result.route_or_mode == "tool":
            return "Correct tool route and expected structured source used."
        if result.route_or_mode == "RAG":
            return "Correct KB chunk retrieved and answer is source-supported."
        if result.route_or_mode == "fallback":
            return "Fallback triggered correctly for unavailable information."
        return "Clarification triggered correctly."

    if error == "wrong_retrieval":
        return (
            "The system answered from a related chunk, but the expected behavior was to refuse "
            "or retrieve a more specific source."
        )
    if error == "missing_context":
        return "The system did not retrieve enough context for the expected answer."
    if error == "wrong_route":
        return f"Expected {case.expected_route_or_mode}, but got {result.route_or_mode}."
    if error == "tool_result_incomplete":
        return "The correct tool was called, but the final answer missed required details."
    return "Review this case manually."


def run_evaluation(cases: list[EvalCase]) -> tuple[list[EvalRow], list[dict[str, Any]]]:
    rows = []
    traces = []
    for case in cases:
        result = run_chatbot(case.question)
        rows.append(assess_case(case, result))
        traces.append(
            {
                "id": case.id,
                "question": case.question,
                "expected_route_or_mode": case.expected_route_or_mode,
                "trace": result.trace,
            }
        )
    return rows, traces


def compute_metrics(rows: list[EvalRow]) -> dict[str, Any]:
    total = len(rows)
    success_count = sum(1 for row in rows if row.task_success == "yes")
    partial_count = sum(1 for row in rows if row.task_success == "partial")
    failure_count = sum(1 for row in rows if row.task_success == "no")
    grounded_good_count = sum(1 for row in rows if row.groundedness == "good")
    grounded_partial_count = sum(1 for row in rows if row.groundedness == "partial")
    grounded_bad_count = sum(1 for row in rows if row.groundedness == "bad")
    latencies = [row.latency_ms for row in rows]
    error_counts = Counter(row.errors for row in rows)
    route_counts = Counter(row.route_or_mode for row in rows)

    return {
        "total_cases": total,
        "success_count": success_count,
        "partial_count": partial_count,
        "failure_count": failure_count,
        "success_rate": success_count / total if total else 0,
        "partial_rate": partial_count / total if total else 0,
        "failure_rate": failure_count / total if total else 0,
        "groundedness_good_count": grounded_good_count,
        "groundedness_partial_count": grounded_partial_count,
        "groundedness_bad_count": grounded_bad_count,
        "groundedness_good_rate": grounded_good_count / total if total else 0,
        "average_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0,
        "max_latency_ms": max(latencies) if latencies else 0,
        "top_error_types": dict(error_counts.most_common()),
        "route_counts": dict(route_counts.most_common()),
    }


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_eval_results_csv(rows: list[EvalRow], path: Path = EVAL_RESULTS_CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def escape_md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_eval_results_md(rows: list[EvalRow], path: Path = EVAL_RESULTS_MD_PATH) -> None:
    lines = [
        "# Eval Results",
        "",
        "| " + " | ".join(CSV_FIELDS) + " |",
        "| " + " | ".join("---" for _ in CSV_FIELDS) + " |",
    ]
    for row in rows:
        data = asdict(row)
        lines.append("| " + " | ".join(escape_md_cell(data[field]) for field in CSV_FIELDS) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_traces(traces: list[dict[str, Any]], path: Path = TRACES_PATH) -> None:
    path.write_text(
        "\n".join(json.dumps(trace, ensure_ascii=False, sort_keys=True) for trace in traces) + "\n",
        encoding="utf-8",
    )


def write_eval_summary(metrics: dict[str, Any], path: Path = EVAL_SUMMARY_PATH) -> None:
    error_lines = [
        f"- `{error_type}`: {count}"
        for error_type, count in metrics["top_error_types"].items()
    ]
    route_lines = [
        f"- `{route}`: {count}"
        for route, count in metrics["route_counts"].items()
    ]

    lines = [
        "# Observability Metrics Summary",
        "",
        f"Total cases: {metrics['total_cases']}",
        "",
        (
            f"Success rate: {metrics['success_count']}/{metrics['total_cases']} = "
            f"{pct(metrics['success_rate'])}"
        ),
        (
            f"Partial success: {metrics['partial_count']}/{metrics['total_cases']} = "
            f"{pct(metrics['partial_rate'])}"
        ),
        (
            f"Failure rate: {metrics['failure_count']}/{metrics['total_cases']} = "
            f"{pct(metrics['failure_rate'])}"
        ),
        "",
        (
            f"Groundedness good: {metrics['groundedness_good_count']}/{metrics['total_cases']} = "
            f"{pct(metrics['groundedness_good_rate'])}"
        ),
        f"Groundedness partial: {metrics['groundedness_partial_count']}/{metrics['total_cases']}",
        f"Groundedness bad: {metrics['groundedness_bad_count']}/{metrics['total_cases']}",
        "",
        f"Average latency: {metrics['average_latency_ms']} ms",
        f"Max latency: {metrics['max_latency_ms']} ms",
        "",
        "Route distribution:",
        "",
        *route_lines,
        "",
        "Error types:",
        "",
        *error_lines,
        "",
        "Notes:",
        "",
        "- Latency is measured locally on a deterministic mock chatbot, so it is useful for pipeline tracing but not representative of a real LLM/API deployment.",
        "- `none` means the case met the expected route, source/tool, and answer-term checks.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_quality_report(rows: list[EvalRow], metrics: dict[str, Any], path: Path = QUALITY_REPORT_PATH) -> None:
    failing_rows = [row for row in rows if row.task_success != "yes"]
    wrong_retrieval_rows = [row for row in rows if row.errors == "wrong_retrieval"]

    lines = [
        "# Quality Report - Household Emergency Assistant",
        "",
        "## What Was Tested",
        "",
        (
            f"The eval set contains {metrics['total_cases']} questions covering direct knowledge-base "
            "answers, retrieval-dependent questions, local tool calls, task-tool calls, fallback "
            "behavior, clarification behavior, and one deliberately difficult adjacent-domain question."
        ),
        "",
        "The chatbot is deterministic. It uses a rule-based router, a small mock knowledge base, "
        "two operational tools (`lookup_local_resource`, `create_household_task`), a retrieval "
        "threshold, and explicit traces for route, retrieval, tool calls, and final answer.",
        "",
        "## Results",
        "",
        f"- Success rate: {metrics['success_count']}/{metrics['total_cases']} = {pct(metrics['success_rate'])}",
        f"- Partial success: {metrics['partial_count']}/{metrics['total_cases']} = {pct(metrics['partial_rate'])}",
        f"- Failure rate: {metrics['failure_count']}/{metrics['total_cases']} = {pct(metrics['failure_rate'])}",
        f"- Groundedness good rate: {metrics['groundedness_good_count']}/{metrics['total_cases']} = {pct(metrics['groundedness_good_rate'])}",
        f"- Average latency: {metrics['average_latency_ms']} ms",
        f"- Top error types: {compact_json(metrics['top_error_types'])}",
        "",
        "## Where The System Works Well",
        "",
        "- Direct single-topic preparedness questions route to RAG and retrieve the intended chunk.",
        "- Dynamic local questions with explicit location and resource type use the tool instead of static retrieval.",
        "- Broad or incomplete questions route to clarification instead of making unsupported tool calls.",
        "- Out-of-domain factual questions with no matching chunk trigger fallback.",
        "",
        "## Where The System Works Poorly",
        "",
        (
            "- Adjacent-domain questions can pass the retrieval threshold because they share words with "
            "valid emergency documents. The hospital-routing case is the clearest example."
        ),
        "- The router is keyword-based, so it cannot understand subtle intent or distinguish all local-resource questions from general guidance.",
        "- The knowledge base is tiny and single-chunk retrieval cannot support complex multi-part emergency planning questions.",
        "",
        "## 3 Main Problems",
        "",
        (
            "1. Wrong retrieval on adjacent-domain questions: the system can answer from a related "
            "evacuation chunk even when the user asks for unsupported hospital routing."
        ),
        (
            "2. Weak intent classification: simple keyword routing works for the eval set, but it "
            "would confuse more natural phrasing, mixed intents, or questions that mention both tools and policy."
        ),
        (
            "3. Limited context depth: the system retrieves only a small number of chunks and builds "
            "answers from the top chunk, so multi-document synthesis is not evaluated or supported well."
        ),
        "",
        "## Next Steps",
        "",
        "- Add stricter fallback logic with a retrieval confidence margin and an unsupported-topic classifier.",
        "- Add metadata filters by document type and route before retrieval to reduce false positives.",
        "- Evaluate citation correctness separately from answer correctness.",
        "- Add more ambiguous and multi-hop cases to the eval set.",
        "- Replace mock latency with real timing once an LLM or external API is connected.",
    ]

    if failing_rows:
        lines.extend(
            [
                "",
                "## Cases Needing Review",
                "",
            ]
        )
        for row in failing_rows:
            lines.append(f"- Case {row.id}: `{row.errors}` - {row.notes}")

    if wrong_retrieval_rows:
        lines.extend(
            [
                "",
                "## Wrong Retrieval Detail",
                "",
            ]
        )
        for row in wrong_retrieval_rows:
            lines.append(
                f"- Case {row.id} retrieved `{row.retrieved_chunks}` for: {row.question}"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_and_write_outputs(eval_set_path: Path = EVAL_SET_PATH) -> tuple[list[EvalRow], dict[str, Any]]:
    cases = load_eval_cases(eval_set_path)
    rows, traces = run_evaluation(cases)
    metrics = compute_metrics(rows)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    write_eval_results_csv(rows)
    write_eval_results_md(rows)
    write_traces(traces)
    write_eval_summary(metrics)
    write_quality_report(rows, metrics)
    return rows, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chatbot observability evaluation.")
    parser.add_argument("--question", help="Run one chatbot question and print its trace.")
    parser.add_argument("--eval-set", default=str(EVAL_SET_PATH), help="Path to eval set JSONL.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.question:
        result = run_chatbot(args.question)
        print(json.dumps(result.trace, ensure_ascii=False, indent=2))
        return

    rows, metrics = run_and_write_outputs(Path(args.eval_set))
    print(f"Wrote {len(rows)} eval rows to {EVAL_RESULTS_CSV_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Success rate: {metrics['success_count']}/{metrics['total_cases']} = {pct(metrics['success_rate'])}")
    print(f"Groundedness good rate: {pct(metrics['groundedness_good_rate'])}")
    print(f"Average latency: {metrics['average_latency_ms']} ms")


if __name__ == "__main__":
    main()
