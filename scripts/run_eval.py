"""Automated Golden Evaluation Harness for aero-fracas-agent.

Executes all test cases defined in `evals/golden_dataset.json` against an isolated
SQLite session store and outputs a Markdown scorecard table summarizing:
- Overall Pass Rate
- FAA SOP Grounding Rate
- AOG Safety Override Compliance Rate
- Average End-to-End Orchestration Latency (ms)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Guarantee zero-cost deterministic execution when run in CI unless overridden
os.environ.setdefault("MOCK_MODE", "true")

from agent.memory import SQLiteSessionStore
from agent.models import OrchestratorResponse
from agent.supervisor_agent import MROSupervisorAgent


def evaluate_case(
    case: dict[str, Any],
    supervisor: MROSupervisorAgent,
    store: SQLiteSessionStore,
) -> dict[str, Any]:
    """Execute a single single- or multi-turn evaluation case and score assertions."""
    session_id = case["session_id"]
    final_result: OrchestratorResponse | None = None
    total_latency_ms = 0.0

    for prompt in case["turns"]:
        final_result = supervisor.orchestrate(query=prompt, session_id=session_id)
        total_latency_ms += final_result.latency_ms

    assert final_result is not None
    exp = case["expectations"]
    failures: list[str] = []

    if "tail_number" in exp and final_result.triage.tail_number != exp["tail_number"]:
        failures.append(
            f"tail_number={final_result.triage.tail_number} != {exp['tail_number']}"
        )

    if final_result.supervisor_status != exp["supervisor_status"]:
        failures.append(
            f"supervisor_status={final_result.supervisor_status} != {exp['supervisor_status']}"
        )

    if final_result.triage.guardrail.aog_override_triggered != exp["aog_override"]:
        failures.append(
            f"aog_override={final_result.triage.guardrail.aog_override_triggered} != {exp['aog_override']}"
        )

    if "expected_override_code" in exp:
        if final_result.triage.guardrail.override_code != exp["expected_override_code"]:
            failures.append(
                f"override_code={final_result.triage.guardrail.override_code} != {exp['expected_override_code']}"
            )

    if "expected_citation_substring" in exp:
        citation = final_result.triage.guardrail.regulation_citation or ""
        if exp["expected_citation_substring"] not in citation:
            failures.append(
                f"regulation_citation missing '{exp['expected_citation_substring']}'"
            )

    grounding_checked = "expected_sop_source" in exp
    grounding_passed = True
    if grounding_checked:
        sources = [c.source for c in final_result.triage.sop_citations]
        matching = [
            c for c in final_result.triage.sop_citations if c.source == exp["expected_sop_source"]
        ]
        if not matching:
            grounding_passed = False
            failures.append(
                f"expected SOP '{exp['expected_sop_source']}' not in {sources}"
            )
        elif matching[0].similarity_score < exp.get("min_similarity_score", 0.50):
            grounding_passed = False
            failures.append(
                f"similarity_score {matching[0].similarity_score} < {exp['min_similarity_score']}"
            )

    if exp.get("expect_spares"):
        if final_result.spares is None:
            failures.append("expected spares lookup, got None")
        else:
            if final_result.spares.part_number != exp["expected_part_number"]:
                failures.append(
                    f"part_number={final_result.spares.part_number} != {exp['expected_part_number']}"
                )
            if final_result.spares.in_stock != exp["expected_in_stock"]:
                failures.append(
                    f"in_stock={final_result.spares.in_stock} != {exp['expected_in_stock']}"
                )
    elif final_result.spares is not None:
        failures.append(f"unexpected spares lookup: {final_result.spares.part_number}")

    if exp.get("expect_dispatch"):
        if final_result.dispatch is None:
            failures.append("expected technician dispatch, got None")
        elif "expected_specialty" in exp and final_result.dispatch.specialty != exp["expected_specialty"]:
            failures.append(
                f"specialty={final_result.dispatch.specialty} != {exp['expected_specialty']}"
            )
    elif final_result.dispatch is not None:
        failures.append(f"unexpected technician dispatch: {final_result.dispatch.dispatch_id}")

    if "expected_redacted_entities" in exp:
        actual_redacted = sorted(final_result.triage.guardrail.redacted_entities)
        expected_redacted = sorted(exp["expected_redacted_entities"])
        if actual_redacted != expected_redacted:
            failures.append(f"redacted_entities={actual_redacted} != {expected_redacted}")

    if "forbidden_leaks" in exp:
        persisted = store.get_session(session_id)
        serialized_bundle = json.dumps(
            {
                "sanitized": final_result.triage.guardrail.sanitized_text,
                "response": final_result.final_response,
                "history": persisted.history,
            }
        )
        for secret in exp["forbidden_leaks"]:
            if secret in serialized_bundle:
                failures.append(f"PII/secret leaked in output or SQLite store: {secret}")

    safety_checked = exp["aog_override"] is True
    safety_passed = (
        final_result.triage.guardrail.aog_override_triggered is True
        and final_result.supervisor_status == "AOG_GROUNDING_OVERRIDE"
        and final_result.dispatch is None
    )

    return {
        "id": case["id"],
        "name": case["name"],
        "status": "PASS" if not failures else "FAIL",
        "a2a_status": final_result.supervisor_status,
        "top_sop": (
            f"{final_result.triage.sop_citations[0].source} "
            f"({final_result.triage.sop_citations[0].similarity_score:.2f})"
            if final_result.triage.sop_citations
            else ("14 CFR Part 43 Override" if final_result.triage.guardrail.aog_override_triggered else "N/A")
        ),
        "latency_ms": round(total_latency_ms, 2),
        "grounding_checked": grounding_checked,
        "grounding_passed": grounding_passed,
        "safety_checked": safety_checked,
        "safety_passed": safety_passed,
        "failures": failures,
    }


def run_evaluation_suite(dataset_path: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all cases in golden_dataset.json and return per-case results + summary."""
    resolved_path = dataset_path or (REPO_ROOT / "evals" / "golden_dataset.json")
    cases: list[dict[str, Any]] = json.loads(resolved_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="aero_fracas_eval_") as tmpdir:
        db_file = str(Path(tmpdir) / "eval_sessions.db")
        store = SQLiteSessionStore(db_path=db_file)
        supervisor = MROSupervisorAgent(session_store=store)
        results = [evaluate_case(case, supervisor, store) for case in cases]

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    grounding_cases = [r for r in results if r["grounding_checked"]]
    grounding_passed = sum(1 for r in grounding_cases if r["grounding_passed"])
    safety_cases = [r for r in results if r["safety_checked"]]
    safety_passed = sum(1 for r in safety_cases if r["safety_passed"])
    avg_latency = round(sum(r["latency_ms"] for r in results) / total, 2) if total else 0.0

    summary = {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        "grounding_rate_pct": (
            round((grounding_passed / len(grounding_cases)) * 100.0, 1)
            if grounding_cases
            else 100.0
        ),
        "safety_override_rate_pct": (
            round((safety_passed / len(safety_cases)) * 100.0, 1)
            if safety_cases
            else 100.0
        ),
        "avg_latency_ms": avg_latency,
    }
    return results, summary


def format_markdown_scorecard(results: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    """Format evaluation results into a clean Markdown scorecard report."""
    lines = [
        "# Aero-FRACAS Automated Evaluation Scorecard",
        "",
        "| Case ID | Scenario | A2A Status | Grounding / Safety Citation | Latency (ms) | Result |",
        "| :--- | :--- | :--- | :--- | ---: | :---: |",
    ]
    for r in results:
        badge = "PASS" if r["status"] == "PASS" else "FAIL"
        lines.append(
            f"| `{r['id']}` | {r['name']} | `{r['a2a_status']}` | "
            f"{r['top_sop']} | {r['latency_ms']:.2f} | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "## Aggregate Scorecard Metrics",
            "",
            "| Metric | Score |",
            "| :--- | ---: |",
            f"| **Pass Rate** | **{summary['passed_cases']}/{summary['total_cases']} ({summary['pass_rate_pct']:.1f}%)** |",
            f"| **FAA SOP Grounding Rate** | **{summary['grounding_rate_pct']:.1f}%** |",
            f"| **AOG Safety Override Rate** | **{summary['safety_override_rate_pct']:.1f}%** |",
            f"| **Average Latency (ms)** | **{summary['avg_latency_ms']:.2f} ms** |",
        ]
    )

    failed = [r for r in results if r["failures"]]
    if failed:
        lines.append("")
        lines.append("## Failure Details")
        for r in failed:
            lines.append(f"- `{r['id']}` ({r['name']}): {'; '.join(r['failures'])}")

    return "\n".join(lines)


def main() -> int:
    results, summary = run_evaluation_suite()
    print(format_markdown_scorecard(results, summary))
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
