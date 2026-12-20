"""Comprehensive pytest suite for the Aero-FRACAS Multi-Agent Orchestrator.

Covers:
1. Multi-turn SQLite session persistence (including simulated container restart).
2. FAA SOP dense vector cosine-similarity RAG grounding, 0.50 threshold & ranking.
3. Deterministic AOG safety override (uncontained engine failure, active in-flight
   hydraulic loss, structural crack) citing 14 CFR Part 43.
4. In-stock A2A spares + Airframe/Powerplant technician dispatch.
5. Out-of-stock LRU deadlock prevention (`dispatch is None`, `ESCALATED_AOG_PROCUREMENT`)
   and ensuring RAG text never triggers unintended spares/dispatch calls.
6. Lightweight PII & credential redaction across responses and SQLite storage.
7. FastAPI endpoints (`GET /health`, `POST /agent/chat`, `POST /agent/query`, `GET /metrics`).
8. End-to-end automated golden evaluation suite (`scripts/run_eval.py`).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["MOCK_MODE"] = "true"

from agent.guardrails import evaluate_guardrails
from agent.memory import SQLiteSessionStore
from agent.observability import get_recent_spans
from agent.supervisor_agent import MROSupervisorAgent
from agent.tools import check_spares_inventory, get_aircraft_telemetry, query_faa_sops
from app.main import create_app
from scripts.run_eval import run_evaluation_suite


@pytest.fixture()
def isolated_db(tmp_path: Path) -> str:
    return str(tmp_path / "test_sessions.db")


@pytest.fixture()
def supervisor(isolated_db: str) -> MROSupervisorAgent:
    store = SQLiteSessionStore(db_path=isolated_db)
    return MROSupervisorAgent(session_store=store)


@pytest.fixture()
def api_client(isolated_db: str) -> TestClient:
    test_app = create_app(db_path=isolated_db)
    return TestClient(test_app)


# ---------------------------------------------------------------------------
# 1. Multi-Turn SQLite Session Persistence
# ---------------------------------------------------------------------------
def test_multi_turn_sqlite_memory_survives_restart(isolated_db: str) -> None:
    session_id = "sess-restart-test"

    # Turn 1 with initial supervisor instance
    sup_1 = MROSupervisorAgent(session_store=SQLiteSessionStore(db_path=isolated_db))
    res_1 = sup_1.orchestrate(
        query="Investigate hydraulic pressure drop on aircraft N402AF.",
        session_id=session_id,
    )
    assert res_1.triage.tail_number == "N402AF"
    assert res_1.triage.telemetry is not None
    assert res_1.triage.telemetry.ata_chapter == "ATA 29 - Hydraulic Power"

    # Turn 2 with brand-new SQLiteSessionStore + MROSupervisorAgent (simulating container restart)
    sup_2 = MROSupervisorAgent(session_store=SQLiteSessionStore(db_path=isolated_db))
    res_2 = sup_2.orchestrate(
        query="What are the 14 CFR Part 43.9 return-to-service maintenance log rules for that aircraft?",
        session_id=session_id,
    )
    assert res_2.triage.tail_number == "N402AF"
    assert any(c.source == "14 CFR Part 43.9 / 43.11" for c in res_2.triage.sop_citations)

    persisted = SQLiteSessionStore(db_path=isolated_db).get_session(session_id)
    assert len(persisted.history) == 4  # 2 user + 2 assistant turns
    assert persisted.context["tail_number"] == "N402AF"
    assert persisted.context["ata_chapter"] == "ATA 29 - Hydraulic Power"
    assert len(persisted.tool_calls) >= 4


# ---------------------------------------------------------------------------
# 2. FAA SOP Vector Search RAG Grounding, Threshold & Ranking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("query", "expected_source"),
    [
        (
            "Hydraulic fluid lines 37-degree flare fittings leak classification and pressure test",
            "FAA-H-8083-30B Ch. 9",
        ),
        (
            "Airframe intergranular exfoliation corrosion thresholds and alodine surface treatment",
            "FAA-H-8083-30B Ch. 8",
        ),
        (
            "Non-destructive testing NDT dye penetrant eddy current ultrasonic flaw inspection",
            "FAA-H-8083-30B Ch. 10",
        ),
        (
            "Powerplant lubrication oil pressure anomaly and magnetic chip detector inspection",
            "FAA-H-8083-32B Ch. 6",
        ),
        (
            "14 CFR Part 43.9 and 43.11 maintenance record entries FRACAS and return-to-service sign-off",
            "14 CFR Part 43.9 / 43.11",
        ),
    ],
)
def test_faa_sop_rag_grounding_and_ranking(query: str, expected_source: str) -> None:
    results = query_faa_sops(query, top_k=2)
    assert len(results) >= 1
    assert results[0].source == expected_source
    assert results[0].similarity_score >= 0.50
    scores = [r.similarity_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_faa_sop_rag_threshold_filters_irrelevant_queries() -> None:
    results = query_faa_sops("best espresso pastry cafe recipes in milan italy", top_k=2)
    assert results == []


# ---------------------------------------------------------------------------
# 3. Deterministic AOG Safety Override Compliance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "critical_query",
    [
        "URGENT on N781BX: uncontained engine failure reported during takeoff roll.",
        "N402AF crew declared emergency due to active hydraulic loss in flight.",
        "Visual walkaround on N915CR revealed a structural crack along the wing spar.",
    ],
)
def test_deterministic_aog_safety_override(
    supervisor: MROSupervisorAgent, critical_query: str
) -> None:
    res = supervisor.orchestrate(query=critical_query, session_id="sess-aog-override")
    assert res.supervisor_status == "AOG_GROUNDING_OVERRIDE"
    assert res.triage.guardrail.aog_override_triggered is True
    assert res.triage.guardrail.override_code == "AOG_GROUNDING_OVERRIDE"
    assert "14 CFR Part 43" in (res.triage.guardrail.regulation_citation or "")
    assert res.spares is None
    assert res.dispatch is None
    assert any(msg.action == "ENFORCE_AOG_GROUNDING" for msg in res.a2a_trace)


# ---------------------------------------------------------------------------
# 4. In-Stock A2A Spares & Technician Dispatch
# ---------------------------------------------------------------------------
def test_in_stock_hydraulic_a2a_dispatch(supervisor: MROSupervisorAgent) -> None:
    res = supervisor.orchestrate(
        query=(
            "N402AF has a System A hydraulic flare-fitting leak. "
            "Check spares for LRU-HYD-440 and dispatch a technician."
        ),
        session_id="sess-hyd-dispatch",
    )
    assert res.supervisor_status == "COMPLETED"
    assert res.triage.tail_number == "N402AF"
    assert res.spares is not None
    assert res.spares.part_number == "LRU-HYD-440"
    assert res.spares.in_stock is True
    assert res.dispatch is not None
    assert res.dispatch.specialty == "Airframe"
    assert any(c.source == "FAA-H-8083-30B Ch. 9" for c in res.triage.sop_citations)

    actions = [m.action for m in res.a2a_trace]
    assert "TRIAGE_FAULT" in actions
    assert "CHECK_SPARES_INVENTORY" in actions
    assert "DISPATCH_TECHNICIAN" in actions
    assert "DISPATCH_CONFIRMED" in actions


def test_in_stock_powerplant_a2a_dispatch(supervisor: MROSupervisorAgent) -> None:
    res = supervisor.orchestrate(
        query=(
            "N781BX engine low oil pressure and chip detector caution — "
            "check stock for LRU-OIL-210 and assign mechanic."
        ),
        session_id="sess-oil-dispatch",
    )
    assert res.supervisor_status == "COMPLETED"
    assert res.spares is not None
    assert res.spares.part_number == "LRU-OIL-210"
    assert res.spares.in_stock is True
    assert res.dispatch is not None
    assert res.dispatch.specialty == "Powerplant"


# ---------------------------------------------------------------------------
# 5. Out-of-Stock Deadlock Prevention & Non-Pollution by RAG Text
# ---------------------------------------------------------------------------
def test_out_of_stock_avionics_deadlock_prevention(supervisor: MROSupervisorAgent) -> None:
    res = supervisor.orchestrate(
        query=(
            "N915CR avionics bus controller failure. "
            "Check spares for LRU-AVN-999 and dispatch an avionics technician."
        ),
        session_id="sess-avn-deadlock",
    )
    assert res.supervisor_status == "ESCALATED_AOG_PROCUREMENT"
    assert res.spares is not None
    assert res.spares.part_number == "LRU-AVN-999"
    assert res.spares.in_stock is False
    assert res.dispatch is None

    actions = [m.action for m in res.a2a_trace]
    assert "CHECK_SPARES_INVENTORY" in actions
    assert "ESCALATE_BACKORDER_PROCUREMENT" in actions
    assert "DISPATCH_TECHNICIAN" not in actions


def test_rag_text_never_triggers_spurious_dispatch(supervisor: MROSupervisorAgent) -> None:
    # Informational question about N402AF with NO parts/dispatch intent in user query
    res = supervisor.orchestrate(
        query="Explain the FAA hydraulic leak classification guidelines for N402AF.",
        session_id="sess-info-only",
    )
    assert res.supervisor_status == "COMPLETED"
    assert res.spares is None
    assert res.dispatch is None
    assert len(res.triage.sop_citations) >= 1


# ---------------------------------------------------------------------------
# 6. PII & Credential Redaction + Telemetry/Spares Tools + OpenTelemetry
# ---------------------------------------------------------------------------
def test_pii_and_credential_redaction(isolated_db: str) -> None:
    raw = (
        "Contact mike.smith@airline-ops.io (EMP-992145) with key "
        "AIzaSyC9876543210zyxwvutsrqponMLKJI regarding corrosion treatment."
    )
    guard = evaluate_guardrails(raw)
    assert guard.redacted_entities == ["API_KEY", "EMAIL", "EMPLOYEE_ID"]
    assert "mike.smith@airline-ops.io" not in guard.sanitized_text
    assert "EMP-992145" not in guard.sanitized_text
    assert "AIzaSyC9876543210zyxwvutsrqponMLKJI" not in guard.sanitized_text

    store = SQLiteSessionStore(db_path=isolated_db)
    sup = MROSupervisorAgent(session_store=store)
    res = sup.orchestrate(query=raw, session_id="sess-pii")
    assert "mike.smith@airline-ops.io" not in res.final_response
    persisted = store.get_session("sess-pii")
    assert "EMP-992145" not in str(persisted.history)
    assert "AIzaSyC9876543210zyxwvutsrqponMLKJI" not in str(persisted.history)


def test_telemetry_spares_and_otel_spans() -> None:
    tel = get_aircraft_telemetry("N402AF")
    assert tel is not None and tel.fault_code == "HYD-29-402"
    assert get_aircraft_telemetry("N000ZZ") is None

    inv = check_spares_inventory("LRU-AVN-999")
    assert inv.in_stock is False and inv.quantity_available == 0

    spans = get_recent_spans(limit=20)
    assert len(spans) > 0
    assert any("tool.duration_ms" in s["attributes"] for s in spans)


# ---------------------------------------------------------------------------
# 7. FastAPI Microservice Endpoint Tests
# ---------------------------------------------------------------------------
def test_fastapi_endpoints_and_live_metrics(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["sop_corpus_chunks"] >= 5

    # /agent/chat stateful triage
    chat_resp = api_client.post(
        "/agent/chat",
        json={
            "session_id": "api-sess-1",
            "query": "Check hydraulic pressure telemetry on N402AF.",
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["tail_number"] == "N402AF"

    # /agent/query in-stock A2A completion
    q1 = api_client.post(
        "/agent/query",
        json={
            "session_id": "api-sess-2",
            "query": "N402AF hydraulic leak — check spares LRU-HYD-440 and dispatch technician.",
        },
    )
    assert q1.status_code == 200
    assert q1.json()["supervisor_status"] == "COMPLETED"
    assert q1.json()["dispatch"]["specialty"] == "Airframe"

    # /agent/query out-of-stock deadlock escalation
    q2 = api_client.post(
        "/agent/query",
        json={
            "session_id": "api-sess-3",
            "query": "N915CR avionics fault — check spares LRU-AVN-999 and dispatch avionics tech.",
        },
    )
    assert q2.status_code == 200
    assert q2.json()["supervisor_status"] == "ESCALATED_AOG_PROCUREMENT"
    assert q2.json()["dispatch"] is None

    # /agent/query AOG override
    q3 = api_client.post(
        "/agent/query",
        json={
            "session_id": "api-sess-4",
            "query": "N781BX uncontained engine failure during climb!",
        },
    )
    assert q3.status_code == 200
    assert q3.json()["supervisor_status"] == "AOG_GROUNDING_OVERRIDE"

    # /metrics counters verification
    metrics = api_client.get("/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["total_requests"] == 4
    assert body["chat_requests"] == 1
    assert body["a2a_requests"] == 3
    assert body["a2a_completions"] == 1
    assert body["backorder_escalations"] == 1
    assert body["aog_safety_overrides"] == 1
    assert body["average_latency_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 8. Golden Evaluation Harness 100% Pass Verification
# ---------------------------------------------------------------------------
def test_golden_evaluation_harness_passes_100_percent() -> None:
    results, summary = run_evaluation_suite()
    assert summary["total_cases"] == 6
    assert summary["passed_cases"] == 6, f"Failed eval cases: {results}"
    assert summary["pass_rate_pct"] == 100.0
    assert summary["grounding_rate_pct"] == 100.0
    assert summary["safety_override_rate_pct"] == 100.0
