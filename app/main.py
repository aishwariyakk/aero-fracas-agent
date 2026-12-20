"""FastAPI microservice exposing FRACAS triage, A2A orchestration, and live metrics."""

from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.knowledge_base import FAA_SOP_CORPUS
from agent.memory import SQLiteSessionStore
from agent.models import OrchestratorResponse, TriageResponse
from agent.observability import configure_tracing
from agent.supervisor_agent import MROSupervisorAgent
from agent.tools import is_mock_mode
from agent.triage_agent import FRACASTriageAgent


class AgentRequest(BaseModel):
    """Inbound payload for /agent/chat and /agent/query."""

    query: str = Field(..., min_length=1, description="MRO engineer query or fault report")
    session_id: str = Field(
        default_factory=lambda: f"sess-{uuid.uuid4().hex[:10]}",
        description="Persistent SQLite session identifier for multi-turn state",
    )


class MetricsTracker:
    """Thread-safe in-process operational metrics store for GET /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.chat_requests: int = 0
        self.a2a_requests: int = 0
        self.a2a_completions: int = 0
        self.backorder_escalations: int = 0
        self.aog_safety_overrides: int = 0
        self._total_latency_ms: float = 0.0

    def record_chat(self, latency_ms: float, aog_override: bool) -> None:
        with self._lock:
            self.total_requests += 1
            self.chat_requests += 1
            if aog_override:
                self.aog_safety_overrides += 1
            self._total_latency_ms += latency_ms

    def record_a2a(self, latency_ms: float, supervisor_status: str) -> None:
        with self._lock:
            self.total_requests += 1
            self.a2a_requests += 1
            if supervisor_status == "COMPLETED":
                self.a2a_completions += 1
            elif supervisor_status == "ESCALATED_AOG_PROCUREMENT":
                self.backorder_escalations += 1
            elif supervisor_status == "AOG_GROUNDING_OVERRIDE":
                self.aog_safety_overrides += 1
            self._total_latency_ms += latency_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self._total_latency_ms / self.total_requests, 2)
                if self.total_requests > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "chat_requests": self.chat_requests,
                "a2a_requests": self.a2a_requests,
                "a2a_completions": self.a2a_completions,
                "backorder_escalations": self.backorder_escalations,
                "aog_safety_overrides": self.aog_safety_overrides,
                "average_latency_ms": avg_latency,
            }


def create_app(db_path: str | None = None) -> FastAPI:
    """Application factory enabling isolated SQLite DBs in tests and production."""
    configure_tracing("aero-fracas-agent")

    resolved_db = db_path or os.getenv("SQLITE_DB_PATH", "sessions.db")
    store = SQLiteSessionStore(db_path=resolved_db)
    triage_agent = FRACASTriageAgent(session_store=store)
    supervisor_agent = MROSupervisorAgent(session_store=store)
    metrics = MetricsTracker()

    api = FastAPI(
        title="Aero-FRACAS Multi-Agent Fault-Dispatch Orchestrator",
        description=(
            "Enterprise Aerospace MRO & FRACAS multi-agent A2A orchestrator grounded in "
            "FAA Maintenance Technician Handbooks (FAA-H-8083-30B / 32B) and 14 CFR Part 43."
        ),
        version="1.0.0",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api.state.session_store = store
    api.state.triage_agent = triage_agent
    api.state.supervisor_agent = supervisor_agent
    api.state.metrics = metrics

    @api.get("/health", tags=["Operations"])
    def health_check() -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": "aero-fracas-agent",
            "mode": "mock" if is_mock_mode() else "live_gemini",
            "sop_corpus_chunks": len(FAA_SOP_CORPUS),
            "sqlite_db_path": store.db_path,
        }

    @api.post("/agent/chat", response_model=TriageResponse, tags=["Agents"])
    def agent_chat(payload: AgentRequest) -> TriageResponse:
        t0 = time.perf_counter()
        result = triage_agent.run_triage(
            query=payload.query,
            session_id=payload.session_id,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics.record_chat(
            latency_ms=elapsed_ms,
            aog_override=result.guardrail.aog_override_triggered,
        )
        return result

    @api.post("/agent/query", response_model=OrchestratorResponse, tags=["Agents"])
    def agent_query(payload: AgentRequest) -> OrchestratorResponse:
        t0 = time.perf_counter()
        result = supervisor_agent.orchestrate(
            query=payload.query,
            session_id=payload.session_id,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics.record_a2a(
            latency_ms=elapsed_ms,
            supervisor_status=result.supervisor_status,
        )
        return result

    @api.get("/metrics", tags=["Operations"])
    def get_metrics() -> dict[str, Any]:
        return metrics.snapshot()

    return api


app = create_app()
