"""FRACASTriageAgent: Stateful multi-turn fault triage with FAA RAG & safety guardrails."""

from __future__ import annotations

import re
import time
from typing import Any

from agent.guardrails import evaluate_guardrails
from agent.memory import SQLiteSessionStore
from agent.models import AircraftTelemetry, SOPSearchResult, TriageResponse
from agent.observability import trace_span
from agent.tools import (
    get_aircraft_telemetry,
    query_faa_sops,
    synthesize_triage_summary,
)

# FAA N-number registration pattern (e.g., N402AF, N781BX, N915CR)
TAIL_NUMBER_REGEX = re.compile(r"\b(N\d+[A-Z]+)\b", re.IGNORECASE)


class FRACASTriageAgent:
    """Specialist agent performing stateful FRACAS telemetry lookup and FAA SOP RAG."""

    def __init__(self, session_store: SQLiteSessionStore | None = None) -> None:
        self.session_store = session_store or SQLiteSessionStore()

    @staticmethod
    def extract_tail_number(text: str) -> str | None:
        """Extract the first FAA tail number matching N\\d+[A-Z]+ from text."""
        match = TAIL_NUMBER_REGEX.search(text)
        return match.group(1).upper() if match else None

    def run_triage(self, query: str, session_id: str) -> TriageResponse:
        """Execute a full guarded, stateful triage turn and persist to SQLite."""
        start_time = time.perf_counter()
        tool_calls: list[dict[str, Any]] = []

        with trace_span(
            "agent.fracas_triage",
            tool_name="FRACASTriageAgent",
            reasoning_step="Evaluating guardrails, loading session context, and executing RAG triage",
            extra_attributes={"session.id": session_id},
        ) as span_attrs:
            # 1. Deterministic PII redaction + AOG safety override BEFORE routine triage
            guardrail = evaluate_guardrails(query)
            sanitized_query = guardrail.sanitized_text
            tool_calls.append(
                {
                    "tool": "evaluate_guardrails",
                    "aog_override": guardrail.aog_override_triggered,
                    "redacted_entities": guardrail.redacted_entities,
                }
            )

            # 2. Load persistent SQLite session state for multi-turn continuity
            session_record = self.session_store.get_session(session_id)
            extracted_tail = self.extract_tail_number(sanitized_query)
            active_tail = extracted_tail or session_record.context.get("tail_number")

            # Immediate deterministic AOG safety override short-circuit
            if guardrail.aog_override_triggered:
                span_attrs["a2a.status"] = "AOG_GROUNDING_OVERRIDE"
                span_attrs["guardrail.override_code"] = guardrail.override_code or ""

                override_summary = (
                    f"[AOG_GROUNDING_OVERRIDE] IMMEDIATE GROUNDING MANDATED"
                    f"{f' FOR {active_tail}' if active_tail else ''}. "
                    f"{guardrail.override_reason} "
                    f"Regulatory Authority: {guardrail.regulation_citation}"
                )
                override_actions = [
                    "Immediately ground aircraft and prohibit dispatch or ferry flight.",
                    "Issue written unairworthy discrepancy notice per 14 CFR § 43.11(b).",
                    "Preserve physical evidence / FDR data and escalate to FAA DER / OEM Safety Desk.",
                    "Prohibit Return-to-Service until FAA-approved engineering disposition and 14 CFR § 43.9 sign-off.",
                ]

                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                self.session_store.append_turn(
                    session_id=session_id,
                    user_message=sanitized_query,
                    assistant_message=override_summary,
                    context_updates={
                        "tail_number": active_tail,
                        "severity": "AOG_CRITICAL",
                        "aog_override": True,
                    },
                    new_tool_calls=tool_calls,
                )

                return TriageResponse(
                    session_id=session_id,
                    tail_number=active_tail,
                    telemetry=None,
                    sop_citations=[],
                    guardrail=guardrail,
                    triage_summary=override_summary,
                    recommended_actions=override_actions,
                    tool_calls=tool_calls,
                    latency_ms=elapsed_ms,
                )

            # 3. Fetch live/synthetic aircraft telemetry if a tail number is known
            telemetry: AircraftTelemetry | None = None
            if active_tail:
                telemetry = get_aircraft_telemetry(active_tail)
                tool_calls.append(
                    {
                        "tool": "get_aircraft_telemetry",
                        "tail_number": active_tail,
                        "found": telemetry is not None,
                    }
                )
                if telemetry is None and session_record.context.get("telemetry"):
                    telemetry = AircraftTelemetry(**session_record.context["telemetry"])

            # 4. Query FAA SOP Vector Search RAG
            # Keep user query primary; only enrich with telemetry fault text when the
            # user query does not explicitly ask about a different regulatory/SOP topic.
            rag_query = sanitized_query
            if telemetry is not None and extracted_tail is not None:
                rag_query = (
                    f"{sanitized_query} {telemetry.ata_chapter} {telemetry.fault_description}"
                )

            sop_citations: list[SOPSearchResult] = query_faa_sops(rag_query, top_k=2)
            tool_calls.append(
                {
                    "tool": "query_faa_sops",
                    "query": rag_query,
                    "matches": [
                        {"source": c.source, "score": c.similarity_score}
                        for c in sop_citations
                    ],
                }
            )

            # 5. Synthesize grounded triage brief
            summary, actions = synthesize_triage_summary(
                sanitized_query=sanitized_query,
                telemetry=telemetry,
                sop_citations=sop_citations,
                prior_history_count=len(session_record.history),
            )

            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

            # 6. Persist multi-turn conversation, aircraft context, and tool audit log
            context_updates: dict[str, Any] = {}
            if active_tail:
                context_updates["tail_number"] = active_tail
            if telemetry is not None:
                context_updates["ata_chapter"] = telemetry.ata_chapter
                context_updates["severity"] = telemetry.aog_severity
                context_updates["telemetry"] = telemetry.model_dump()

            self.session_store.append_turn(
                session_id=session_id,
                user_message=sanitized_query,
                assistant_message=summary,
                context_updates=context_updates,
                new_tool_calls=tool_calls,
            )

            span_attrs["a2a.status"] = "TRIAGE_COMPLETED"
            span_attrs["rag.citation_count"] = len(sop_citations)

            return TriageResponse(
                session_id=session_id,
                tail_number=active_tail,
                telemetry=telemetry,
                sop_citations=sop_citations,
                guardrail=guardrail,
                triage_summary=summary,
                recommended_actions=actions,
                tool_calls=tool_calls,
                latency_ms=elapsed_ms,
            )
