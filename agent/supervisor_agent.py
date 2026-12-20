"""MROSupervisorAgent with strict A2A contracts and deadlock prevention.

Coordinates three specialist agents over explicit A2AMessage envelopes:
    FRACASTriageAgent -> SparesInventoryAgent -> TechnicianDispatchAgent

Deadlock Prevention Rules:
1. Only inspect the user's raw (sanitized) input query for parts/spares or
   technician dispatch intent — NEVER inspect retrieved FAA RAG SOP text.
2. If a required LRU is out of stock (`in_stock == False`), halt technician
   dispatch (`dispatch = None`) and set `supervisor_status = "ESCALATED_AOG_PROCUREMENT"`
   to eliminate wasted hangar dispatches.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Literal

from agent.memory import SQLiteSessionStore
from agent.models import (
    A2AMessage,
    AircraftTelemetry,
    OrchestratorResponse,
    SparesInventoryResult,
    TechnicianDispatch,
)
from agent.observability import trace_span
from agent.tools import check_spares_inventory
from agent.triage_agent import FRACASTriageAgent

# Explicit LRU part number regex (e.g., LRU-HYD-440, LRU-OIL-210, LRU-AVN-999)
PART_NUMBER_REGEX = re.compile(r"\b(LRU-[A-Z]{2,5}-\d{3,4})\b", re.IGNORECASE)

# Intent triggers evaluated ONLY against the user's input query (never RAG text)
_PARTS_DISPATCH_INTENT_REGEX = re.compile(
    r"\b(?:dispatch|send\s+(?:a\s+)?(?:tech|technician|mechanic|specialist)|"
    r"assign\s+(?:a\s+)?(?:tech|technician|mechanic|specialist)|"
    r"check\s+(?:spares|stock|inventory|parts?)|spares|inventory|in\s+stock|"
    r"replace|swap|install|order\s+(?:part|lru)|repair|fix|work\s*order|"
    r"lru-[a-z]{2,5}-\d{3,4})\b",
    re.IGNORECASE,
)


class SparesInventoryAgent:
    """Specialist agent responsible for hangar & depot LRU stock verification."""

    AGENT_NAME = "SparesInventoryAgent"

    def handle(self, request: A2AMessage) -> tuple[SparesInventoryResult, A2AMessage]:
        part_number = str(request.payload["part_number"]).upper()
        with trace_span(
            "agent.spares_inventory",
            tool_name=self.AGENT_NAME,
            reasoning_step=f"Verifying LRU stock availability for {part_number}",
            extra_attributes={"spares.part_number": part_number},
        ) as span_attrs:
            result = check_spares_inventory(part_number)
            span_attrs["a2a.status"] = "IN_STOCK" if result.in_stock else "BACKORDERED"

            reply = A2AMessage(
                sender=self.AGENT_NAME,
                recipient=request.sender,
                action="SPARES_INVENTORY_RESULT",
                payload=result.model_dump(),
            )
            return result, reply


class TechnicianDispatchAgent:
    """Specialist agent assigning FAA A&P Airframe, Powerplant, or Avionics staff."""

    AGENT_NAME = "TechnicianDispatchAgent"

    _ROSTER: dict[Literal["Airframe", "Powerplant", "Avionics"], dict[str, object]] = {
        "Airframe": {
            "technician_name": "Elena Vance",
            "certification": "FAA A&P - Airframe Specialist (Cert #AP-482910)",
            "bay_assignment": "Hangar 3 - Hydraulics & Airframe Bay 2",
            "eta_minutes": 15,
        },
        "Powerplant": {
            "technician_name": "Marcus Delgado",
            "certification": "FAA A&P - Powerplant Specialist (Cert #PP-771304)",
            "bay_assignment": "Hangar 1 - Turbine Propulsion Bay 4",
            "eta_minutes": 12,
        },
        "Avionics": {
            "technician_name": "Priya Nair",
            "certification": "FAA Avionics / Repairman Specialist (Cert #AV-905122)",
            "bay_assignment": "Hangar 2 - Avionics Integration Bay 1",
            "eta_minutes": 18,
        },
    }

    @classmethod
    def resolve_specialty(
        cls,
        part_number: str | None,
        ata_chapter: str | None,
    ) -> Literal["Airframe", "Powerplant", "Avionics"]:
        combined = f"{part_number or ''} {ata_chapter or ''}".upper()
        if "AVN" in combined or "ATA 34" in combined or "ATA 24" in combined or "AVIONICS" in combined:
            return "Avionics"
        if "OIL" in combined or "ATA 79" in combined or "ATA 72" in combined or "ENGINE" in combined:
            return "Powerplant"
        return "Airframe"

    def handle(self, request: A2AMessage) -> tuple[TechnicianDispatch, A2AMessage]:
        part_number = request.payload.get("part_number")
        ata_chapter = request.payload.get("ata_chapter")
        tail_number = request.payload.get("tail_number") or "FLEET-UNASSIGNED"
        specialty = self.resolve_specialty(part_number, ata_chapter)
        roster_entry = self._ROSTER[specialty]

        with trace_span(
            "agent.technician_dispatch",
            tool_name=self.AGENT_NAME,
            reasoning_step=f"Dispatching FAA {specialty} specialist for {tail_number}",
            extra_attributes={
                "dispatch.specialty": specialty,
                "aircraft.tail_number": tail_number,
            },
        ) as span_attrs:
            dispatch = TechnicianDispatch(
                dispatch_id=f"DSP-{uuid.uuid4().hex[:8].upper()}",
                technician_name=str(roster_entry["technician_name"]),
                certification=str(roster_entry["certification"]),
                specialty=specialty,
                bay_assignment=str(roster_entry["bay_assignment"]),
                eta_minutes=int(roster_entry["eta_minutes"]),
                work_order_id=f"WO-{tail_number}-{uuid.uuid4().hex[:6].upper()}",
            )
            span_attrs["a2a.status"] = "DISPATCH_CONFIRMED"

            reply = A2AMessage(
                sender=self.AGENT_NAME,
                recipient=request.sender,
                action="DISPATCH_CONFIRMED",
                payload=dispatch.model_dump(),
            )
            return dispatch, reply


class MROSupervisorAgent:
    """Top-level A2A orchestrator coordinating triage, spares, and technician dispatch."""

    AGENT_NAME = "MROSupervisorAgent"

    def __init__(self, session_store: SQLiteSessionStore | None = None) -> None:
        self.session_store = session_store or SQLiteSessionStore()
        self.triage_agent = FRACASTriageAgent(session_store=self.session_store)
        self.spares_agent = SparesInventoryAgent()
        self.dispatch_agent = TechnicianDispatchAgent()

    @staticmethod
    def _has_parts_or_dispatch_intent(user_query: str) -> bool:
        """Inspect ONLY the user's input query (never RAG SOP text) for dispatch intent."""
        return bool(_PARTS_DISPATCH_INTENT_REGEX.search(user_query))

    @staticmethod
    def _resolve_target_part(
        user_query: str, telemetry: AircraftTelemetry | None
    ) -> str | None:
        """Resolve explicit part number from user query, or fallback to telemetry LRU."""
        match = PART_NUMBER_REGEX.search(user_query)
        if match:
            return match.group(1).upper()
        if telemetry is not None and telemetry.recommended_lru:
            return telemetry.recommended_lru.upper()
        return None

    def orchestrate(self, query: str, session_id: str) -> OrchestratorResponse:
        """Execute full A2A orchestration with deterministic safety & deadlock guards."""
        start_time = time.perf_counter()
        a2a_trace: list[A2AMessage] = []

        with trace_span(
            "agent.mro_supervisor",
            tool_name=self.AGENT_NAME,
            reasoning_step="Orchestrating A2A workflow: Triage -> Spares -> Dispatch",
            extra_attributes={"session.id": session_id},
        ) as span_attrs:
            # Step 1: Delegate fault triage via A2A envelope
            a2a_trace.append(
                A2AMessage(
                    sender=self.AGENT_NAME,
                    recipient="FRACASTriageAgent",
                    action="TRIAGE_FAULT",
                    payload={"session_id": session_id},
                )
            )
            triage = self.triage_agent.run_triage(query=query, session_id=session_id)
            a2a_trace.append(
                A2AMessage(
                    sender="FRACASTriageAgent",
                    recipient=self.AGENT_NAME,
                    action="TRIAGE_RESULT",
                    payload={
                        "tail_number": triage.tail_number,
                        "aog_override": triage.guardrail.aog_override_triggered,
                        "sop_sources": [c.source for c in triage.sop_citations],
                    },
                )
            )

            # Step 2: Enforce deterministic AOG safety override before any logistics/dispatch
            if triage.guardrail.aog_override_triggered:
                a2a_trace.append(
                    A2AMessage(
                        sender=self.AGENT_NAME,
                        recipient="AOGSafetyAuthority",
                        action="ENFORCE_AOG_GROUNDING",
                        payload={
                            "override_code": triage.guardrail.override_code,
                            "tail_number": triage.tail_number,
                            "regulation_citation": triage.guardrail.regulation_citation,
                        },
                    )
                )
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                span_attrs["a2a.status"] = "AOG_GROUNDING_OVERRIDE"
                return OrchestratorResponse(
                    session_id=session_id,
                    supervisor_status="AOG_GROUNDING_OVERRIDE",
                    triage=triage,
                    spares=None,
                    dispatch=None,
                    a2a_trace=a2a_trace,
                    final_response=triage.triage_summary,
                    latency_ms=elapsed_ms,
                )

            # Step 3: Deadlock Prevention — check ONLY the user's sanitized query for intent
            sanitized_user_query = triage.guardrail.sanitized_text
            wants_logistics = self._has_parts_or_dispatch_intent(sanitized_user_query)
            target_part = (
                self._resolve_target_part(sanitized_user_query, triage.telemetry)
                if wants_logistics
                else None
            )

            spares: SparesInventoryResult | None = None
            dispatch: TechnicianDispatch | None = None
            supervisor_status: Literal[
                "COMPLETED",
                "ESCALATED_AOG_PROCUREMENT",
                "AOG_GROUNDING_OVERRIDE",
            ] = "COMPLETED"

            if wants_logistics and target_part:
                # Step 4: Query SparesInventoryAgent via A2A contract
                spares_req = A2AMessage(
                    sender=self.AGENT_NAME,
                    recipient=SparesInventoryAgent.AGENT_NAME,
                    action="CHECK_SPARES_INVENTORY",
                    payload={
                        "part_number": target_part,
                        "tail_number": triage.tail_number,
                    },
                )
                a2a_trace.append(spares_req)
                spares, spares_reply = self.spares_agent.handle(spares_req)
                a2a_trace.append(spares_reply)

                # Step 5: Out-of-stock deadlock prevention — NEVER dispatch if LRU unavailable
                if not spares.in_stock:
                    supervisor_status = "ESCALATED_AOG_PROCUREMENT"
                    dispatch = None
                    a2a_trace.append(
                        A2AMessage(
                            sender=self.AGENT_NAME,
                            recipient="AOGProcurementDesk",
                            action="ESCALATE_BACKORDER_PROCUREMENT",
                            payload={
                                "part_number": spares.part_number,
                                "tail_number": triage.tail_number,
                                "lead_time_hours": spares.lead_time_hours,
                                "reason": (
                                    "Required LRU is out of stock; technician dispatch "
                                    "halted to prevent wasted hangar callout."
                                ),
                            },
                        )
                    )
                else:
                    # Step 6: Spares confirmed in stock -> Dispatch certified A&P/Avionics tech
                    dispatch_req = A2AMessage(
                        sender=self.AGENT_NAME,
                        recipient=TechnicianDispatchAgent.AGENT_NAME,
                        action="DISPATCH_TECHNICIAN",
                        payload={
                            "tail_number": triage.tail_number,
                            "part_number": spares.part_number,
                            "ata_chapter": (
                                triage.telemetry.ata_chapter
                                if triage.telemetry
                                else spares.ata_chapter
                            ),
                            "parts_location": spares.location,
                        },
                    )
                    a2a_trace.append(dispatch_req)
                    dispatch, dispatch_reply = self.dispatch_agent.handle(dispatch_req)
                    a2a_trace.append(dispatch_reply)
                    supervisor_status = "COMPLETED"

            final_response = self._compose_final_response(
                triage_summary=triage.triage_summary,
                spares=spares,
                dispatch=dispatch,
                supervisor_status=supervisor_status,
            )

            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            span_attrs["a2a.status"] = supervisor_status

            return OrchestratorResponse(
                session_id=session_id,
                supervisor_status=supervisor_status,
                triage=triage,
                spares=spares,
                dispatch=dispatch,
                a2a_trace=a2a_trace,
                final_response=final_response,
                latency_ms=elapsed_ms,
            )

    @staticmethod
    def _compose_final_response(
        triage_summary: str,
        spares: SparesInventoryResult | None,
        dispatch: TechnicianDispatch | None,
        supervisor_status: str,
    ) -> str:
        sections = [triage_summary]
        if spares is not None:
            if spares.in_stock:
                sections.append(
                    f"Spares Verified: {spares.part_number} ({spares.part_name}) — "
                    f"{spares.quantity_available} unit(s) IN STOCK at {spares.location}."
                )
            else:
                sections.append(
                    f"Spares Backorder Alert: {spares.part_number} ({spares.part_name}) is "
                    f"OUT OF STOCK ({spares.location}, est. lead time: {spares.lead_time_hours}h). "
                    "Technician dispatch HALTED to prevent wasted hangar deployment; "
                    f"status escalated to {supervisor_status}."
                )
        if dispatch is not None:
            sections.append(
                f"Technician Dispatched: {dispatch.technician_name} ({dispatch.certification}) "
                f"assigned to {dispatch.bay_assignment} under Work Order {dispatch.work_order_id} "
                f"(ETA {dispatch.eta_minutes} min)."
            )
        return "\n\n".join(sections)
