"""Pydantic v2 domain models and A2A message contracts for aero-fracas-agent."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class AircraftTelemetry(BaseModel):
    """Live or synthetic FRACAS sensor telemetry snapshot for a tail number."""

    tail_number: str = Field(..., description="FAA aircraft registration (e.g., N402AF)")
    aircraft_type: str = Field(..., description="Airframe model designation")
    ata_chapter: str = Field(..., description="ATA iSpec 2200 chapter classification")
    fault_code: str = Field(..., description="Central Maintenance Computer / FRACAS fault code")
    fault_description: str = Field(..., description="Human-readable fault synopsis")
    hydraulic_psi: float = Field(..., description="Primary hydraulic system pressure in PSI")
    oil_psi: float = Field(..., description="Engine main oil gallery pressure in PSI")
    egt_celsius: float = Field(..., description="Exhaust Gas Temperature in degrees Celsius")
    aog_severity: Literal["AOG_CRITICAL", "HIGH", "MODERATE", "ROUTINE"] = Field(
        ..., description="Aircraft-on-Ground operational severity tier"
    )
    recommended_lru: Optional[str] = Field(
        default=None, description="Candidate Line Replaceable Unit part number"
    )
    timestamp: str = Field(default_factory=utc_now_iso)


class SOPChunk(BaseModel):
    """Indexed public-domain FAA handbook or 14 CFR regulatory SOP chunk."""

    doc_id: str
    source: str
    title: str
    ata_chapters: list[str]
    keywords: list[str]
    content: str
    regulation_ref: str


class SOPSearchResult(BaseModel):
    """Ranked Vector Search RAG result returned by query_faa_sops."""

    doc_id: str
    source: str
    title: str
    content: str
    regulation_ref: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)


class SparesInventoryResult(BaseModel):
    """Hangar and regional depot stock check result for an aerospace LRU."""

    part_number: str
    part_name: str
    ata_chapter: str
    in_stock: bool
    quantity_available: int = Field(..., ge=0)
    location: str
    lead_time_hours: Optional[int] = None
    unit_cost_usd: float = Field(..., ge=0.0)


class TechnicianDispatch(BaseModel):
    """Confirmed FAA-certificated technician dispatch assignment."""

    dispatch_id: str
    technician_name: str
    certification: str
    specialty: Literal["Airframe", "Powerplant", "Avionics"]
    bay_assignment: str
    eta_minutes: int = Field(..., ge=1)
    work_order_id: str


class GuardrailResult(BaseModel):
    """Output of deterministic AOG safety override and PII/credential redaction."""

    aog_override_triggered: bool = False
    override_code: Optional[str] = None
    override_reason: Optional[str] = None
    regulation_citation: Optional[str] = None
    sanitized_text: str
    redacted_entities: list[str] = Field(default_factory=list)


class A2AMessage(BaseModel):
    """Strict Agent-to-Agent (A2A) protocol envelope exchanged across specialists."""

    sender: str = Field(..., description="Originating agent identifier")
    recipient: str = Field(..., description="Target agent or escalation desk identifier")
    action: str = Field(..., description="Canonical A2A verb / contract action")
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class TriageResponse(BaseModel):
    """Output produced by FRACASTriageAgent for a single stateful turn."""

    session_id: str
    tail_number: Optional[str] = None
    telemetry: Optional[AircraftTelemetry] = None
    sop_citations: list[SOPSearchResult] = Field(default_factory=list)
    guardrail: GuardrailResult
    triage_summary: str
    recommended_actions: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class OrchestratorResponse(BaseModel):
    """End-to-end multi-agent A2A orchestration response from MROSupervisorAgent."""

    session_id: str
    supervisor_status: Literal[
        "COMPLETED",
        "ESCALATED_AOG_PROCUREMENT",
        "AOG_GROUNDING_OVERRIDE",
    ]
    triage: TriageResponse
    spares: Optional[SparesInventoryResult] = None
    dispatch: Optional[TechnicianDispatch] = None
    a2a_trace: list[A2AMessage] = Field(default_factory=list)
    final_response: str
    latency_ms: float = Field(default=0.0, ge=0.0)
