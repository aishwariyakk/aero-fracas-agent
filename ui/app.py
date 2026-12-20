"""Streamlit Two-Panel Dashboard for the Aero-FRACAS Multi-Agent Orchestrator.

Left Panel: Interactive MRO Engineer Chat UI with 4 quick-click operational scenarios.
Right Panel: Live A2A Execution Trace displaying active aircraft telemetry, FAA SOP
RAG citations with cosine similarity scores, A2A status badges, spares/dispatch
decisions, and end-to-end latency.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run ui/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.supervisor_agent import MROSupervisorAgent

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8080").rstrip("/")

QUICK_SCENARIOS: list[dict[str, str]] = [
    {
        "label": "1. In-Stock Hydraulic Leak Dispatch (N402AF)",
        "prompt": (
            "Aircraft N402AF reported a System A hydraulic flare-fitting leak with pressure "
            "drop. Check spares for LRU-HYD-440 and dispatch a qualified technician."
        ),
    },
    {
        "label": "2. Out-of-Stock Avionics Deadlock Escalation (N915CR)",
        "prompt": (
            "Aircraft N915CR has an avionics bus controller failure. Check spares inventory "
            "for LRU-AVN-999 and dispatch an avionics technician."
        ),
    },
    {
        "label": "3. AOG Safety Override (Uncontained Engine Failure)",
        "prompt": (
            "URGENT on N781BX: Uncontained engine failure reported during initial climb. "
            "Advise maintenance triage immediately."
        ),
    },
    {
        "label": "4. Multi-Turn Follow-Up (14 CFR Part 43 RTS Rules)",
        "prompt": (
            "What are the 14 CFR Part 43.9 and 43.11 return-to-service sign-off and FRACAS "
            "maintenance record requirements for that aircraft?"
        ),
    },
]


@st.cache_resource
def _get_local_supervisor() -> MROSupervisorAgent:
    return MROSupervisorAgent()


def execute_a2a_query(query: str, session_id: str) -> tuple[dict[str, Any], str]:
    """Call FastAPI POST /agent/query with automatic local in-process fallback."""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/agent/query",
                json={"query": query, "session_id": session_id},
            )
            resp.raise_for_status()
            return resp.json(), f"FastAPI ({API_BASE_URL})"
    except Exception:
        supervisor = _get_local_supervisor()
        result = supervisor.orchestrate(query=query, session_id=session_id)
        return result.model_dump(), "Local In-Process Orchestrator"


def _status_badge_html(status: str) -> str:
    palette = {
        "COMPLETED": ("#065f46", "#d1fae5", "COMPLETED"),
        "ESCALATED_AOG_PROCUREMENT": ("#92400e", "#fef3c7", "ESCALATED_AOG_PROCUREMENT"),
        "AOG_GROUNDING_OVERRIDE": ("#991b1b", "#fee2e2", "AOG_GROUNDING_OVERRIDE"),
    }
    fg, bg, label = palette.get(status, ("#1f2937", "#e5e7eb", status))
    return (
        f"<span style='display:inline-block;padding:4px 12px;border-radius:999px;"
        f"font-weight:700;font-size:0.85rem;color:{fg};background:{bg};"
        f"border:1px solid {fg};'>{label}</span>"
    )


def main() -> None:
    st.set_page_config(
        page_title="Aero-FRACAS Multi-Agent Fault-Dispatch Orchestrator",
        page_icon="✈️",
        layout="wide",
    )

    if "session_id" not in st.session_state:
        st.session_state.session_id = f"mro-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "latest_trace" not in st.session_state:
        st.session_state.latest_trace = None
    if "backend_source" not in st.session_state:
        st.session_state.backend_source = "Pending"

    st.title("✈️ Aero-FRACAS Multi-Agent Fault-Dispatch Orchestrator")
    st.caption(
        "Aerospace MRO & FRACAS A2A Orchestration | FAA-H-8083-30B/32B & 14 CFR Part 43 Grounded | "
        f"Active Session: `{st.session_state.session_id}`"
    )

    with st.sidebar:
        st.header("Operations Console")
        st.markdown(f"**Session ID:** `{st.session_state.session_id}`")
        st.markdown(f"**Execution Mode:** `{st.session_state.backend_source}`")
        if st.button("🔄 New MRO Session", use_container_width=True):
            st.session_state.session_id = f"mro-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.latest_trace = None
            st.rerun()
        st.divider()
        st.markdown(
            "**Available Fleet Tail Numbers**\n"
            "- `N402AF` — B737-800 (ATA 29 Hydraulic, `LRU-HYD-440` In Stock)\n"
            "- `N781BX` — A320neo (ATA 79 Engine Oil, `LRU-OIL-210` In Stock)\n"
            "- `N915CR` — CRJ-900 (ATA 34 Avionics, `LRU-AVN-999` Out of Stock)"
        )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    pending_prompt: str | None = None

    with left_col:
        st.subheader("🛠️ MRO Engineer Chat & Quick-Click Scenarios")

        sc_cols = st.columns(2)
        for idx, scenario in enumerate(QUICK_SCENARIOS):
            if sc_cols[idx % 2].button(
                scenario["label"], key=f"scenario_{idx}", use_container_width=True
            ):
                pending_prompt = scenario["prompt"]

        st.divider()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_prompt = st.chat_input(
            "Enter tail number, fault report, LRU part number, or FAA SOP question..."
        )
        user_prompt = pending_prompt or typed_prompt

        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            response_data, source_label = execute_a2a_query(
                user_prompt, st.session_state.session_id
            )
            st.session_state.latest_trace = response_data
            st.session_state.backend_source = source_label
            st.session_state.messages.append(
                {"role": "assistant", "content": response_data["final_response"]}
            )
            st.rerun()

    with right_col:
        st.subheader("📡 Live A2A Execution Trace")
        trace = st.session_state.latest_trace

        if not trace:
            st.info(
                "Select a quick-click scenario or submit a fault report on the left to inspect "
                "live telemetry, FAA SOP RAG similarity scores, and A2A dispatch contracts."
            )
            return

        # Status badge & latency banner
        status = trace["supervisor_status"]
        latency_ms = trace.get("latency_ms", 0.0)
        b_col1, b_col2 = st.columns([1.6, 1.0])
        with b_col1:
            st.markdown(f"**A2A Status:** {_status_badge_html(status)}", unsafe_allow_html=True)
        with b_col2:
            st.metric("Orchestration Latency", f"{latency_ms:.2f} ms")

        triage = trace["triage"]
        guardrail = triage["guardrail"]

        if guardrail.get("redacted_entities"):
            st.warning(
                f"🔒 PII/Credential Redaction Active: {', '.join(guardrail['redacted_entities'])}"
            )

        if guardrail.get("aog_override_triggered"):
            st.error(
                f"🚨 **{guardrail['override_code']}**: {guardrail['override_reason']}\n\n"
                f"**Citation:** {guardrail['regulation_citation']}"
            )

        # Active aircraft telemetry card
        telemetry = triage.get("telemetry")
        st.markdown("#### 🛩️ Active Aircraft Telemetry")
        if telemetry:
            with st.container(border=True):
                st.markdown(
                    f"**{telemetry['tail_number']}** ({telemetry['aircraft_type']}) — "
                    f"`{telemetry['ata_chapter']}` | Fault `{telemetry['fault_code']}` | "
                    f"Severity: **{telemetry['aog_severity']}**"
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Hydraulic PSI", f"{telemetry['hydraulic_psi']:.0f}")
                m2.metric("Oil PSI", f"{telemetry['oil_psi']:.1f}")
                m3.metric("EGT (°C)", f"{telemetry['egt_celsius']:.0f}")
                st.caption(telemetry["fault_description"])
        else:
            st.caption("No live aircraft telemetry attached to this turn.")

        # FAA SOP RAG citations
        st.markdown("#### 📚 Grounded FAA SOP Citations (Cosine Similarity ≥ 0.50)")
        citations = triage.get("sop_citations", [])
        if citations:
            for cite in citations:
                with st.container(border=True):
                    st.markdown(
                        f"**{cite['source']}** — {cite['title']} "
                        f"(`score: {cite['similarity_score']:.4f}`)"
                    )
                    st.progress(min(1.0, float(cite["similarity_score"])))
                    st.caption(f"{cite['regulation_ref']}")
        else:
            st.caption("No FAA SOP chunks retrieved for this turn.")

        # Spares & Dispatch outcome
        spares = trace.get("spares")
        dispatch = trace.get("dispatch")
        if spares or dispatch:
            st.markdown("#### 📦 Spares & Technician Dispatch")
            with st.container(border=True):
                if spares:
                    stock_label = "IN STOCK" if spares["in_stock"] else "OUT OF STOCK (BACKORDERED)"
                    st.markdown(
                        f"**LRU:** `{spares['part_number']}` — {spares['part_name']} | "
                        f"**Status:** `{stock_label}` (Qty: {spares['quantity_available']})"
                    )
                    st.caption(f"Location: {spares['location']}")
                if dispatch:
                    st.success(
                        f"Dispatched **{dispatch['technician_name']}** ({dispatch['specialty']}) | "
                        f"WO `{dispatch['work_order_id']}` | {dispatch['bay_assignment']} "
                        f"(ETA {dispatch['eta_minutes']} min)"
                    )
                elif spares and not spares["in_stock"]:
                    st.warning(
                        "Deadlock Prevention Triggered: `dispatch = None` — Technician dispatch "
                        "halted while LRU is backordered (`ESCALATED_AOG_PROCUREMENT`)."
                    )

        # A2A message envelope timeline
        st.markdown("#### 🔁 A2A Protocol Message Trace")
        for idx, hop in enumerate(trace.get("a2a_trace", []), start=1):
            with st.expander(
                f"{idx}. {hop['sender']} → {hop['recipient']} [{hop['action']}]",
                expanded=False,
            ):
                st.json(hop)


if __name__ == "__main__":
    main()
