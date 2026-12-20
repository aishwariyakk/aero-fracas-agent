"""Typed aerospace MRO tools and Dual-Mode Vector Search RAG engine.

Dual-Mode Operation (controlled via MOCK_MODE env var, default 'true'):
- MOCK_MODE=true: Deterministic local semantic embeddings + structured synthesis
  so pytest, evaluation harnesses, and CI run offline with zero API cost.
- MOCK_MODE=false (with GEMINI_API_KEY set): Uses google-genai SDK with
  `text-embedding-004` for dense vector RAG and `gemini-2.5-flash` for synthesis.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from typing import Any

from agent.knowledge_base import FAA_SOP_CORPUS
from agent.models import (
    AircraftTelemetry,
    SOPChunk,
    SOPSearchResult,
    SparesInventoryResult,
)
from agent.observability import trace_span

logger = logging.getLogger("aero_fracas.tools")

DEFAULT_SIMILARITY_THRESHOLD = 0.50

# Realistic synthetic FRACAS / sensor telemetry dataset
_TELEMETRY_DB: dict[str, dict[str, Any]] = {
    "N402AF": {
        "tail_number": "N402AF",
        "aircraft_type": "Boeing 737-800",
        "ata_chapter": "ATA 29 - Hydraulic Power",
        "fault_code": "HYD-29-402",
        "fault_description": (
            "System A hydraulic pressure drop and active flare-fitting leak at "
            "right main landing gear actuator manifold."
        ),
        "hydraulic_psi": 1420.0,
        "oil_psi": 58.0,
        "egt_celsius": 612.0,
        "aog_severity": "HIGH",
        "recommended_lru": "LRU-HYD-440",
    },
    "N781BX": {
        "tail_number": "N781BX",
        "aircraft_type": "Airbus A320neo",
        "ata_chapter": "ATA 79 - Engine Oil",
        "fault_code": "ENG-79-781",
        "fault_description": (
            "Engine #2 low oil pressure anomaly with master magnetic chip-detector "
            "caution alert and elevated EGT trend."
        ),
        "hydraulic_psi": 2980.0,
        "oil_psi": 22.5,
        "egt_celsius": 785.0,
        "aog_severity": "AOG_CRITICAL",
        "recommended_lru": "LRU-OIL-210",
    },
    "N915CR": {
        "tail_number": "N915CR",
        "aircraft_type": "Bombardier CRJ-900",
        "ata_chapter": "ATA 34 - Navigation / Avionics",
        "fault_code": "AVN-34-915",
        "fault_description": (
            "Primary avionics ARINC bus controller fault and flight management LRU "
            "communication loss on flight deck display."
        ),
        "hydraulic_psi": 3010.0,
        "oil_psi": 56.0,
        "egt_celsius": 590.0,
        "aog_severity": "HIGH",
        "recommended_lru": "LRU-AVN-999",
    },
}

# Hangar and regional depot LRU spares inventory
_SPARES_DB: dict[str, dict[str, Any]] = {
    "LRU-HYD-440": {
        "part_number": "LRU-HYD-440",
        "part_name": "Hydraulic Servo Valve & 37-Deg Flare Manifold Assembly",
        "ata_chapter": "ATA 29 - Hydraulic Power",
        "in_stock": True,
        "quantity_available": 4,
        "location": "Hangar 3 - Bin B14 (DFW Main Base)",
        "lead_time_hours": 0,
        "unit_cost_usd": 6850.0,
    },
    "LRU-OIL-210": {
        "part_number": "LRU-OIL-210",
        "part_name": "Powerplant Oil Pressure Transducer & Scavenge Pump Module",
        "ata_chapter": "ATA 79 - Engine Oil",
        "in_stock": True,
        "quantity_available": 2,
        "location": "Hangar 1 - Powerplant Crib A07 (DFW Main Base)",
        "lead_time_hours": 0,
        "unit_cost_usd": 9420.0,
    },
    "LRU-AVN-999": {
        "part_number": "LRU-AVN-999",
        "part_name": "Integrated Avionics Bus Controller & FMC Processor",
        "ata_chapter": "ATA 34 - Navigation / Avionics",
        "in_stock": False,
        "quantity_available": 0,
        "location": "Regional Depot - BACKORDERED (OEM AOG Desk)",
        "lead_time_hours": 48,
        "unit_cost_usd": 28500.0,
    },
}

# Curated semantic concept clusters for deterministic local dense embeddings
_SEMANTIC_CONCEPTS: list[list[str]] = [
    # 0: Hydraulic lines, flare fittings, leaks, pressure testing
    [
        "hydraulic",
        "fluid line",
        "fluid lines",
        "flare",
        "fitting",
        "fittings",
        "b-nut",
        "leak",
        "leaking",
        "seepage",
        "weep",
        "pressure test",
        "proof test",
        "3000 psi",
        "3,000 psi",
        "hydraulic pressure",
        "actuator",
        "manifold",
        "skydrol",
        "ata 29",
        "hyd-29",
        "lru-hyd-440",
        "torque stripe",
        "8083-30b ch. 9",
        "chapter 9",
    ],
    # 1: Corrosion control, intergranular, exfoliation, surface treatment
    [
        "corrosion",
        "intergranular",
        "exfoliation",
        "pitting",
        "filiform",
        "surface treatment",
        "alodine",
        "chromate",
        "primer",
        "aluminum",
        "blend-out",
        "blend out",
        "skin thickness",
        "oxidation",
        "galvanic",
        "airframe corrosion",
        "turbine corrosion",
        "8083-30b ch. 8",
        "chapter 8",
    ],
    # 2: Non-Destructive Testing (NDT)
    [
        "ndt",
        "non-destructive",
        "nondestructive",
        "dye penetrant",
        "liquid penetrant",
        "fluorescent",
        "eddy current",
        "ultrasonic",
        "bleed-out",
        "dwell time",
        "fastener hole",
        "delamination",
        "subsurface",
        "fatigue crack",
        "nas 410",
        "8083-30b ch. 10",
        "chapter 10",
    ],
    # 3: Powerplant lubrication, oil pressure, chip detector
    [
        "lubrication",
        "oil pressure",
        "oil-pressure",
        "low oil",
        "chip detector",
        "chip-detector",
        "magnetic chip",
        "powerplant",
        "scavenge",
        "bearing",
        "spalling",
        "sliver",
        "fuzz",
        "soap",
        "oil filter",
        "egt",
        "ata 79",
        "eng-79",
        "lru-oil-210",
        "8083-32b ch. 6",
        "chapter 6",
    ],
    # 4: 14 CFR Part 43, return to service, maintenance logs, FRACAS
    [
        "14 cfr",
        "part 43",
        "43.9",
        "43.11",
        "43.5",
        "43.13",
        "return to service",
        "return-to-service",
        "rts",
        "sign-off",
        "signoff",
        "sign off",
        "airworthiness",
        "unairworthy",
        "maintenance record",
        "logbook",
        "fracas",
        "corrective action",
        "discrepancy",
        "placard",
        "certificate number",
        "part 145",
    ],
    # 5: Avionics, electrical bus, continuity, LRU fault isolation
    [
        "avionics",
        "electrical",
        "arinc",
        "bus controller",
        "fmc",
        "flight management",
        "transponder",
        "circuit breaker",
        "continuity",
        "bonding",
        "connector",
        "bite",
        "ata 34",
        "avn-34",
        "lru-avn-999",
        "8083-30b ch. 12",
        "chapter 12",
    ],
]

_LEXICAL_HASH_DIMS = 32
_CORPUS_EMBEDDING_CACHE: dict[str, list[list[float]]] = {}


def is_mock_mode() -> bool:
    """Return True unless MOCK_MODE is explicitly set to 'false' with GEMINI_API_KEY."""
    mock_flag = os.getenv("MOCK_MODE", "true").strip().lower()
    if mock_flag != "false":
        return True
    if not os.getenv("GEMINI_API_KEY", "").strip():
        logger.warning("MOCK_MODE=false requested without GEMINI_API_KEY; falling back to mock.")
        return True
    return False


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _local_semantic_embed(text: str) -> list[float]:
    """Deterministic dense semantic + lexical embedding for offline/mock RAG."""
    lowered = text.lower()
    concept_vec: list[float] = []
    for terms in _SEMANTIC_CONCEPTS:
        hits = 0.0
        for term in terms:
            if " " in term or "-" in term or "." in term:
                if term in lowered:
                    hits += 1.5
            else:
                if re.search(rf"\b{re.escape(term)}\b", lowered):
                    hits += 1.0
        # Smooth saturation so a single focused concept reaches strong activation (~1.0)
        activation = min(1.0, hits / 1.5) if hits > 0 else 0.0
        concept_vec.append(activation * 2.5)

    lexical_vec = [0.0] * _LEXICAL_HASH_DIMS
    tokens = re.findall(r"[a-z0-9]{3,}", lowered)
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "how",
        "check",
        "please",
        "aircraft",
        "need",
        "should",
        "have",
        "are",
    }
    for token in tokens:
        if token in stopwords:
            continue
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = digest[0] % _LEXICAL_HASH_DIMS
        lexical_vec[bucket] += 0.12

    return _l2_normalize(concept_vec + lexical_vec)


def _embed_text(text: str) -> list[float]:
    """Compute dense embedding via google-genai (live) or local semantic encoder (mock)."""
    if not is_mock_mode():
        try:
            from google import genai  # type: ignore[import-not-found]

            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            response = client.models.embed_content(
                model="text-embedding-004",
                contents=text,
            )
            values = list(response.embeddings[0].values)
            return _l2_normalize(values)
        except Exception as exc:  # pragma: no cover - live API fallback
            logger.warning("Live Gemini embedding failed (%s); falling back to local vector.", exc)
    return _local_semantic_embed(text)


def _get_corpus_embeddings(corpus: list[SOPChunk]) -> list[list[float]]:
    mode_key = "mock" if is_mock_mode() else "live"
    if mode_key not in _CORPUS_EMBEDDING_CACHE:
        embeddings: list[list[float]] = []
        for chunk in corpus:
            doc_text = f"{chunk.source} {chunk.title} {' '.join(chunk.keywords)} {chunk.content}"
            embeddings.append(_embed_text(doc_text))
        _CORPUS_EMBEDDING_CACHE[mode_key] = embeddings
    return _CORPUS_EMBEDDING_CACHE[mode_key]


def get_aircraft_telemetry(tail_number: str) -> AircraftTelemetry | None:
    """Retrieve synthetic FRACAS sensor telemetry for a given FAA tail number."""
    normalized = tail_number.strip().upper()
    with trace_span(
        "tool.get_aircraft_telemetry",
        tool_name="get_aircraft_telemetry",
        reasoning_step=f"Fetching FRACAS telemetry for {normalized}",
        extra_attributes={"aircraft.tail_number": normalized},
    ) as attrs:
        record = _TELEMETRY_DB.get(normalized)
        attrs["telemetry.found"] = record is not None
        if record is None:
            return None
        telemetry = AircraftTelemetry(**record)
        attrs["aircraft.ata_chapter"] = telemetry.ata_chapter
        attrs["aircraft.aog_severity"] = telemetry.aog_severity
        return telemetry


def query_faa_sops(
    query_text: str,
    top_k: int = 2,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[SOPSearchResult]:
    """Perform dense vector cosine-similarity RAG over public-domain FAA SOP chunks.

    Filters results strictly by `similarity_threshold` (default 0.50) and returns
    up to `top_k` results ranked in descending similarity order.
    """
    with trace_span(
        "tool.query_faa_sops",
        tool_name="query_faa_sops",
        reasoning_step="Running dense cosine-similarity RAG search over FAA SOP corpus",
        extra_attributes={"rag.top_k": top_k, "rag.threshold": similarity_threshold},
    ) as attrs:
        query_vec = _embed_text(query_text)
        corpus_vecs = _get_corpus_embeddings(FAA_SOP_CORPUS)

        scored: list[SOPSearchResult] = []
        for chunk, doc_vec in zip(FAA_SOP_CORPUS, corpus_vecs):
            score = round(cosine_similarity(query_vec, doc_vec), 4)
            if score >= similarity_threshold:
                scored.append(
                    SOPSearchResult(
                        doc_id=chunk.doc_id,
                        source=chunk.source,
                        title=chunk.title,
                        content=chunk.content,
                        regulation_ref=chunk.regulation_ref,
                        similarity_score=score,
                    )
                )

        scored.sort(key=lambda item: item.similarity_score, reverse=True)
        results = scored[:top_k]
        attrs["rag.hits"] = len(results)
        if results:
            attrs["rag.top_source"] = results[0].source
            attrs["rag.top_score"] = results[0].similarity_score
        return results


def check_spares_inventory(part_number: str) -> SparesInventoryResult:
    """Query hangar and regional depot inventory for an aerospace LRU part number."""
    normalized = part_number.strip().upper()
    with trace_span(
        "tool.check_spares_inventory",
        tool_name="check_spares_inventory",
        reasoning_step=f"Checking hangar spares stock for {normalized}",
        extra_attributes={"spares.part_number": normalized},
    ) as attrs:
        record = _SPARES_DB.get(normalized)
        if record is None:
            result = SparesInventoryResult(
                part_number=normalized,
                part_name="Unlisted Line Replaceable Unit",
                ata_chapter="ATA 00 - Unclassified",
                in_stock=False,
                quantity_available=0,
                location="Not in Hangar Stock - OEM Procurement Required",
                lead_time_hours=72,
                unit_cost_usd=0.0,
            )
        else:
            result = SparesInventoryResult(**record)
        attrs["spares.in_stock"] = result.in_stock
        attrs["spares.quantity"] = result.quantity_available
        return result


def synthesize_triage_summary(
    sanitized_query: str,
    telemetry: AircraftTelemetry | None,
    sop_citations: list[SOPSearchResult],
    prior_history_count: int = 0,
) -> tuple[str, list[str]]:
    """Synthesize a grounded FRACAS triage summary via Gemini 2.5 Flash or mock mode."""
    if not is_mock_mode():
        try:
            from google import genai  # type: ignore[import-not-found]

            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            sop_block = "\n".join(
                f"- [{s.source}] (score={s.similarity_score:.2f}): {s.content}"
                for s in sop_citations
            )
            telemetry_block = (
                telemetry.model_dump_json(indent=2) if telemetry else "No active aircraft telemetry."
            )
            prompt = (
                "You are an FAA-grounded Aerospace MRO & FRACAS Triage Engineer. "
                "Produce a concise, technical triage brief grounded strictly in the "
                "provided telemetry and FAA SOP citations. Do not invent citations.\n\n"
                f"Engineer Query: {sanitized_query}\n"
                f"Telemetry:\n{telemetry_block}\n"
                f"FAA SOP Citations:\n{sop_block or 'None above threshold.'}\n"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            summary = (response.text or "").strip()
            actions = [
                f"Execute procedure per {s.source} ({s.title})." for s in sop_citations
            ] or ["Log discrepancy in FRACAS and perform visual inspection per AMM."]
            if summary:
                return summary, actions
        except Exception as exc:  # pragma: no cover - live API fallback
            logger.warning("Live Gemini synthesis failed (%s); using deterministic synthesis.", exc)

    # Deterministic structured synthesis (zero-cost CI & offline execution)
    parts: list[str] = []
    actions: list[str] = []

    if telemetry is not None:
        parts.append(
            f"FRACAS Triage for {telemetry.tail_number} ({telemetry.aircraft_type}) — "
            f"{telemetry.ata_chapter} | Fault {telemetry.fault_code} "
            f"[{telemetry.aog_severity}]: {telemetry.fault_description} "
            f"(Hyd: {telemetry.hydraulic_psi:.0f} PSI, Oil: {telemetry.oil_psi:.1f} PSI, "
            f"EGT: {telemetry.egt_celsius:.0f}°C)."
        )
        actions.append(
            f"Open FRACAS corrective work order for {telemetry.tail_number} "
            f"under {telemetry.ata_chapter} ({telemetry.fault_code})."
        )
    else:
        parts.append(
            "FRACAS Technical Advisory (no specific tail telemetry attached): "
            f"Analyzed query '{sanitized_query}'."
        )

    if sop_citations:
        cite_str = ", ".join(
            f"{c.source} (sim={c.similarity_score:.2f})" for c in sop_citations
        )
        parts.append(f"Grounded FAA SOP Guidance: {cite_str}.")
        for citation in sop_citations:
            actions.append(
                f"Follow {citation.source} ({citation.title}) — {citation.regulation_ref}."
            )
    else:
        parts.append(
            "No FAA SOP chunks met the 0.50 cosine similarity threshold for this query; "
            "consult the aircraft-specific AMM/SRM directly."
        )
        actions.append("Consult OEM Aircraft Maintenance Manual (AMM) and log FRACAS entry.")

    if prior_history_count > 0 and telemetry is not None:
        parts.append(
            f"Session continuity retained from prior turn(s) for active aircraft "
            f"{telemetry.tail_number}."
        )

    return " ".join(parts), actions
