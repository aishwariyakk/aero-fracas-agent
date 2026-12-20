# Aero-FRACAS System Architecture & Engineering Guide

This document is the complete technical reference for **`aero-fracas-agent`**, an enterprise Aerospace MRO & FRACAS Multi-Agent Fault-Dispatch Orchestrator. It captures the exact end-to-end execution flow, Agent-to-Agent (A2A) protocol contracts, module responsibilities, and core engineering rationale so any engineer can immediately trace, extend, or deploy the system to production.

---

## 1. End-to-End System Flowchart

Every inbound maintenance query enters through the Streamlit MRO Dashboard (`ui/app.py`) or directly via the FastAPI microservice (`app/main.py`) and is coordinated by `MROSupervisorAgent`. Deterministic safety guardrails and SQLite session hydration always execute before logistics routing or technician dispatch.

```mermaid
flowchart TD
    User["MRO Engineer / Line Controller"] --> UI["Streamlit MRO Dashboard (ui/app.py :8501)"]
    UI -->|"POST /agent/query (or local fallback)"| API["FastAPI Microservice (app/main.py :8080)"]
    API --> Sup["MROSupervisorAgent.orchestrate()"]

    Sup -->|"A2AMessage: TRIAGE_FAULT"| Triage["FRACASTriageAgent.run_triage()"]

    subgraph TriagePipeline ["Guarded Stateful Triage Pipeline"]
        Triage --> Guard["evaluate_guardrails() — PII Redaction + 14 CFR 43 Rules"]
        Guard -->|"aog_override_triggered == True"| OverrideShortCircuit["Short-Circuit: Log Grounding Event to SQLite"]
        Guard -->|"Safe & Sanitized"| MemLoad[("SQLiteSessionStore.get_session() — WAL Mode")]
        MemLoad --> TailResolve["Extract FAA Tail Number (N\\d+[A-Z]+) or Inherit from Context"]
        TailResolve --> Telemetry["get_aircraft_telemetry()"]
        TailResolve --> RAG["query_faa_sops() — Dual-Mode Dense Cosine RAG (tau >= 0.50)"]
        Telemetry --> Synth["synthesize_triage_summary() — Mock or Gemini 2.5 Flash"]
        RAG --> Synth
        Synth --> MemSave[("SQLiteSessionStore.append_turn()")]
    end

    OverrideShortCircuit -->|"A2AMessage: TRIAGE_RESULT (override=True)"| SupCheck
    MemSave -->|"A2AMessage: TRIAGE_RESULT"| SupCheck{"AOG Safety Override Active?"}

    SupCheck -->|"Yes"| AOGDesk["AOGSafetyAuthority — ENFORCE_AOG_GROUNDING"]
    AOGDesk --> StatusOverride(["Return: AOG_GROUNDING_OVERRIDE (spares=None, dispatch=None)"])

    SupCheck -->|"No"| IntentGate{"_has_parts_or_dispatch_intent(sanitized_user_query)?"}
    IntentGate -->|"No (Informational / SOP Query Only)"| StatusInfo(["Return: COMPLETED (Triage + SOP Citations Only)"])

    IntentGate -->|"Yes + Target LRU Resolved"| Spares["SparesInventoryAgent — CHECK_SPARES_INVENTORY"]
    Spares --> StockGate{"spares.in_stock == True?"}

    StockGate -->|"True (In Stock)"| Dispatch["TechnicianDispatchAgent — DISPATCH_TECHNICIAN"]
    Dispatch --> StatusDone(["Return: COMPLETED (Telemetry + SOPs + Spares + Dispatch)"])

    StockGate -->|"False (Backordered)"| Procurement["AOGProcurementDesk — ESCALATE_BACKORDER_PROCUREMENT"]
    Procurement --> StatusEscalated(["Return: ESCALATED_AOG_PROCUREMENT (dispatch = None)"])

    Sup -. "OpenTelemetry Spans (trace_span)" .-> OTEL["StructuredJSONSpanExporter / Google Cloud Trace"]
```

---

## 2. A2A Protocol Sequence Diagrams

All cross-agent communication uses immutable, typed Pydantic v2 `A2AMessage` envelopes (`agent/models.py`) rather than ad-hoc dictionaries or untyped strings:

```python
class A2AMessage(BaseModel):
    sender: str            # Originating agent identifier
    recipient: str         # Target specialist agent or escalation desk
    action: str            # Canonical A2A verb
    payload: dict[str, Any]
    timestamp: str         # UTC ISO-8601
```

### 2.1 Happy Path — In-Stock Hydraulic Leak Dispatch (`N402AF` / `LRU-HYD-440`)

When a required Line Replaceable Unit (LRU) is confirmed in hangar stock (`in_stock == True`), the orchestrator completes a 6-envelope A2A handshake and assigns a certificated FAA A&P specialist.

```mermaid
sequenceDiagram
    autonumber
    actor Engineer as MRO Engineer
    participant API as FastAPI (/agent/query)
    participant Sup as MROSupervisorAgent
    participant Triage as FRACASTriageAgent
    participant Guard as Guardrails & SQLite
    participant Spares as SparesInventoryAgent
    participant Dispatch as TechnicianDispatchAgent

    Engineer->>API: POST /agent/query ("N402AF hydraulic leak, check LRU-HYD-440 and dispatch")
    API->>Sup: orchestrate(query, session_id)

    Sup->>Triage: A2AMessage [action="TRIAGE_FAULT", payload={session_id}]
    Triage->>Guard: evaluate_guardrails(query) -> Safe, sanitized_text
    Triage->>Guard: get_session(session_id) + get_aircraft_telemetry("N402AF")
    Triage->>Triage: query_faa_sops(rag_query, top_k=2, tau=0.50) -> FAA-H-8083-30B Ch. 9
    Triage->>Guard: append_turn(session_id, context_updates, tool_calls)
    Triage-->>Sup: A2AMessage [action="TRIAGE_RESULT", payload={tail_number="N402AF", aog_override=False, sop_sources}]

    Note over Sup: Inspect sanitized_user_query ONLY -> wants_logistics=True, target_part="LRU-HYD-440"

    Sup->>Spares: A2AMessage [action="CHECK_SPARES_INVENTORY", payload={part_number="LRU-HYD-440", tail_number="N402AF"}]
    Spares-->>Sup: A2AMessage [action="SPARES_INVENTORY_RESULT", payload={in_stock=True, quantity_available=4, location="Hangar 3 - Bin B14"}]

    Sup->>Dispatch: A2AMessage [action="DISPATCH_TECHNICIAN", payload={tail_number="N402AF", part_number="LRU-HYD-440", ata_chapter="ATA 29", parts_location}]
    Dispatch-->>Sup: A2AMessage [action="DISPATCH_CONFIRMED", payload={dispatch_id, technician_name="Elena Vance", specialty="Airframe", work_order_id, eta_minutes=15}]

    Sup-->>API: OrchestratorResponse [supervisor_status="COMPLETED", spares=..., dispatch=..., a2a_trace=6 hops]
    API-->>Engineer: HTTP 200 JSON (Telemetry + FAA SOPs + Spares + Dispatch + A2A Trace)
```

![In-Stock A2A Protocol Trace](../assets/ui-instock-trace.png)

### 2.2 Deadlock-Prevention Path — Out-of-Stock Backorder Escalation (`N915CR` / `LRU-AVN-999`)

When the spares check returns `in_stock == False`, `MROSupervisorAgent` halts technician dispatch (`dispatch = None`) and emits a 5th A2A envelope directly to `AOGProcurementDesk` with status `ESCALATED_AOG_PROCUREMENT`.

```mermaid
sequenceDiagram
    autonumber
    actor Engineer as MRO Engineer
    participant API as FastAPI (/agent/query)
    participant Sup as MROSupervisorAgent
    participant Triage as FRACASTriageAgent
    participant Spares as SparesInventoryAgent
    participant Proc as AOGProcurementDesk

    Engineer->>API: POST /agent/query ("N915CR avionics bus failure, check LRU-AVN-999 and dispatch")
    API->>Sup: orchestrate(query, session_id)

    Sup->>Triage: A2AMessage [action="TRIAGE_FAULT", payload={session_id}]
    Triage-->>Sup: A2AMessage [action="TRIAGE_RESULT", payload={tail_number="N915CR", aog_override=False, sop_sources=["FAA-H-8083-30B Ch. 12"]}]

    Note over Sup: Inspect sanitized_user_query ONLY -> wants_logistics=True, target_part="LRU-AVN-999"

    Sup->>Spares: A2AMessage [action="CHECK_SPARES_INVENTORY", payload={part_number="LRU-AVN-999", tail_number="N915CR"}]
    Spares-->>Sup: A2AMessage [action="SPARES_INVENTORY_RESULT", payload={in_stock=False, quantity_available=0, lead_time_hours=48}]

    Note over Sup: Deadlock Guard Triggered: in_stock == False -> TechnicianDispatchAgent NEVER invoked (dispatch = None)

    Sup->>Proc: A2AMessage [action="ESCALATE_BACKORDER_PROCUREMENT", payload={part_number="LRU-AVN-999", tail_number="N915CR", lead_time_hours=48, reason}]
    Sup-->>API: OrchestratorResponse [supervisor_status="ESCALATED_AOG_PROCUREMENT", spares=..., dispatch=None, a2a_trace=5 hops]
    API-->>Engineer: HTTP 200 JSON (Telemetry + FAA SOPs + Backorder Escalation + 5-Step A2A Trace)
```

![Deadlock Prevention Trace](../assets/ui-deadlock-trace.png)

### 2.3 Canonical A2A Contract Registry

| Sender | Recipient | Action | Trigger & Contract Semantics |
| :--- | :--- | :--- | :--- |
| `MROSupervisorAgent` | `FRACASTriageAgent` | `TRIAGE_FAULT` | Initiates guarded telemetry lookup, session recall, and FAA SOP RAG. |
| `FRACASTriageAgent` | `MROSupervisorAgent` | `TRIAGE_RESULT` | Returns tail number, guardrail outcome, and grounded SOP source list. |
| `MROSupervisorAgent` | `AOGSafetyAuthority` | `ENFORCE_AOG_GROUNDING` | Emitted on catastrophic flight-safety match; forces `spares=None`, `dispatch=None`. |
| `MROSupervisorAgent` | `SparesInventoryAgent` | `CHECK_SPARES_INVENTORY` | Queries hangar/depot LRU stock when user query expresses parts/dispatch intent. |
| `SparesInventoryAgent` | `MROSupervisorAgent` | `SPARES_INVENTORY_RESULT` | Returns deterministic `in_stock`, quantity, location, unit cost, and lead time. |
| `MROSupervisorAgent` | `AOGProcurementDesk` | `ESCALATE_BACKORDER_PROCUREMENT` | Emitted when `in_stock == False`; enforces `dispatch = None` deadlock prevention. |
| `MROSupervisorAgent` | `TechnicianDispatchAgent` | `DISPATCH_TECHNICIAN` | Routes in-stock work order to Airframe, Powerplant, or Avionics specialty roster. |
| `TechnicianDispatchAgent` | `MROSupervisorAgent` | `DISPATCH_CONFIRMED` | Returns `dispatch_id`, FAA cert metadata, hangar bay, `work_order_id`, and ETA. |

---

## 3. Module-by-Module Code Walkthrough

| Module | Layer | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| [`agent/models.py`](../agent/models.py) | Domain Contracts | Pydantic v2 schemas: `AircraftTelemetry`, `SOPChunk`, `SOPSearchResult`, `SparesInventoryResult`, `TechnicianDispatch`, `GuardrailResult`, `A2AMessage`, `TriageResponse`, `OrchestratorResponse`. Enforces strict status literals (`COMPLETED`, `ESCALATED_AOG_PROCUREMENT`, `AOG_GROUNDING_OVERRIDE`) and bounded similarity scores (`0.0–1.0`). |
| [`agent/knowledge_base.py`](../agent/knowledge_base.py) | Grounding Corpus | `FAA_SOP_CORPUS` containing 6 authentic public-domain chunks across `FAA-H-8083-30B` (Ch. 8 Corrosion, Ch. 9 Hydraulics, Ch. 10 NDT, Ch. 12 Avionics), `FAA-H-8083-32B` (Ch. 6 Powerplant Lubrication), and `14 CFR Part 43.9 / 43.11` (Maintenance Records & RTS). |
| [`agent/memory.py`](../agent/memory.py) | Persistence | `SessionRecord` & `SQLiteSessionStore` implementing thread-safe SQLite storage in WAL mode (`PRAGMA journal_mode=WAL`). Persists `history`, active aircraft `context` (`tail_number`, `ata_chapter`, `severity`, `telemetry`), and `tool_calls` via `get_session`, `save_session`, `append_turn`, `list_sessions`, and `delete_session`. |
| [`agent/guardrails.py`](../agent/guardrails.py) | Safety & Compliance | `redact_pii()` scrubs `API_KEY` (Gemini/OpenAI/GitHub/Bearer tokens), `EMAIL`, and `EMPLOYEE_ID` (`EMP-`, `EID-`, `MECH-`, badge IDs). `evaluate_guardrails()` runs deterministic regex rules for uncontained engine failures, in-flight hydraulic loss, and primary structural cracks, returning `AOG_GROUNDING_OVERRIDE` citing `14 CFR Part 43 (§§ 43.5, 43.11(b), 43.13)`. |
| [`agent/tools.py`](../agent/tools.py) | Tools & Dual-Mode RAG | Implements `is_mock_mode()`, `get_aircraft_telemetry()` (`N402AF`, `N781BX`, `N915CR`), `check_spares_inventory()` (`LRU-HYD-440`, `LRU-OIL-210`, `LRU-AVN-999`), `query_faa_sops()` (L2-normalized dense cosine similarity with `DEFAULT_SIMILARITY_THRESHOLD = 0.50`), and `synthesize_triage_summary()` (live `gemini-2.5-flash` or deterministic structured synthesis). |
| [`agent/triage_agent.py`](../agent/triage_agent.py) | Triage Specialist | `FRACASTriageAgent` executes the 6-step pipeline: (1) guardrails, (2) SQLite session recall & FAA N-number extraction (`N\d+[A-Z]+`), (3) AOG override short-circuit, (4) telemetry lookup, (5) FAA SOP vector search RAG, and (6) synthesis + SQLite persistence. |
| [`agent/supervisor_agent.py`](../agent/supervisor_agent.py) | A2A Orchestrator | Defines `SparesInventoryAgent`, `TechnicianDispatchAgent` (specialty routing across Airframe, Powerplant, and Avionics rosters), and `MROSupervisorAgent`. Enforces input-only logistics intent detection (`_has_parts_or_dispatch_intent`), LRU resolution (`_resolve_target_part`), and stock-gated dispatch deadlock prevention. |
| [`agent/observability.py`](../agent/observability.py) | Telemetry & Tracing | `configure_tracing()`, `StructuredJSONSpanExporter`, `trace_span()`, and `get_recent_spans()`. Instruments agent and tool spans with PII-sanitized semantic attributes (`tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `a2a.status`) and optional Google Cloud Trace export (`ENABLE_CLOUD_TRACE=true`). |
| [`app/main.py`](../app/main.py) | REST API | FastAPI application factory `create_app(db_path=...)` with CORS, thread-safe `MetricsTracker`, and endpoints: `GET /health`, `POST /agent/chat` (`TriageResponse`), `POST /agent/query` (`OrchestratorResponse`), and `GET /metrics`. |
| [`ui/app.py`](../ui/app.py) | Operations Console | Two-panel Streamlit dashboard (`:8501`) with 4 one-click MRO scenarios, session management, live `POST /agent/query` integration with automatic local in-process fallback, telemetry metrics, RAG similarity progress bars, spares/dispatch cards, and expandable A2A envelope inspector. |
| [`scripts/run_eval.py`](../scripts/run_eval.py) | Evaluation Harness | Runs all 6 single- and multi-turn test cases in `evals/golden_dataset.json` against an isolated temporary SQLite database, validates grounding scores, safety overrides, deadlock behavior, and zero PII leakage, and emits a Markdown scorecard with pass/fail exit code for CI. |

---

## 4. Core Engineering Decisions (The "Why")

### 4.1 Deterministic Pre-LLM AOG Safety Overrides (`14 CFR Part 43`)

**Decision:** `evaluate_guardrails()` executes synchronously **before** any RAG retrieval, LLM synthesis, or sub-agent invocation—and immediately short-circuits both `FRACASTriageAgent` and `MROSupervisorAgent` when triggered.

**Why:**
- Probabilistic LLM alignment cannot serve as the primary airworthiness barrier in regulated aviation maintenance. Prompt phrasing, temperature variance, or retrieved handbook context could otherwise cause a model to suggest routine troubleshooting for a catastrophic event.
- By evaluating compiled regex patterns in `agent/guardrails.py` ahead of inference, catastrophic events—**uncontained engine/rotor failure**, **active/total in-flight hydraulic loss**, and **primary structural/spar/bulkhead cracks**—deterministically return `AOG_GROUNDING_OVERRIDE` citing `14 CFR Part 43 (§§ 43.5, 43.11(b), 43.13)`.
- PII and credential redaction (`API_KEY`, `EMAIL`, `EMPLOYEE_ID`) runs in the same pre-execution pass so secrets never enter downstream prompts, `sessions.db`, or OpenTelemetry span attributes.

### 4.2 Input-Only Intent Detection & Stock-Gated Deadlock Prevention

**Decision:** `MROSupervisorAgent._has_parts_or_dispatch_intent()` evaluates **strictly the sanitized user input query** (never retrieved FAA SOP text or synthesized summaries), and `TechnicianDispatchAgent` is invoked **only** when `spares.in_stock == True`.

**Why:**
- **Eliminating RAG-Text Contamination:** Authentic FAA handbooks naturally contain operational keywords such as *"replace"*, *"install"*, *"LRU"*, *"pressure transducer"*, and *"technician"*. Evaluating dispatch intent against combined RAG output causes purely informational regulatory questions (e.g., *"What are the 14 CFR Part 43.9 maintenance record rules for N402AF?"*) to trigger spurious inventory checks and mechanic dispatches. Inspecting only `triage.guardrail.sanitized_text` preserves strict intent separation.
- **Eliminating Hangar Callout Deadlocks:** Dispatching an FAA A&P technician to a line bay for a backordered LRU (`LRU-AVN-999`, `quantity_available=0`, `lead_time_hours=48`) wastes 30–90 minutes of technician time and blocks AOG bay allocation. Enforcing `in_stock == False` → `dispatch = None` + `ESCALATED_AOG_PROCUREMENT` guarantees zero wasted callouts and automatically notifies `AOGProcurementDesk`.

### 4.3 SQLite WAL-Mode Persistence & Production Cloud Migration Path

**Decision:** `SQLiteSessionStore` (`agent/memory.py`) persists multi-turn conversation history, active aircraft context, and tool audit logs to disk in **Write-Ahead Logging (`PRAGMA journal_mode=WAL`)** mode rather than volatile in-memory Python dictionaries.

**How It Works Across Turns & Restarts:**
- On Turn 1 (`"Analyze hydraulic drop on N402AF"`), `FRACASTriageAgent` extracts `N402AF` via `TAIL_NUMBER_REGEX`, fetches telemetry, and commits `{"tail_number": "N402AF", "ata_chapter": ..., "severity": ..., "telemetry": ...}` atomically in `append_turn()`.
- On Turn 2 (`"What are the 14 CFR Part 43.9 sign-off rules for that aircraft?"`), no tail number appears in the prompt; `FRACASTriageAgent` hydrates `N402AF` from `sessions.db` even if the FastAPI process or Docker container restarted between turns.
- WAL mode separates read snapshots from append-only writes (`sessions.db-wal` / `sessions.db-shm`), avoiding reader-writer lock contention under concurrent FastAPI requests while retaining full ACID durability.

**Production Scaling Mapping (Cloud Run):**

| Deployment Tier | Backing Store | Operational Tradeoffs |
| :--- | :--- | :--- |
| **Local / Single-Node Docker Compose** | Local SQLite volume (`fracas_data:/app/data/sessions.db`) | Zero external infrastructure; instant durability across container restarts. |
| **Single-Instance Cloud Run (`--max-instances=1`)** | SQLite on Cloud Storage FUSE / Filestore NFS | Minimal cost for single-station pilots; avoids multi-writer SQLite lock contention. |
| **Multi-Instance Cloud Run (Enterprise HA)** | **Cloud SQL (PostgreSQL)** or **Cloud Firestore** | Required for horizontal autoscaling across stateless revisions. Because `FRACASTriageAgent` and `MROSupervisorAgent` depend only on the narrow store contract (`get_session`, `save_session`, `append_turn`), swapping SQLite for Cloud SQL (JSONB `history`/`context`/`tool_calls` columns) or Firestore documents requires zero changes to agent orchestration logic. |

### 4.4 Dual-Mode Engine (`MOCK_MODE=true` vs. Live `google-genai`) & RAG Similarity Math

**Decision:** `agent/tools.py` abstracts both embeddings and triage synthesis behind `is_mock_mode()`, defaulting to `MOCK_MODE=true` (and gracefully falling back if `GEMINI_API_KEY` is absent).

**Why:**
- **Zero-Cost, Deterministic CI/CD:** GitHub Actions (`.github/workflows/ci.yml`) executes all 18 Pytest tests and all 6 golden evaluation cases (`scripts/run_eval.py`) on every push and PR with **zero external API spend**, zero rate-limit flakiness, and reproducible similarity scores.
- **Seamless Live Gemini Promotion:** Setting `MOCK_MODE=false` with `GEMINI_API_KEY` switches `_embed_text()` to `google-genai` `text-embedding-004` and `synthesize_triage_summary()` to `gemini-2.5-flash` while keeping all A2A contracts, guardrails, and similarity thresholds identical.

**Dense Vector Cosine-Similarity Formulation:**
In offline mode, `_local_semantic_embed()` encodes text into a 38-dimensional L2-normalized dense vector combining 6 curated aerospace domain concept clusters (`ATA 29` Hydraulics, `ATA 51` Corrosion, `ATA 05/51` NDT, `ATA 79` Powerplant Oil, `14 CFR Part 43` RTS, `ATA 24/34` Avionics) with 32 SHA-256 lexical hash buckets. Both offline and live `text-embedding-004` vectors are scored identically:

$$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}, \qquad \operatorname{sim}(\mathbf{q}, \mathbf{d}) = \hat{\mathbf{q}} \cdot \hat{\mathbf{d}} \in [0, 1]$$

- **Precision Cutoff ($\tau = 0.50$):** Chunks scoring below `0.50` are filtered out in `query_faa_sops()` to eliminate hallucinated regulatory citations on out-of-domain queries.
- **Corpus Caching:** `_CORPUS_EMBEDDING_CACHE` caches corpus vectors per execution mode (`"mock"` / `"live"`), keeping per-turn retrieval latency in the single-digit millisecond range locally.

### 4.5 OpenTelemetry Span Schema & Google Cloud Trace Integration

**Decision:** `agent/observability.py` wraps every orchestrator, specialist agent, and tool boundary with `trace_span()`, recording standardized semantic attributes and automatically sanitizing string values through `redact_pii()`.

| Span Name | Core Attributes | Captured Signal |
| :--- | :--- | :--- |
| `agent.mro_supervisor` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `a2a.status`, `session.id` | Root end-to-end A2A orchestration span and final status (`COMPLETED`, `ESCALATED_AOG_PROCUREMENT`, `AOG_GROUNDING_OVERRIDE`). |
| `agent.fracas_triage` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `a2a.status`, `session.id`, `rag.citation_count`, `guardrail.override_code` | Guardrail evaluation, SQLite memory lookup, and grounded triage latency. |
| `tool.get_aircraft_telemetry` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `aircraft.tail_number`, `telemetry.found`, `aircraft.ata_chapter`, `aircraft.aog_severity` | FRACAS sensor snapshot lookup hit rate and latency. |
| `tool.query_faa_sops` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `rag.top_k`, `rag.threshold`, `rag.hits`, `rag.top_source`, `rag.top_score` | Vector search precision, top citation confidence, and retrieval latency. |
| `agent.spares_inventory` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `spares.part_number`, `a2a.status` | Hangar/depot inventory decision (`IN_STOCK` vs. `BACKORDERED`). |
| `tool.check_spares_inventory` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `spares.part_number`, `spares.in_stock`, `spares.quantity` | Underlying inventory tool lookup telemetry. |
| `agent.technician_dispatch` | `tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `dispatch.specialty`, `aircraft.tail_number`, `a2a.status` | Certificated A&P Airframe/Powerplant/Avionics dispatch confirmation. |

**Exporter Pipeline:**
- **Local / CI Default:** `StructuredJSONSpanExporter` attached via `SimpleSpanProcessor` stores the last 200 spans in an in-memory ring buffer (`get_recent_spans()`) and emits structured JSON logs when `OTEL_CONSOLE_EXPORT=true`.
- **Google Cloud Production:** Enabling `ENABLE_CLOUD_TRACE=true` attaches `CloudTraceSpanExporter` via `BatchSpanProcessor` so distributed parent-child traces across FastAPI, agents, and tools stream asynchronously into **Google Cloud Trace** on Cloud Run without blocking request latency.
