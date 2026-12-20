# Aero-FRACAS Complete Concepts & Agentic Engineering Guide

> **How to use this document:** Whether you are encountering **Agentic AI, RAG, FastAPI, Docker, or OpenTelemetry** for the first time—or preparing to defend an enterprise multi-agent architecture in a Staff/Principal Engineer interview—this single guide breaks down **every concept, feature, and tool** inside `aero-fracas-agent` in plain English, explains **why** it exists, shows **how** it is implemented in this codebase, and summarizes how an experienced engineer talks about it.

---

## Table of Contents

1. [The Big Picture: Aerospace MRO & Why This PoC Exists](#1-the-big-picture-aerospace-mro--why-this-poc-exists)
2. [Core Agentic AI Concepts: From Chatbot to Multi-Agent System](#2-core-agentic-ai-concepts-from-chatbot-to-multi-agent-system)
3. [Grounding AI in Facts: RAG, Embeddings & Cosine Similarity](#3-grounding-ai-in-facts-rag-embeddings--cosine-similarity)
4. [Safety & Governance: Deterministic Guardrails & PII Redaction](#4-safety--governance-deterministic-guardrails--pii-redaction)
5. [Memory & Persistence: SQLite, WAL Mode & Cloud Scaling](#5-memory--persistence-sqlite-wal-mode--cloud-scaling)
6. [The Application Stack: Python, Pydantic, FastAPI & Streamlit](#6-the-application-stack-python-pydantic-fastapi--streamlit)
7. [Observability, Testing & AI Evaluation Harnesses](#7-observability-testing--ai-evaluation-harnesses)
8. [DevOps & Cloud Deployment: Git, CI/CD, Docker & Cloud Run](#8-devops--cloud-deployment-git-cicd-docker--cloud-run)
9. [Life of a Single Request: Putting Every Concept Together](#9-life-of-a-single-request-putting-every-concept-together)
10. [A–Z Quick-Reference Glossary](#10-az-quick-reference-glossary)

---

## 1. The Big Picture: Aerospace MRO & Why This PoC Exists

Before writing a single line of AI code, production engineering starts with the **domain problem**.

### Key Aerospace Terms Demystified

| Term | Plain-English Meaning | How It Appears in `aero-fracas-agent` |
| :--- | :--- | :--- |
| **MRO** | **Maintenance, Repair, and Overhaul** — the hangars, technicians, spare parts warehouses, and inspection workflows that keep aircraft safe and airworthy. | The overall platform simulates an airline Maintenance Control Center (MCC). |
| **FRACAS** | **Failure Reporting, Analysis, and Corrective Action System** — a formal engineering loop that logs every fault, investigates its root cause, and tracks the fix so failures don't repeat. | `FRACASTriageAgent` correlates sensor faults, FAA procedures, and work-order actions. |
| **AOG** | **Aircraft on Ground** — the highest-urgency status in aviation: a plane cannot fly until fixed, costing an airline tens of thousands of dollars per hour in delays. | `aog_severity` (`AOG_CRITICAL`, `HIGH`, `MODERATE`, `ROUTINE`) and `AOG_GROUNDING_OVERRIDE`. |
| **LRU** | **Line Replaceable Unit** — a modular aircraft component (like a hydraulic valve or avionics box) designed to be swapped quickly right at the gate or hangar bay. | `LRU-HYD-440` (hydraulics), `LRU-OIL-210` (engine oil), `LRU-AVN-999` (avionics). |
| **ATA iSpec 2200 Chapters** | The universal numbering standard for commercial aircraft systems (e.g., `ATA 29` = Hydraulics, `ATA 34` = Navigation/Avionics, `ATA 79` = Engine Oil). | Used in telemetry (`agent/tools.py`) and to route the right mechanic specialty. |
| **FAA-H-8083-30B / 32B** | Official public-domain **FAA Aviation Maintenance Technician Handbooks** (General & Powerplant) describing approved inspection and repair methods. | Indexed as grounded Standard Operating Procedures (SOPs) in `agent/knowledge_base.py`. |
| **14 CFR Part 43 & RTS** | **Title 14, Code of Federal Regulations, Part 43** — US federal aviation law governing maintenance records (`§ 43.9`), unairworthy notices (`§ 43.11`), and **Return-to-Service (RTS)** sign-off before a plane may legally fly again. | Enforced by deterministic safety overrides (`agent/guardrails.py`) and cited in RAG. |
| **A&P Mechanic** | An FAA-certificated **Airframe & Powerplant** technician legally authorized to maintain and sign off aircraft work. | `TechnicianDispatchAgent` dispatches certified Airframe, Powerplant, or Avionics specialists. |
| **NDT** | **Non-Destructive Testing** — inspecting metal/composites for cracks without damaging the part (dye penetrant, eddy current, ultrasonic). | Covered in SOP chunk `FAA-30B-CH10-NDT`. |

### The 3 Real-World Problems This System Solves
1. **Wasted Hangar Dispatches (Deadlocks):** Sending a specialist to an aircraft bay when the replacement part is out of stock wastes 30–90 minutes and blocks bay capacity.
2. **Safety & Legal Liability:** A standard AI chatbot might politely suggest troubleshooting steps for a catastrophic structural crack instead of immediately grounding the aircraft under `14 CFR Part 43`.
3. **Lost Context Across Turns & Restarts:** Engineers discuss a plane (`N402AF`) in message 1, then ask *"What sign-off rules apply to that aircraft?"* in message 2. If the app restarts or forgets context, triage breaks down.

---

## 2. Core Agentic AI Concepts: From Chatbot to Multi-Agent System

### What is an LLM?
A **Large Language Model (LLM)** (like Google's **Gemini 2.5 Flash**) is a neural network trained on massive amounts of text to predict and generate language.
- **Strength:** Great at reading messy human queries and summarizing technical findings into clear English.
- **Weakness:** It is **probabilistic** (it predicts likely words, not guaranteed facts), has no direct access to your live inventory database, and has no memory between API calls unless you build one.

### What is an AI Agent?
An **AI Agent** wraps an LLM (or structured decision engine) with **four capabilities** so it can actually *do work* instead of just chatting:
1. **Reasoning / Orchestration:** Deciding which step to take next.
2. **Tools (Function Calling):** Calling deterministic Python functions (database lookups, sensor APIs, vector search).
3. **Memory:** Remembering previous turns and active work-order context.
4. **Guardrails:** Hard rules that block unsafe actions and protect private data.

### Single-Agent vs. Multi-Agent Architecture
- **Why not put everything in one giant agent?** A single "do-everything" prompt becomes bloated, hard to test, and prone to mixing up responsibilities (e.g., hallucinating inventory numbers while reading a handbook).
- **How `aero-fracas-agent` does it:** It uses the **Supervisor Pattern** (`agent/supervisor_agent.py`) with 4 focused roles:
  1. **`MROSupervisorAgent` (The Manager):** Receives the request, enforces workflow order, prevents deadlocks, and assembles the final answer.
  2. **`FRACASTriageAgent` (The Diagnostician):** Runs guardrails, remembers the active tail number, pulls aircraft telemetry, and searches FAA handbooks.
  3. **`SparesInventoryAgent` (The Warehouse Clerk):** Checks hangar/depot stock for a specific LRU part number.
  4. **`TechnicianDispatchAgent` (The Dispatcher):** Assigns the right certified specialist (Airframe, Powerplant, or Avionics) and generates a work order (`WO-...`).

### What is the A2A (Agent-to-Agent) Protocol?
- **Plain English:** When two coworkers hand off a critical task in aviation, they don't whisper vague notes—they fill out a standardized form with *From*, *To*, *Action*, *Details*, and *Timestamp*.
- **In Code (`agent/models.py`):** Every handoff between agents is wrapped in a strict **`A2AMessage`** Pydantic object:
  ```python
  class A2AMessage(BaseModel):
      sender: str            # e.g., "MROSupervisorAgent"
      recipient: str         # e.g., "SparesInventoryAgent"
      action: str            # e.g., "CHECK_SPARES_INVENTORY"
      payload: dict[str, Any]
      timestamp: str         # UTC ISO-8601
  ```
- **Why Experienced Engineers Love This:** Every decision path becomes **auditable, replayable, and type-checked**. In the Streamlit UI's right panel, you can expand every single A2A envelope to prove *why* a technician was or wasn't dispatched.

### What is Tool Calling (Function Calling)?
Instead of asking an LLM *"Hey, do we have `LRU-HYD-440` in Hangar 3?"* (which it cannot know), the agent calls a real, typed Python function—like `get_aircraft_telemetry("N402AF")` or `check_spares_inventory("LRU-HYD-440")` in `agent/tools.py`. The code returns exact structured data, eliminating guesswork.

### Deadlock Prevention & RAG-Text Contamination (A Senior-Level Agent Pattern)
This repo highlights **two subtle bugs** that routinely break real-world enterprise agents:
1. **Backorder Deadlock:** If a user says *"Check `LRU-AVN-999` and dispatch a technician"*, a naive agent calls both tools blindly. Our `MROSupervisorAgent` enforces a **finite state machine**:
   - Check stock first (`SparesInventoryAgent`).
   - If `spares.in_stock == True` → transition to `TechnicianDispatchAgent` → status `COMPLETED`.
   - If `spares.in_stock == False` → **halt dispatch (`dispatch = None`)** → route to `AOGProcurementDesk` → status `ESCALATED_AOG_PROCUREMENT`.
2. **RAG-Text Contamination:** Suppose an engineer asks a purely informational question: *"What are the 14 CFR Part 43.9 maintenance record rules?"* The retrieved FAA handbook paragraph contains words like *"replacement"*, *"install"*, and *"technician"*. If the supervisor scans the *combined RAG text* to decide whether to dispatch a mechanic, it triggers a false dispatch!
   - **The Fix (`agent/supervisor_agent.py`):** `_has_parts_or_dispatch_intent()` inspects **ONLY `triage.guardrail.sanitized_text` (the user's own query)** and *never* the retrieved handbook chunks.

---

## 3. Grounding AI in Facts: RAG, Embeddings & Cosine Similarity

### What is Hallucination?
When an LLM doesn't know an exact regulation or part procedure, it may invent a plausible-sounding but fake FAA chapter or torque value. In aviation, that is a safety hazard.

### What is RAG (Retrieval-Augmented Generation)?
- **Plain-English Analogy:** Asking an LLM without RAG is like a **closed-book exam** (relying on memory). **RAG** turns it into an **open-book exam**:
  1. **Retrieve:** Search your trusted library (`agent/knowledge_base.py`) for the most relevant paragraphs.
  2. **Augment:** Hand those exact paragraphs to the AI along with the user's question.
  3. **Generate:** Tell the AI to answer *strictly* using the provided paragraphs and cite them.

### Corpus & Chunking
- **Corpus:** The collection of trusted reference documents (`FAA_SOP_CORPUS` in `agent/knowledge_base.py`).
- **Chunk:** A focused, self-contained paragraph/section (`SOPChunk`) representing one topic (e.g., `FAA-H-8083-30B Ch. 9` for Hydraulics, `FAA-H-8083-32B Ch. 6` for Engine Oil). Splitting big manuals into chunks lets the search engine pull only the exact 1–2 paragraphs needed instead of dumping a 500-page PDF into the prompt.

### What are Dense Vector Embeddings?
- **Plain English:** Computers cannot compare the *meaning* of two English sentences directly, but they are great at comparing lists of numbers. An **embedding model** converts any piece of text into a list of numbers called a **vector** (e.g., `[0.82, 0.04, -0.15, ...]`) where texts with similar meanings land near each other in mathematical space.
- **How It's Made Here (`agent/tools.py`):**
  - **Live Mode (`MOCK_MODE=false`):** Calls Google's `text-embedding-004` model via the `google-genai` SDK.
  - **Offline / Mock Mode (`MOCK_MODE=true`):** Uses `_local_semantic_embed()`, a deterministic 38-dimensional vector combining **6 aviation domain concept dimensions** (hydraulics, corrosion, NDT, powerplant oil, Part 43 RTS, avionics) + **32 SHA-256 lexical hash buckets**.
- **What is L2 Normalization (`_l2_normalize`)?** Scaling every vector so its total length equals `1.0`. This makes comparing vectors fast and fair regardless of whether a query is 5 words long or 100 words long.

### What is Cosine Similarity & the `0.50` Threshold?
- **Plain-English Analogy:** Picture two arrows starting at the same point. **Cosine similarity** measures the angle between them:
  - **`1.0`** = pointing in the exact same direction (identical topic/meaning).
  - **`0.0`** = perpendicular (completely unrelated).
- **The Precision Cutoff ($\tau = 0.50$):** In `query_faa_sops()`, any FAA chunk scoring below `0.50` is **thrown away**. If someone asks *"What is the best pizza recipe?"*, cosine similarity to all 6 FAA chunks is `< 0.50`, so the agent returns **zero citations** instead of forcing an irrelevant aircraft manual into the answer.
- **Top-K Ranking (`top_k=2`):** Surviving chunks are sorted highest-score-first, returning at most the top 2 matches.

### What is Dual-Mode Architecture (`MOCK_MODE=true` vs. `false`)?
- **Why Senior Teams Build This:** Calling paid LLM APIs inside automated unit tests costs money, runs slowly, fails when API keys aren't present, and introduces random wording changes.
- **How It Works:** Setting `MOCK_MODE=true` (default) switches both embeddings and summary synthesis to fast, deterministic local Python logic so tests and CI run in milliseconds for **$0**. Setting `MOCK_MODE=false` with `GEMINI_API_KEY` activates live `text-embedding-004` + `gemini-2.5-flash` with **zero changes to any agent logic**.

---

## 4. Safety & Governance: Deterministic Guardrails & PII Redaction

### The Golden Rule of Enterprise AI: Deterministic vs. Probabilistic
- **Probabilistic (LLMs):** Flexible, great at language, *might* get something slightly wrong 1% of the time.
- **Deterministic (Code/Rules):** Rigid, predictable, executes the *exact* same way 100.0% of the time.
- **Architectural Principle:** **Never use a probabilistic model as your only safety barrier for a regulatory red line.**

### How Guardrails Work (`agent/guardrails.py`)
`evaluate_guardrails(user_query)` runs **first**—before RAG, before telemetry, before any LLM call, and before saving anything to the database. It has two layers:

1. **PII & Credential Redaction (`redact_pii`):**
   - **What is PII?** **Personally Identifiable Information** (emails, employee badge IDs) plus secrets (API keys like `AIza...`, `sk-...`, `ghp_...`, `Bearer ...` tokens).
   - **Why redact upfront?** If an engineer accidentally pastes their email (`jane.doe@aero-mro.com`), badge (`EMP-849201`), or an API key into chat, scrubbing it into `[REDACTED_EMAIL]`, `[REDACTED_EMPLOYEE_ID]`, and `[REDACTED_API_KEY]` *before* downstream processing ensures secrets never leak to external LLM providers, SQLite history, or OpenTelemetry trace logs.
2. **AOG Safety Override (`AOG_GROUNDING_OVERRIDE`):**
   - Uses compiled **Regular Expressions (Regex)**—pattern-matching rules in text—to detect catastrophic safety conditions:
     - Uncontained engine / rotor / fan-blade failure
     - Active or total hydraulic loss in flight
     - Primary structural / wing spar / fuselage / bulkhead crack
   - **Short-Circuiting:** The instant a rule matches, the agent **aborts** routine triage, spares lookup, and mechanic dispatch (`spares = None`, `dispatch = None`), declares the aircraft unairworthy under **14 CFR Part 43 (§§ 43.5, 43.11(b), 43.13)**, and returns `AOG_GROUNDING_OVERRIDE`.

---

## 5. Memory & Persistence: SQLite, WAL Mode & Cloud Scaling

### Stateless vs. Stateful Systems
- **Stateless:** A web server handles a request and immediately forgets it. (If you send Turn 2 saying *"Check that aircraft"*, a stateless server asks *"Which aircraft?"*).
- **Stateful:** The system remembers earlier turns by tying messages to a **`session_id`** (e.g., `mro-a1b2c3d4`).

### What is SQLite (`agent/memory.py`)?
- **Plain English:** A lightweight, zero-setup relational database stored inside a single file on disk (`sessions.db`) built right into Python's standard library (`sqlite3`).
- **Why use SQLite instead of a Python dictionary (`sessions = {}`)?** A Python dictionary lives in RAM—if the server crashes or Docker restarts, every active maintenance conversation disappears. `SQLiteSessionStore` saves `history`, active aircraft `context` (`tail_number`, `ata_chapter`, `severity`, `telemetry`), and `tool_calls` to disk using an atomic SQL **upsert** (`INSERT ... ON CONFLICT(session_id) DO UPDATE`).

### What is WAL Mode (`PRAGMA journal_mode=WAL`)?
- **Plain English:** By default, when SQLite writes to a file, readers have to wait (which can cause *"database is locked"* errors under concurrent web traffic). **Write-Ahead Logging (WAL)** appends new changes to a separate journal file (`sessions.db-wal`, coordinated via a shared-memory index `sessions.db-shm`) so **readers and writers don't block each other**, while keeping crash safety intact.
- *(That's also why `.gitignore` explicitly ignores `sessions.db`, `sessions.db-wal`, and `sessions.db-shm`—runtime database files should never be committed to Git!)*

### Scaling from SQLite to Production Cloud Databases
- **The Limitation of SQLite:** SQLite lives on one machine's local disk. If Google Cloud Run autoscales your app to **10 separate containers**, Container #1 and Container #2 wouldn't share the same local `sessions.db` file.
- **How This PoC Prepares for Production:** The agents only call 3 clean methods on the store (`get_session`, `save_session`, `append_turn`). To scale horizontally across many Cloud Run instances, you swap `SQLiteSessionStore` for a **Cloud SQL (PostgreSQL)** or **Cloud Firestore** implementation without rewriting a single line of agent logic.

---

## 6. The Application Stack: Python, Pydantic, FastAPI & Streamlit

Every library and runtime in this repo has a specific job:

### Python Virtual Environment (`.venv`), `requirements.txt` & `pyproject.toml`
- **`.venv`:** An isolated folder containing this project's own Python interpreter and installed libraries so installing FastAPI here doesn't break other Python projects on your computer.
- **`requirements.txt`:** The shopping list of Python packages (`fastapi`, `uvicorn`, `streamlit`, `pydantic`, `opentelemetry-sdk`, `pytest`, etc.) installed via `pip install -r requirements.txt`.
- **`pyproject.toml`:** Project metadata and Pytest configuration (`testpaths = ["tests"]`).

### Pydantic v2 (`agent/models.py`)
- **What it is:** Python's industry-standard data validation library.
- **Why it matters:** Instead of passing sloppy dictionaries where a typo like `telemetry["hyd_psi"]` silently crashes at 2 AM, Pydantic enforces strict types (`float`, `Literal["COMPLETED", ...]`, `ge=0.0, le=1.0`) at runtime and automatically converts Python objects to/from JSON for the API.

### FastAPI & Uvicorn (`app/main.py`)
- **What is a REST API?** A standardized way for software systems (a UI, mobile app, or another backend) to talk over **HTTP** using **JSON** payloads.
- **What is FastAPI?** A modern, high-performance Python web framework that uses Pydantic models to validate inputs/outputs and **automatically generates interactive API documentation** (OpenAPI / Swagger UI at `http://localhost:8080/docs`).
- **What is Uvicorn?** The fast **ASGI web server** that actually listens on port `8080` and runs your FastAPI code.
- **Key Endpoints Built Here:**
  - `GET /health` — Health-check probe used by Docker and Cloud Run to verify the service is alive and see whether it's in `mock` or `live_gemini` mode.
  - `POST /agent/chat` — Single-agent triage endpoint (`FRACASTriageAgent` only).
  - `POST /agent/query` — Full multi-agent A2A orchestration endpoint (`MROSupervisorAgent`).
  - `GET /metrics` — Live operational counters (`total_requests`, `backorder_escalations`, `aog_safety_overrides`, `average_latency_ms`), protected by a **`threading.Lock`** so simultaneous requests don't corrupt counters.
- **What is CORS (`CORSMiddleware`)?** **Cross-Origin Resource Sharing** headers that allow a frontend running on one port (`:8501`) to safely call an API on another port (`:8080`).

### Streamlit (`ui/app.py`)
- **What it is:** A Python framework for rapidly building clean, interactive web dashboards without writing HTML/CSS/React from scratch.
- **How `ui/app.py` Works:**
  - Uses **`st.session_state`** to remember chat history and `session_id` across button clicks.
  - Uses **`httpx`** (a modern HTTP client) to call `POST http://localhost:8080/agent/query`.
  - **Resilient Fallback:** If the FastAPI server isn't running locally, `ui/app.py` catches the connection error and gracefully falls back to an in-process `MROSupervisorAgent` cached via `@st.cache_resource` so the demo never crashes.
  - Displays a **two-panel layout**: MRO Engineer Chat on the left, and the **Live A2A Execution Trace** (telemetry cards, RAG cosine-similarity progress bars, spares/dispatch status, and expandable JSON A2A envelopes) on the right.

### Environment Variables & `.env` vs. `.env.example`
- **Environment Variables:** Configuration values passed from the operating system into the app (`MOCK_MODE`, `GEMINI_API_KEY`, `SQLITE_DB_PATH`, `ENABLE_CLOUD_TRACE`).
- **`.env` vs. `.env.example`:** `.env.example` is a safe template committed to Git showing *which* settings exist (with blank secrets). Your real `.env` file holds actual keys and is blocked from Git via `.gitignore`.

---

## 7. Observability, Testing & AI Evaluation Harnesses

### What is Observability & OpenTelemetry (`agent/observability.py`)?
- **Plain English:** Standard `print()` logs tell you *something* happened; **Distributed Tracing** tells you *every step* of a request, which agent called which tool, in what parent-child order, and **exactly how many milliseconds each step took**.
- **What is OpenTelemetry (OTel)?** The universal, vendor-neutral open-source standard for tracing and metrics. You instrument your code *once*, and you can export traces to local JSON, Jaeger, Datadog, or **Google Cloud Trace** without rewriting your app.
- **Key OTel Terms Used Here:**
  - **Trace:** The complete journey of one request (e.g., one `POST /agent/query`).
  - **Span:** One timed step inside a trace (e.g., `agent.mro_supervisor` → `agent.fracas_triage` → `tool.query_faa_sops`).
  - **Attributes:** Key-value tags attached to each span (`tool.name`, `tool.duration_ms`, `agent.reasoning_step`, `a2a.status`). Notice `_sanitize_attribute()` runs `redact_pii()` on every string attribute so traces never leak credentials!
  - **Exporter & Processor:**
    - `StructuredJSONSpanExporter` + `SimpleSpanProcessor`: Stores recent spans in an in-memory ring buffer (`deque(maxlen=200)`) and optionally logs JSON (`OTEL_CONSOLE_EXPORT=true`).
    - `CloudTraceSpanExporter` + `BatchSpanProcessor`: When `ENABLE_CLOUD_TRACE=true`, batches spans in the background and streams them to Google Cloud Trace without slowing down user requests.

### Automated Software Testing with Pytest (`tests/test_multi_agent.py`)
- **What is Pytest?** Python's standard automated testing framework. Running `pytest -v` executes **18 automated tests** in seconds:
  - **Unit Tests:** Verify individual components (e.g., PII redaction, cosine threshold filtering, regex guardrails).
  - **Parameterized Tests (`@pytest.mark.parametrize`):** Run one test function across all 5 FAA SOP topics and all 3 catastrophic AOG safety triggers cleanly.
  - **Integration Tests:** Spin up temporary SQLite databases (`tmp_path`), simulate container restarts (re-instantiating `FRACASTriageAgent` against the same DB file), and call FastAPI routes via `TestClient` without needing a live network server.

### What is an AI Evaluation Harness ("Evals")? (`evals/golden_dataset.json` + `scripts/run_eval.py`)
- **Why traditional tests aren't enough for AI:** Traditional software tests check exact equality (`2 + 2 == 4`). AI agents need to be measured on **domain metrics**: *Did it ground in the right FAA handbook above `0.50`? Did it trigger `AOG_GROUNDING_OVERRIDE` 100% of the time? Did it prevent wasted dispatches on backorders? Did zero PII leak into SQLite?*
- **How Our Golden Eval Harness Works:**
  - `evals/golden_dataset.json` defines **6 realistic single- and multi-turn scenarios** (`EVAL-01` through `EVAL-06`) with strict expectations.
  - `scripts/run_eval.py` runs all 6 against an isolated temp DB, prints a **Markdown Scorecard** (Pass Rate, FAA SOP Grounding Rate, AOG Safety Override Rate, Average Latency), and returns exit code `0` (pass) or `1` (fail) so CI blocks bad PRs automatically.

---

## 8. DevOps & Cloud Deployment: Git, CI/CD, Docker & Cloud Run

### Git, GitHub & `.gitignore`
- **Git:** Version control software tracking every change in commits on branches (`main`).
- **GitHub:** Cloud hosting for Git repositories, Pull Requests, and CI workflows.
- **`.gitignore`:** A rule file telling Git *never* to track generated junk or secrets (`.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `sessions.db*`).

### CI/CD & GitHub Actions (`.github/workflows/ci.yml`)
- **What is CI (Continuous Integration)?** Every time code is pushed to `main` or a Pull Request is opened, GitHub automatically spins up a fresh Ubuntu Linux runner, installs Python 3.11 + `requirements.txt`, runs `pytest -v`, and runs `python scripts/run_eval.py`. If even 1 test or 1 eval fails, the build turns red—preventing regressions from reaching production.

### What is Docker & `Dockerfile`?
- **Plain-English Analogy:** *"It works on my laptop!"* happens because different computers have different Python versions, OS libraries, and paths. **Docker** packages your application, its exact Python runtime (`python:3.11-slim`), and all dependencies into a standardized shipping container (**image**) that runs identically on Windows, macOS, Linux, and Google Cloud.
- **Reading Our `Dockerfile`:**
  1. `FROM python:3.11-slim` — Start with a minimal Linux + Python 3.11 base image.
  2. `COPY requirements.txt .` & `RUN pip install ...` — Install dependencies (cached as a layer for fast rebuilds).
  3. `COPY agent/ app/ ui/ ...` — Copy source code into `/app`.
  4. `EXPOSE 8080` & `CMD ["uvicorn", ...]` — Launch the FastAPI server on the container port.

### What is Docker Compose (`docker-compose.yml`)?
- **Plain English:** While `Dockerfile` builds **one** container, **Docker Compose** orchestrates **multiple containers together** with a single command (`docker compose up --build`):
  - **`api` container (`:8080`):** Runs FastAPI with an automated `healthcheck`.
  - **`ui` container (`:8501`):** Runs Streamlit and connects to the API over Docker's private internal network (`API_BASE_URL=http://api:8080`).
  - **Named Volume (`fracas_data:/app/data`):** A persistent virtual disk mounted into the containers so `sessions.db` survives `docker compose down` / restarts.

### What is Google Cloud Run?
- **Plain English:** Google Cloud's **serverless container platform**. You hand it your `Dockerfile` (`gcloud run deploy aero-fracas-agent --source .`), and Google automatically builds the image, provisions HTTPS endpoints, scales up when traffic spikes, and **scales down to zero** (costing nothing) when idle.
- **Secret Manager (`--set-secrets "GEMINI_API_KEY=gemini-api-key:latest"`):** Injects your production API key securely at runtime without ever storing it in code or Docker images.

---

## 9. Life of a Single Request: Putting Every Concept Together

Let's trace **one real scenario** (`N915CR` out-of-stock avionics fault) from start to finish so you can see how every piece connects:

1. **User Action (Streamlit UI):** You click Scenario 2 in `ui/app.py`: *"Aircraft N915CR has an avionics bus controller failure. Check spares inventory for LRU-AVN-999 and dispatch an avionics technician."*
2. **HTTP Request (FastAPI):** Streamlit sends an HTTP `POST` with JSON `{"query": "...", "session_id": "mro-..."}` to `app/main.py` (`/agent/query`). Pydantic validates the `AgentRequest` schema.
3. **Root Trace Span (OpenTelemetry):** `MROSupervisorAgent.orchestrate()` opens the root `agent.mro_supervisor` span and logs A2A Envelope #1 (`TRIAGE_FAULT` → `FRACASTriageAgent`).
4. **Safety First (Guardrails):** `FRACASTriageAgent` calls `evaluate_guardrails()`. No PII found; no catastrophic override triggered.
5. **Memory & Telemetry (SQLite + Tools):** Loads session from `sessions.db` (WAL mode), extracts tail number `N915CR` via regex, and calls `get_aircraft_telemetry("N915CR")` (`ATA 34`, `AVN-34-915`, `HIGH` severity).
6. **Grounded Knowledge (Vector RAG):** `query_faa_sops()` embeds the query, computes cosine similarity against all 6 FAA handbook chunks, and retrieves `FAA-H-8083-30B Ch. 12` at **`0.8245`** (well above the `0.50` threshold).
7. **Synthesis & Persistence:** `synthesize_triage_summary()` generates the grounded brief (via Gemini 2.5 Flash or mock synthesis), saves the turn + `N915CR` context into SQLite, and returns A2A Envelope #2 (`TRIAGE_RESULT`).
8. **Intent Gate (Anti-Contamination):** `MROSupervisorAgent` inspects *only* the user's sanitized query (`wants_logistics = True`, `target_part = "LRU-AVN-999"`).
9. **Inventory Check (A2A Handoff):** Sends Envelope #3 (`CHECK_SPARES_INVENTORY`) to `SparesInventoryAgent`, which calls `check_spares_inventory("LRU-AVN-999")` and replies with Envelope #4 (`SPARES_INVENTORY_RESULT`: `in_stock = False`, `quantity = 0`, `lead_time_hours = 48`).
10. **Deadlock Prevention:** Because `in_stock == False`, `TechnicianDispatchAgent` is **never called** (`dispatch = None`). Instead, the supervisor emits Envelope #5 (`ESCALATE_BACKORDER_PROCUREMENT` → `AOGProcurementDesk`) and sets `supervisor_status = "ESCALATED_AOG_PROCUREMENT"`.
11. **Metrics, Tracing & Response:** OpenTelemetry closes all nested spans with exact `tool.duration_ms` timings; FastAPI increments `MetricsTracker.backorder_escalations`; and Streamlit renders the amber `ESCALATED_AOG_PROCUREMENT` badge, `0.8245` citation bar, halted dispatch alert, and 5-step A2A trace in **~118 ms**.

---

## 10. A–Z Quick-Reference Glossary

| Term | One-Line Definition |
| :--- | :--- |
| **14 CFR Part 43** | US federal aviation regulations governing aircraft maintenance records, unairworthy notices, and Return-to-Service sign-offs. |
| **A2A (Agent-to-Agent)** | Structured communication protocol using typed message envelopes (`sender`, `recipient`, `action`, `payload`, `timestamp`) between specialist agents. |
| **AOG** | *Aircraft on Ground* — highest-priority airline maintenance event when an aircraft cannot fly due to a technical fault. |
| **API (REST)** | Interface allowing software components to exchange structured JSON data over HTTP (`GET`, `POST`). |
| **ATA Chapter** | Standardized aerospace numbering system classifying aircraft subsystems (e.g., ATA 29 Hydraulics, ATA 34 Avionics, ATA 79 Engine Oil). |
| **CI/CD** | *Continuous Integration / Continuous Delivery* — automated pipelines (GitHub Actions) that run tests and evals on every code push. |
| **CORS** | Browser security mechanism controlling which web origins (domains/ports) are allowed to call an API. |
| **Cosine Similarity** | Metric (`0.0` to `1.0`) measuring the directional closeness of two L2-normalized embedding vectors to score semantic relevance. |
| **Deadlock (MRO)** | Operational stall caused by dispatching mechanics before verifying parts availability, wasting bay capacity and labor. |
| **Deterministic** | Code logic that always produces the exact same output for a given input (essential for safety overrides and CI). |
| **Docker / Container** | Packaging an app and its exact OS/Python dependencies into a portable, reproducible runtime image. |
| **Docker Compose** | Tool for running multi-container architectures (`api` + `ui` + shared volumes) with a single YAML file. |
| **Dual-Mode Engine** | Switching seamlessly between `MOCK_MODE=true` (free offline CI) and `MOCK_MODE=false` (live Gemini APIs). |
| **Embedding (Vector)** | Fixed-length numeric array capturing the semantic meaning of text for similarity search. |
| **Eval (Golden Harness)** | Automated test suite scoring AI behavior (grounding, safety compliance, deadlock prevention, PII safety) against curated ground-truth cases. |
| **FastAPI** | High-performance Python REST API framework with built-in Pydantic validation and auto-generated Swagger docs. |
| **FRACAS** | *Failure Reporting, Analysis, and Corrective Action System* — closed-loop engineering reliability workflow. |
| **Guardrail** | Rule or filter enforced around an AI system to block unsafe outputs and redact sensitive data. |
| **Hallucination** | When an LLM fabricates plausible-sounding but false facts or citations. |
| **L2 Normalization** | Scaling a vector to unit length (`1.0`) so cosine similarity simplifies to a fast dot product. |
| **LLM** | *Large Language Model* (e.g., Gemini 2.5 Flash) capable of natural-language understanding and synthesis. |
| **LRU** | *Line Replaceable Unit* — modular aircraft component swapped rapidly during line maintenance. |
| **MRO** | *Maintenance, Repair, and Overhaul* — aviation operations keeping aircraft airworthy. |
| **OpenTelemetry (OTel)** | Industry-standard open-source framework for distributed tracing, spans, and cloud observability (e.g., Google Cloud Trace). |
| **PII** | *Personally Identifiable Information* (emails, employee IDs) scrubbed alongside API keys before persistence or tracing. |
| **Probabilistic** | Statistical/ML generation whose outputs can vary slightly across runs (contrast with *Deterministic*). |
| **Pydantic** | Python library enforcing strict runtime data schemas and JSON serialization. |
| **Pytest** | Python automated testing framework for unit and integration verification. |
| **RAG** | *Retrieval-Augmented Generation* — retrieving verified reference chunks and grounding AI synthesis strictly on them. |
| **Regex** | *Regular Expression* — concise pattern-matching syntax used to extract tail numbers (`N\d+[A-Z]+`), LRU codes, PII, and AOG triggers. |
| **RTS** | *Return-to-Service* — formal legal sign-off certifying an aircraft is airworthy after maintenance. |
| **Span** | A single timed unit of work inside a distributed OpenTelemetry trace, tagged with structured attributes. |
| **SQLite (WAL Mode)** | Embedded file-based SQL database configured with Write-Ahead Logging for concurrent reads/writes and crash durability. |
| **Streamlit** | Python web framework used to build interactive data and AI operations dashboards. |
| **Uvicorn** | Lightweight ASGI web server that serves FastAPI applications over HTTP. |
