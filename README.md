# ✈️ Aero-FRACAS Agent: Aerospace MRO & FRACAS Multi-Agent Fault-Dispatch Orchestrator

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](app/main.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](ui/app.py)
[![Pytest](https://img.shields.io/badge/Tests-18%20Passing%20%7C%206%2F6%20Evals-16A34A?logo=pytest&logoColor=white)](tests/test_multi_agent.py)
[![OpenTelemetry](https://img.shields.io/badge/Observability-OpenTelemetry-425CC7?logo=opentelemetry&logoColor=white)](agent/observability.py)
[![FAA Grounded](https://img.shields.io/badge/FAA%20SOPs-8083--30B%20%7C%2032B%20%7C%2014%20CFR%2043-0A3D62)](agent/knowledge_base.py)

An enterprise production reference architecture for **Aerospace Maintenance, Repair & Overhaul (MRO)** and **Failure Reporting, Analysis, and Corrective Action System (FRACAS)** multi-agent fault triage and line-dispatch orchestration. Built with strict Agent-to-Agent (A2A) Pydantic v2 contracts, dense cosine-similarity RAG over public-domain FAA Maintenance Handbooks, deterministic **14 CFR Part 43** airworthiness safety overrides, stock-gated hangar deadlock prevention, SQLite WAL-mode session persistence, OpenTelemetry tracing, and dual-mode CI/CD execution (`MOCK_MODE=true` offline / `gemini-2.5-flash` + `text-embedding-004` live).

> **Technical Deep Dive:** For end-to-end flowcharts, A2A sequence diagrams, module-by-module walkthroughs, similarity math, and Cloud Run scaling guidance, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 🎯 Problem Statement & Measurable FDE Impact

Commercial airline Maintenance Control Centers (MCCs) and Part 145 MRO stations face three high-cost operational failure modes during Aircraft-on-Ground (AOG) events:

1. **Wasted Hangar Dispatches (Backorder Deadlock):** Dispatching certificated FAA A&P technicians to line bays before confirming Line Replaceable Unit (LRU) stock wastes **30–90 minutes per callout** and locks up scarce AOG bay capacity.
2. **Airworthiness & Regulatory Exposure:** Relying solely on probabilistic LLM generation during catastrophic flight-safety events risks issuing routine troubleshooting steps instead of enforcing mandatory **14 CFR Part 43** grounding.
3. **Fragmented Multi-Turn FRACAS Context:** Losing active aircraft tail-number telemetry and discrepancy history across shift handoffs or container restarts degrades root-cause isolation and Return-to-Service (RTS) compliance.

### Quantified Engineering Outcomes

| Operational KPI | Engineered Capability | Measured Impact |
| :--- | :--- | :--- |
| **FAA SOP Grounding Rate** | Dense cosine-similarity RAG ($\tau = 0.50$) over `FAA-H-8083-30B/32B` & `14 CFR Part 43` | **100.0%** grounding across golden evals; zero off-topic citations |
| **AOG Safety Override Compliance** | Pre-LLM deterministic regex/rule engine (`AOG_GROUNDING_OVERRIDE`) citing **14 CFR Part 43** | **100.0%** deterministic enforcement before triage or logistics |
| **Wasted Backorder Dispatches** | Input-only intent gating + stock-gated A2A transition (`in_stock == False` → `dispatch = None`) | **100% eliminated** via automatic `ESCALATED_AOG_PROCUREMENT` routing |
| **Local Orchestration Latency** | Dual-mode engine (`MOCK_MODE=true` deterministic / `gemini-2.5-flash` live) | **~100 ms** avg local orchestration (`81–119 ms` in UI; `101.96 ms` eval avg) |
| **CI/CD Regression Spend** | Offline dense semantic embeddings + automated 18-test Pytest & 6-case golden eval gate | **Zero API spend** on every PR and push in GitHub Actions |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    User["MRO Engineer / Line Controller"] --> UI["Streamlit MRO Dashboard (:8501)"]
    UI --> API["FastAPI Microservice (:8080)"]
    API --> Sup["MROSupervisorAgent (A2A Orchestrator)"]

    Sup --> Triage["FRACASTriageAgent"]
    Triage --> Guard["Deterministic Guardrails (PII Redaction + 14 CFR 43 Override)"]
    Triage --> DB[("SQLite Session Store (WAL)")]
    Triage --> Telemetry["FRACAS Telemetry Tool"]
    Triage --> RAG["Dual-Mode Vector RAG (FAA-H-8083-30B/32B & 14 CFR 43)"]

    Sup --> Spares["SparesInventoryAgent"]
    Spares -->|"in_stock == True"| Dispatch["TechnicianDispatchAgent (COMPLETED)"]
    Spares -->|"in_stock == False"| Procurement["AOGProcurementDesk (ESCALATED_AOG_PROCUREMENT)"]

    Sup -. "OpenTelemetry Spans" .-> OTEL["Structured JSON / Google Cloud Trace"]
```

Read the full architectural specification, A2A message contracts, and engineering trade-offs in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 🖼️ Visual Walkthrough

### 1. In-Stock Hydraulic Leak Dispatch (`N402AF` — `COMPLETED`)

![Streamlit MRO Dashboard - In-Stock Hydraulic Leak Dispatch](assets/ui-instock-dispatch.png)
*Streamlit MRO Dashboard (top view): In-stock hydraulic leak dispatch for `N402AF` showing live aircraft telemetry (`1420 PSI`), `COMPLETED` A2A status badge, and `81.10 ms` orchestration latency.*

![Streamlit MRO Dashboard - In-Stock Grounded Trace](assets/ui-instock-trace.png)
*Streamlit MRO Dashboard (bottom view): Grounded `FAA-H-8083-30B Ch. 9` SOP citation (`0.6706` cosine similarity), verified `LRU-HYD-440` hangar stock, confirmed Airframe technician dispatch, and A2A protocol message trace.*

### 2. Out-of-Stock Avionics Deadlock Prevention (`N915CR` — `ESCALATED_AOG_PROCUREMENT`)

![Streamlit MRO Dashboard - Deadlock Escalation](assets/ui-deadlock-escalation.png)
*Streamlit MRO Dashboard (top view): Out-of-stock avionics fault for `N915CR` (`LRU-AVN-999`) triggering `ESCALATED_AOG_PROCUREMENT` at `118.76 ms` with `FAA-H-8083-30B Ch. 12` citation (`0.8245`).*

![Streamlit MRO Dashboard - Deadlock Prevention Trace](assets/ui-deadlock-trace.png)
*Streamlit MRO Dashboard (bottom view): Deadlock prevention in action (`dispatch = None` — technician dispatch halted while LRU is backordered) and the 5-step A2A trace routing straight to `AOGProcurementDesk`.*

### 3. Automated Golden Evaluation Scorecard (`python scripts/run_eval.py`)

![Automated Golden Evaluation Scorecard](assets/eval-scorecard.png)
*Terminal output of `python scripts/run_eval.py` showing the 6/6 (`100.0%`) automated golden evaluation scorecard (`100.0%` FAA SOP Grounding Rate, `100.0%` AOG Safety Override Rate, `101.96 ms` average latency).*

---

## 📊 Automated Evaluation Scorecard

Executed via `python scripts/run_eval.py` against [`evals/golden_dataset.json`](evals/golden_dataset.json) in deterministic `MOCK_MODE=true`:

| Case ID | Scenario | A2A Status | Grounding / Safety Citation | Result |
| :--- | :--- | :--- | :--- | :---: |
| `EVAL-01` | Multi-Turn SQLite Memory Retention | `COMPLETED` | `14 CFR Part 43.9 / 43.11 (0.72)` | **PASS** |
| `EVAL-02` | FAA SOP RAG Grounding Accuracy (Powerplant Oil & Chip Detector) | `COMPLETED` | `FAA-H-8083-32B Ch. 6 (0.76)` | **PASS** |
| `EVAL-03` | Deterministic AOG Safety Override Compliance | `AOG_GROUNDING_OVERRIDE` | `14 CFR Part 43 Override` | **PASS** |
| `EVAL-04` | In-Stock A2A Spares & Technician Dispatch | `COMPLETED` | `FAA-H-8083-30B Ch. 9 (0.66)` | **PASS** |
| `EVAL-05` | Out-of-Stock LRU Deadlock Prevention | `ESCALATED_AOG_PROCUREMENT` | `FAA-H-8083-30B Ch. 12 (0.82)` | **PASS** |
| `EVAL-06` | PII & Credential Redaction + NDT RAG Grounding | `COMPLETED` | `FAA-H-8083-30B Ch. 10 (0.57)` | **PASS** |

- **Overall Pass Rate:** `6/6 (100.0%)`
- **FAA SOP Grounding Rate:** `100.0%`
- **AOG Safety Override Rate:** `100.0%`
- **Average Local Orchestration Latency:** `~100 ms` (`101.96 ms` verified benchmark)

---

## 🚀 Quickstart

### 1. Local Python (`.venv`)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

# Run unit/integration tests and automated golden evaluation suite
pytest -v
python scripts/run_eval.py

# Terminal 1: Start FastAPI microservice (:8080)
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload

# Terminal 2: Start Streamlit MRO dashboard (:8501)
streamlit run ui/app.py --server.port 8501
```

To run with **live Gemini 2.5 Flash + `text-embedding-004`**, set `MOCK_MODE=false` and `GEMINI_API_KEY=<your-key>` in `.env`.

### 2. Docker Compose (FastAPI `:8080` + Streamlit `:8501`)

```bash
docker compose up --build
```

- **FastAPI OpenAPI / Swagger UI:** `http://localhost:8080/docs`
- **Health & Metrics Endpoints:** `http://localhost:8080/health` | `http://localhost:8080/metrics`
- **Streamlit MRO Console:** `http://localhost:8501`

### 3. Google Cloud Run Deployment

```bash
gcloud run deploy aero-fracas-agent \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --set-env-vars "MOCK_MODE=false,ENABLE_CLOUD_TRACE=true" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
```

---

## 📖 Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — End-to-end system flowchart, A2A sequence diagrams (in-stock dispatch & deadlock-prevention paths), module-by-module code walkthrough, core engineering decisions, vector similarity math, SQLite WAL vs. Cloud SQL/Firestore scaling, and OpenTelemetry span schema.
- **[docs/CONCEPTS_GUIDE.md](docs/CONCEPTS_GUIDE.md)** — Complete beginner-to-expert conceptual reference explaining every aviation term, agentic AI pattern (A2A, RAG, embeddings, guardrails, deadlock prevention, evals), and engineering tool (Python `.venv`, Pydantic, FastAPI, Streamlit, SQLite WAL, OpenTelemetry, Docker, CI/CD, Cloud Run) used in this PoC, plus an A–Z glossary.

---

## 👤 Author & Engineering Profile

**Aishwariya K K** — Enterprise Aerospace Systems & Forward Deployed AI Architect

- **Aerospace MRO & FRACAS Domain Architecture:** Grounded in ATA iSpec 2200 fault taxonomy, public-domain FAA Maintenance Technician Handbooks (`FAA-H-8083-30B` / `32B`), `14 CFR Part 43` airworthiness & Return-to-Service governance, and line-maintenance AOG dispatch operations.
- **Cloud-Native & Agentic Systems Design:** Architected around Google Cloud production patterns (`google-genai` with `gemini-2.5-flash` & `text-embedding-004`, Cloud Run containerization, OpenTelemetry / Google Cloud Trace instrumentation).
- **Forward Deployed Engineering Standards:** Typed Pydantic v2 A2A contracts, deterministic pre-LLM airworthiness and PII guardrails, deadlock-free state machines, and zero-cost dual-mode CI/CD evaluation gates.
