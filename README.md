# RegressionGuard AI

A stateful **LangGraph** agent backed by a strictly **read-only Model Context Protocol (MCP)** tool layer that maps Pull Request diffs to real test manifests, eliminates hallucinated test IDs through bounded validation retries, and pauses durably in SQLite for **human-in-the-loop (HITL)** approval via FastAPI or CLI.

## Architecture

```mermaid
flowchart LR
    subgraph MCP["Read-Only MCP Layer (SecurityPolicy)"]
        direction TB
        ALLOW["Repo Allowlist & Rate Limit"]
        REDACT["Secret Redaction & Diff Bounds"]
        TOOLS["get_pull_request / get_changed_files / get_test_manifest"]
        ALLOW --> REDACT --> TOOLS
    end

    subgraph GRAPH["LangGraph State Machine (SQLite Checkpointed)"]
        direction TB
        START(["START"]) --> FETCH["fetch_context"]
        FETCH --> SELECT["select_tests"]
        SELECT --> VALIDATE["validate_tests"]
        VALIDATE -- "invalid IDs & retries left" --> SELECT
        VALIDATE -- "valid or max retries (strip)" --> HITL["human_review\n(SQLite interrupt)"]
        HITL -- "Command(resume=HumanDecision)" --> FINAL["finalize_report"]
        FINAL --> END(["END"])
    end

    TOOLS --> FETCH
    HITL -. "Pause / Inspect / Approve|Deny|Edit" .-> CLIENTS["FastAPI Service & CLI Runner"]
    GRAPH -. "Optional Spans (No-Op Fallback)" .-> LANGFUSE["Langfuse Observability"]
```

## Key Engineering Highlights
- **Zero Hallucinated Test IDs:** Deterministic validation checks every recommended `test_id` against the authoritative `TestManifest`. Invalid IDs trigger bounded feedback retries (`max_retries=2`), and any remaining invalid IDs are stripped before human review.
- **Security-First Read-Only MCP:** Enforces repository allowlists (`SecurityError` → HTTP `403`), sliding-window rate limits, secret redaction (API keys, Bearer tokens, private keys), and diff size truncation.
- **Durable HITL Checkpointing:** Pauses at `human_review` using `SqliteSaver`, surviving restarts and supporting `approve`, `deny`, and `edit` (with re-validation of human-edited test IDs).
- **100% Offline Evaluation & CI Gate:** Benchmarks the LangGraph agent against a deterministic baseline across 8 realistic PR cases and gates CI on `0.0%` hallucination leak rate.
- **Optional Langfuse Tracing:** Emits node-level spans (`fetch_context`, `select_tests`, `validate_tests`, `human_review`, `finalize_report`) when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured; falls back silently to `NoOpTracer` otherwise.

## Benchmark Results

Measured offline across 8 golden PR cases on `acme/shop` (15 tests, `271s` full suite) — source: [`benchmarks/eval_report.json`](benchmarks/eval_report.json):

| System | Precision | Recall | F1 | Hallucinated ID Leak Rate | Catch Rate | Avg Retries | Est. Runtime Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (path match) | 0.865 | 1.000 | 0.915 | 0.0% | 100.0% | 0.00 | 83.9% |
| LangGraph Agent | 1.000 | 1.000 | 1.000 | 0.0% | 100.0% | 0.00 | 88.2% |
| Agent (stress mode)* | 1.000 | 1.000 | 1.000 | 0.0% | 100.0% | 1.00 | 88.2% |

*\*Stress mode injects a nonexistent test ID on attempt 1 of every case to verify the validator's catch-and-self-correct loop.*

## Quickstart

### 1. Local Setup & Verification
```bash
uv sync --locked
uv run ruff check .
uv run mypy src tests
uv run pytest -v
```

### 2. Offline Evaluation & CI Gate
```bash
uv run regressionguard-eval \
  --max-hallucination-rate 0.0 \
  --output-json benchmarks/eval_report.json
```

### 3. Read-Only MCP Server (stdio)
```bash
# Exposes only: get_pull_request, get_changed_files, get_test_manifest
uv run regressionguard-mcp
```

### 4. CLI HITL Runner
```bash
# Non-interactive smoke test
uv run regressionguard-run --repo acme/shop --pr 101 --auto-decision approve

# Interactive review (approve / deny / edit)
uv run regressionguard-run --repo acme/shop --pr 101
```

### 5. FastAPI HITL Service (Pause → Inspect → Resume)
```bash
uv run uvicorn regressionguard.api:app --host 127.0.0.1 --port 8000
```

```bash
# 1. Health check
curl -s http://127.0.0.1:8000/healthz

# 2. Start a PR analysis run (pauses at SQLite HITL interrupt)
curl -s -X POST http://127.0.0.1:8000/runs \
  -H "Content-Type: application/json" \
  -d '{"repo": "acme/shop", "pr_number": 101, "thread_id": "demo-pr-101"}' | python3 -m json.tool

# 3. Inspect paused checkpoint state
curl -s http://127.0.0.1:8000/runs/demo-pr-101 | python3 -m json.tool

# 4. Resume with human approval
curl -s -X POST http://127.0.0.1:8000/runs/demo-pr-101/decision \
  -H "Content-Type: application/json" \
  -d '{"action": "approve", "reviewer_notes": "LGTM - run these regression tests"}' | python3 -m json.tool

# 5. Disallowed repository is blocked by SecurityPolicy (HTTP 403)
curl -i -s -X POST http://127.0.0.1:8000/runs \
  -H "Content-Type: application/json" \
  -d '{"repo": "evil/unauthorized-repo", "pr_number": 1}'
```

### 6. Docker
```bash
docker build -t regressionguard:latest .
docker run -d --name regressionguard-test -p 8000:8000 regressionguard:latest
curl -s http://127.0.0.1:8000/healthz
docker rm -f regressionguard-test
```
