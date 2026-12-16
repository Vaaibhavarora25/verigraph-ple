# VeriGraph PLE

Constraint-first multi-stage verification agent harness built for **Google - Agent Harness on Physical-Engineering's Last Exam (PLE-Bench)** (`google-research/ple`).

## Why This Design

PLE-Bench scores engineering deliverables with:

`s = 0.4 * p + 0.6 * G * O'`

where `G = 1` ONLY if **every hard safety and feasibility constraint** is satisfied (`G = 0` otherwise, capping the item score at `0.40`), and final Stage 2 rankings optimize the **Pareto frontier of average score vs execution cost**.

`VeriGraph PLE` improves on bare plan-execute starters by adding:
1. **Constraint-First Spec Extraction (`src/verigraph/planner.py`):** Classifies structural/civil/electrical/mechanical tasks, explicitly separates Hard Safety Constraints (`G`), Soft Constraints (`p`), and Optimization Objectives (`O`), and resolves exact deliverable paths before planning.
2. **Deterministic Physics & Deliverable Verifier (`src/verigraph/verifier.py`):** Automatically inspects written deliverables (`.json`, `.csv`, `.py`, `.md`) and physical metrics for safety-factor violations (`SF < 1.0`), demand/capacity overstress (`DCR > 1.0`), non-positive geometry, and syntax failures right at `write_file` time, plus a `StagnationGuard` to break repeated failing tool loops.
3. **Full Protocol & MCP Parity (`serve.py`, `taskbridge.py`, `src/verigraph/agent.py`):** Speaks PLE Protocol v1 cleanly over WebSockets, discovers and exposes `mcp_call` tools whenever `session.mcp_servers` is populated, injects Claude ephemeral `cache_control` breakpoints and high reasoning settings safely (`src/verigraph/llm_client.py`), and tracks token cost telemetry (`src/verigraph/memory.py`).

## Verified Protocol & Test Status

- **Official `kit.spec.load()` & Unit/Wire Tests (`pytest -v`):** Tested locally against the official `google-research/ple` `submission.yaml` validator, plus live end-to-end WebSocket `serve.py` / `taskbridge.Session` wire-protocol simulation, unit conversions, physics guardrails, and timeout wrap-up logic.
- **Note on Dev-Set `artifacts/`:** Full container evaluation (`eval/run.py` on the 29 Hugging Face dev tasks) requires Linux Docker/Harbor + gated HF access + Vertex proxy billing and is NOT yet executed here; only protocol compliance, mock WebSocket wire tests, and deterministic unit/deliverable checks are verified in this repository.

## Quick Verification

```bash
pip install -r requirements.txt
pytest -v
```
