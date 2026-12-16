# VeriGraph PLE: Constraint-First Verification Harness for Physical-Engineering's Last Exam

## 1. Executive Summary & Competition Alignment
`verigraph-ple` is a zero-dependency, constraint-first agent harness engineered for the `google-research/ple` benchmark (Physical-Engineering's Last Exam). Physical engineering tasks differ fundamentally from standard software benchmarks: a single violated safety factor, thermal ceiling, or unmerged CAD solid invalidates an otherwise optimal design. 

The official PLE-Bench scoring formula reflects this physical reality:
`s = 0.4 * p + 0.6 * G * O'`
Here, `p` represents process/methodology rubrics, `G` in `{0, 1}` is the binary hard constraint and feasibility gate, and `O'` is the normalized design objective quality. Because `G = 0` collapses the entire 60% outcome term to zero, `verigraph-ple` treats constraint satisfaction as a strict prerequisite to objective optimization. 

Our architecture implements a four-stage state machine over the TaskBridge WebSocket protocol v1 (`submission.yaml`, `taskbridge.py`) using `google-cloud/claude-opus-5-5`, combining deterministic physical/format auditing with isolated adversarial verification.

---

## 2. Insight & Failure Analysis (25 pts)
Analysis of multi-step physical engineering workflows reveals four dominant failure modes in baseline tool-use agents:

1. **Gate Collapse (`G = 0`) via Mental Arithmetic:** LLMs frequently approximate nonlinear differential equations, unit conversions, or safety margins inside prose rather than executing numerical solvers, causing silent constraint violations.
2. **Deliverable Schema & NaN Corruption:** Agents compute valid metrics in Python memory but write truncated tables, `NaN`/`Inf` floats, or unresolved `TODO` placeholders into the target deliverable file.
3. **CAD / Simulation Loop Stagnation:** When FreeCAD, CalculiX, or OpenFOAM throws a mesh or boolean error, unguided agents repeatedly issue identical tool calls until `agent_timeout_sec` expires.
4. **Self-Confirmation Bias:** An agent asked to review its own output within the same polluted generation context rarely catches subtle dimensional or boundary-condition omissions.

`verigraph-ple` directly intercepts each failure mode through explicit architectural gates:

```
[TaskBridge WS v1: session_start]
       |
       v
+-------------------------------------------------------------------+
| Stage 1: Constraint-First Planner (planner.py)                    |
| - Extracts Deliverable Contract, Gate G constraints, Objective O  |
+-------------------------------------------------------------------+
       |
       v
+-------------------------------------------------------------------+
| Stage 2: Code-First Execution Engine (agent.py)                   |
| - Tools: bash, read_file, write_file, list_dir, mcp_call          |
| - Inline write_file audit + StagnationGuard loop breaker          |
+-------------------------------------------------------------------+
       |
       v
+-------------------------------------------------------------------+
| Stage 3: Two-Tier Verification Gate (verifier.py)                 |
| - Tier 3A: Deterministic metric & deliverable checks              |
| - Tier 3B: Fresh-context LLM auditor (MAX_FIX_ROUNDS = 3)         |
+-------------------------------------------------------------------+
       |
       v
[TaskBridge WS v1: complete] (Controlled by Stage 4: memory.py)
```

---

## 3. Engineering Reasoning & Domain Specialization (25 pts)

### Stage 1: Explicit `G` vs. `O'` Decomposition (`planner.py`)
Before executing workspace mutations, `build_engineering_plan()` inspects the workspace tree and task instructions (`reasoning_effort="high"`) to produce a structured engineering specification:
- **Deliverable Contract:** Exact relative paths, required CAD/data formats (`.step`, `.stl`, `.fcstd`, `.json`, `.csv`, `.md`), and mandatory schema keys.
- **Hard Constraints (`G`):** Explicit mathematical inequalities, material limits, geometric tolerances, and units.
- **Design Objectives (`O'`):** Secondary performance targets (mass minimization, thermal efficiency, pressure drop) optimized strictly inside the feasible region of `G`.
- **Verification Script Plan:** Standalone Python/bash checks to empirically prove `G = 1`.

### Stage 2: Code-First Execution & Streamable-HTTP MCP (`agent.py`)
The execution loop enforces a strict **Code-First Physics Policy**: every calculation, ODE/PDE integration, and optimization routine must be executed via Python (`numpy`, `scipy`, `sympy`) inside `bash`. If `session.mcp_servers` is populated by the TaskBridge host, `agent.py` dynamically registers an `mcp_call` tool implementing JSON-RPC 2.0 (`initialize` handshake followed by `tools/call`) over Streamable HTTP (`mcp_client.py`) to drive domain-specific simulation servers.

### Stage 3: Two-Tier Verification Gate (`verifier.py`)
Every call to `write_file` triggers **Tier 3A Deterministic Verification** before returning control to the model:
- `verify_deliverable_content()` checks non-empty byte size, validates JSON syntax, inspects CSV headers/rows, and scans text deliverables for forbidden tokens (`TODO`, `FIXME`, `TBD`, `placeholder`) or unverified `NaN`/`inf` outputs.
- `check_physical_metrics()` recursively audits numerical dictionaries for finite bounds and non-negative physical quantities (`mass`, `area`, `volume`, `thickness`, `safety_factor`, `stress`, `temperature`, `pressure`, `frequency`).
- For 3D CAD outputs (`.step`, `.stp`, `.iges`, `.stl`, `.brep`, `.fcstd`), the harness injects an automated reminder requiring a headless FreeCAD Python check (`Shape.isValid()`, `Volume > 0`, bounding-box verification).

When the agent signals `TASK_COMPLETE` (or attempts an early stop), **Tier 3B Fresh-Context Verification** launches an independent LLM auditor (`run_llm_verification`, up to `MAX_FIX_ROUNDS = 3`). By stripping prior intermediate reasoning chains and inspecting only the problem statement, workspace file listing, and actual disk contents of the deliverables, the verifier eliminates self-confirmation bias and rejects incomplete solutions back to the execution loop with targeted remediation instructions.

---

## 4. Cross-Model Generalizability & Protocol Compliance (20 pts)
While configured for `google-cloud/claude-opus-5-5` via `kit/model_proxy`, `verigraph-ple` is engineered as a model-agnostic OpenAI Chat Completions harness (`llm.py`):
- **Strict Proxy Compliance:** The client sends only competition-compliant fields (`model`, `messages`, `tools`, `tool_choice`, `max_tokens`, `reasoning_effort`). It strictly omits forbidden parameters (`temperature`, `top_p`, `thinkingBudget`) and avoids provider-side web search tools.
- **Resilient Tool-Use Normalization:** Assistant tool calls and tool outputs are serialized into standard OpenAI `tool_calls` and `role: "tool"` schemas with deterministic fallback handling if a model emits malformed JSON arguments.
- **Anti-Stagnation (`StagnationGuard`):** Tracks hashed signatures of `(tool_name, arguments)` and consecutive tool errors. If an agent repeats an identical call 3 times or hits 4 consecutive errors, the harness injects a system directive forcing an alternative solver strategy.

---

## 5. Efficiency, Cost & Scaling Behavior (20 pts)
PLE-Bench evaluates solutions along the score-vs-cost Pareto frontier. Stage 4 (`memory.py`) manages context growth, token economics, and wall-clock survival:
1. **Ephemeral Prompt Caching:** `llm.py` attaches `cache_control: {"type": "ephemeral"}` breakpoints to the system prompt and the latest user/tool turn, reducing input token latency and cost across deep multi-turn verification trajectories.
2. **Middle-Out Output Truncation (`clip_text`):** Simulation logs (e.g., CalculiX/OpenFOAM stdout) can exceed 100 KB per run. `clip_text()` preserves the first 45% (headers, mesh initialization) and last 45% (convergence residuals, final exceptions) while eliding middle iterations, capping tool responses at 14,000 characters.
3. **Sliding-Window Context Compaction (`compact_messages`):** Preserves the system prompt, task definition, and Stage 1 engineering plan while summarizing older intermediate tool outputs when message history exceeds 28 turns.
4. **Adaptive Reasoning Effort & Timeout Budgeting (`CostLedger`):** Uses `reasoning_effort="high"` for planning/verification, scales to `"max"` on complex failure recovery, and drops to `"medium"` after 14 turns. When remaining wall-clock time drops below `wrapup_reserve_sec` (default 15% of `agent_timeout_sec`), the harness halts exploratory loops and forces immediate deliverable serialization.

---

## 6. Verification Status & Reproducibility (10 pts)

### Local Harness Verification (Verified)
The `verigraph-ple` codebase is validated by an automated local test suite (`tests/test_harness.py`) using only the Python 3.11+ standard library and `websockets`:
- **Unit Verification:** Validates `clip_text` middle-out truncation, `CostLedger` token accounting, `StagnationGuard` loop detection, `verify_deliverable_content` corruption detection (`NaN`, `TODO`, empty JSON), and `check_physical_metrics` physical bound checks.
- **End-to-End WebSocket Integration:** Spins up an ephemeral TaskBridge v1 mock server (`session_start` -> `execute` -> `complete`) and an OpenAI-compatible mock model proxy, verifying that `VeriGraphAgent` executes bash/file tools, catches a missing deliverable in Stage 3, remediates the file, and returns `complete` with zero uncaught exceptions.

### Official 29-Task Dev Set Evaluation Runbook
In accordance with strict scientific reporting standards, we do not report unverified or extrapolated dev-set scores. Generating official competition `artifacts/` (`result.json`, `traj.json`, `eval.json`, `usage.json`) on the 29 Hugging Face dev tasks (`google-research-org/ple-bench`, `split="dev"`) requires executing the Harbor container evaluation pipeline prior to final submission lock:

```bash
# 1. Start the official model proxy and verify connectivity
export MODEL_PROXY_URL="http://localhost:8000/v1"
export MODEL_PROXY_KEY="<COMPETITION_PROXY_KEY>"

# 2. Launch the VeriGraph TaskBridge WebSocket server
python3 -m verigraph.server --host 0.0.0.0 --port 8765 &

# 3. Execute the official PLE evaluation harness across the 29 dev tasks
python3 eval/run.py \
  --agent-url ws://localhost:8765 \
  --submission submission.yaml \
  --split dev \
  --output-dir artifacts/
```
