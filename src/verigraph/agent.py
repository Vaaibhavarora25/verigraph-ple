"""Multi-stage constraint-first engineering agent loop for PLE-Bench."""

from __future__ import annotations

import asyncio
import json
import os
import taskbridge

from .llm_client import PLEChatClient
from .memory import CostLedger, clip_text
from .planner import extract_task_spec, format_spec_brief
from .verifier import StagnationGuard, verify_deliverable_content

WRAP_UP_SEC = 240
MIN_STEP_SEC = 120
PLAN_SHARE = 0.10
CHECK_SHARE = 0.25
MAX_NUDGES = 3
MAX_FIX_ROUNDS = int(os.environ.get("VERIGRAPH_MAX_FIX_ROUNDS", "3"))
MAX_OUTPUT_TOKENS = int(os.environ.get("VERIGRAPH_MAX_OUTPUT_TOKENS", "32000"))

WRAP_UP_MSG = {"role": "user", "content": "Time is up for this step. Stop calling tools and reply with your final structured answer."}

PLANNER_SYS = (
    "You are the Lead Engineering Planner inside a Linux container at {workdir} with no internet access. "
    "Inspect files with read-only tools (bash, read_file, mcp_call if available), verify exact deliverable paths/formats, "
    "list every Hard Constraint (G) vs Design Objective (O), and write a concise code-first execution plan without modifying files."
)

WORKER_SYS = (
    "You are an expert Physical-Engineering Systems Engineer at {workdir} (no internet). "
    "Compute with Python scripts rather than mental arithmetic, explicitly enforce ALL Hard Constraints (G) first, "
    "optimize the objective (O), write deliverables in grader-friendly formats (.md/.csv/.json/.pdf/.docx/.xlsx), "
    "and re-open written files to verify calculations before answering."
)

VERIFIER_SYS = (
    "You are an independent Engineering QA Auditor at {workdir}. "
    "Recompute key physical numbers and check every Hard Constraint (G), unit conversion, deliverable path, and file completeness. "
    "Do NOT modify files. Reply with ONLY the single word PASS if everything holds; otherwise reply with a numbered list of concrete gaps."
)


def _tool_def(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def build_toolset(has_mcp: bool, readonly: bool = False) -> list[dict]:
    tools = [
        _tool_def("bash", "Execute a bash command inside the task container (120s default).", {"command": {"type": "string"}}, ["command"]),
        _tool_def("read_file", "Read a file inside the task container.", {"path": {"type": "string"}}, ["path"]),
    ]
    if not readonly:
        tools.append(
            _tool_def(
                "write_file",
                "Write or overwrite a file in the task container.",
                {"path": {"type": "string"}, "content": {"type": "string"}},
                ["path", "content"],
            )
        )
    if has_mcp:
        tools.append(
            _tool_def(
                "mcp_call",
                "Invoke a tool on one of the task container's local MCP servers.",
                {
                    "server": {"type": "string"},
                    "tool": {"type": "string"},
                    "arguments_json": {"type": "string"},
                },
                ["server", "tool", "arguments_json"],
            )
        )
    return tools


async def run_tool_call(
    session: taskbridge.Session,
    mcp_clients: dict[str, taskbridge.MCPClient],
    fn: dict,
    guard: StagnationGuard,
    written_files: list[str],
) -> str:
    name = fn.get("name", "")
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args)
        if not isinstance(args, dict):
            raise TypeError("arguments must be JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return f"error: invalid JSON arguments ({exc}); retry with valid JSON object."

    try:
        if name == "bash":
            res = await session.exec(args["command"])
            out = clip_text(f"exit code {res['exit_code']}\n{res['output']}")
            if res["exit_code"] != 0 and guard.record_failure(name, fn["arguments"], out):
                out += "\n[VeriGraph Guard: identical bash command failed repeatedly; switch approach instead of retrying.]"
            return out

        if name == "read_file":
            raw = await session.read_file(args["path"])
            return clip_text(raw.decode("utf-8", "replace"))

        if name == "write_file":
            path = str(args["path"])
            content = str(args["content"])
            written = await session.write_file(path, content)
            if path not in written_files:
                written_files.append(path)
            check = verify_deliverable_content(path, content)
            note = f"wrote {written} bytes to {path}"
            if not check.passed:
                errs = "; ".join(f"{i.code}: {i.message}" for i in check.issues)
                note += f"\n[VeriGraph Auto-Check FAILED: {errs}. Fix immediately.]"
            elif check.issues:
                warns = "; ".join(f"{i.code}: {i.message}" for i in check.issues)
                note += f"\n[VeriGraph Auto-Check WARN: {warns}]"
            return note

        if name == "mcp_call":
            srv = str(args["server"])
            tool_name = str(args["tool"])
            t_args = json.loads(args.get("arguments_json") or "{}")
            client = mcp_clients.get(srv)
            if client is None:
                return f"error: unknown MCP server {srv!r}; available={sorted(mcp_clients)}"
            res = await client.call_tool(tool_name, t_args)
            return clip_text(json.dumps(res, ensure_ascii=False))

        return f"error: unknown tool {name!r}"
    except (taskbridge.TaskError, KeyError, ValueError) as exc:
        out = f"error: {type(exc).__name__}: {exc}"
        if guard.record_failure(name, fn.get("arguments", "{}"), out):
            out += "\n[VeriGraph Guard: repeated failure detected; change strategy.]"
        return out


async def run_agent_loop(
    session: taskbridge.Session,
    llm: PLEChatClient,
    ledger: CostLedger,
    mcp_clients: dict[str, taskbridge.MCPClient],
    guard: StagnationGuard,
    written_files: list[str],
    messages: list[dict],
    tools: list[dict],
    until_sec: float,
    *,
    record_final: bool = False,
) -> str:
    nudges = 0
    head = ""
    while True:
        left = session.time_left()
        wrap_up = left is not None and left < until_sec
        if wrap_up and messages[-1:] != [WRAP_UP_MSG]:
            messages.append(dict(WRAP_UP_MSG))

        if left is None:
            call_timeout = None
        elif wrap_up:
            call_timeout = min(WRAP_UP_SEC, max(5.0, left))
        else:
            call_timeout = max(10.0, left - until_sec)

        try:
            coro = llm.chat_with_recovery(
                session,
                messages,
                tools,
                "none" if wrap_up else "auto",
                MAX_OUTPUT_TOKENS,
                until_sec,
            )
            reply = await (asyncio.wait_for(coro, call_timeout) if call_timeout is not None else coro)
        except asyncio.TimeoutError:
            if wrap_up:
                return head
            continue

        usage = reply.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        cached_tok = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        if in_tok or out_tok:
            ledger.add(in_tok, out_tok, cached_tok)
            await session.usage(llm.model_name, in_tok, out_tok, cached_tok)

        choice = reply["choices"][0]
        msg = choice["message"]
        cut = choice.get("finish_reason") == "length"
        content = msg.get("content") or ""
        text = head + content
        if record_final and text:
            session.final_message = text

        tool_calls = msg.get("tool_calls") or []
        turn = {k: v for k, v in msg.items() if v is not None}

        if wrap_up or not tool_calls:
            turn.pop("tool_calls", None)
            if content:
                messages.append(turn)
            if wrap_up or (content and not cut) or nudges >= MAX_NUDGES:
                return text
            nudges += 1
            head = text
            messages.append(
                {
                    "role": "user",
                    "content": "Your reply was cut off; continue from where it stopped." if cut else "Continue and provide your complete answer.",
                }
            )
            continue

        nudges, head = 0, ""
        messages.append(turn)
        for call in tool_calls:
            fn = call["function"]
            await session.log(f"{fn.get('name')} {str(fn.get('arguments', ''))[:160]}")
            tool_out = await run_tool_call(session, mcp_clients, fn, guard, written_files)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": tool_out})


async def solve(session: taskbridge.Session, llm_client: PLEChatClient | None = None) -> str:
    """Main entry coroutine passed to taskbridge.run(solve)."""
    llm = llm_client or PLEChatClient()
    owns_client = llm_client is None
    ledger = CostLedger()
    guard = StagnationGuard(max_repeats=3)
    written_files: list[str] = []

    mcp_clients: dict[str, taskbridge.MCPClient] = {}
    mcp_summary_lines: list[str] = []
    for srv in session.mcp_servers:
        name = str(srv.get("name") or f"mcp-{len(mcp_clients)}")
        url = str(srv.get("url") or "")
        if url:
            client = taskbridge.MCPClient(session, url)
            mcp_clients[name] = client
            try:
                await client.initialize()
                tools_list = await client.list_tools()
                names = [t.get("name", "") for t in (tools_list or [])[:25]]
                mcp_summary_lines.append(f"- {name}: {len(tools_list or [])} tools (sample: {', '.join(names)})")
            except Exception as exc:
                mcp_summary_lines.append(f"- {name}: init deferred ({exc})")

    spec = extract_task_spec(session.instruction, workdir=session.workdir, mcp_count=len(mcp_clients))
    spec_brief = format_spec_brief(spec)
    if mcp_summary_lines:
        spec_brief += "\nMCP Catalog:\n" + "\n".join(mcp_summary_lines)

    total = session.time_left()

    def until(share: float) -> float:
        return 0.0 if total is None else total * share

    def has_time(threshold: float) -> bool:
        left = session.time_left()
        return left is None or (left - threshold) >= MIN_STEP_SEC

    has_mcp = bool(mcp_clients)
    ro_tools = build_toolset(has_mcp=has_mcp, readonly=True)
    rw_tools = build_toolset(has_mcp=has_mcp, readonly=False)

    try:
        planner_msgs = [
            {"role": "system", "content": PLANNER_SYS.format(workdir=session.workdir)},
            {"role": "user", "content": f"## Task\n{session.instruction}\n\n## VeriGraph Constraint Spec\n{spec_brief}"},
        ]
        plan = await run_agent_loop(session, llm, ledger, mcp_clients, guard, written_files, planner_msgs, ro_tools, until(1.0 - PLAN_SHARE))
        await session.log(f"plan ready ({len(plan)} chars); {ledger.format_summary()}")

        worker_msgs = [
            {"role": "system", "content": WORKER_SYS.format(workdir=session.workdir)},
            {
                "role": "user",
                "content": f"## Task\n{session.instruction}\n\n## VeriGraph Constraint Spec\n{spec_brief}\n\n## Execution Plan\n{plan}",
            },
        ]
        summary = await run_agent_loop(session, llm, ledger, mcp_clients, guard, written_files, worker_msgs, rw_tools, until(CHECK_SHARE), record_final=True)

        for round_idx in range(MAX_FIX_ROUNDS):
            if not has_time(until(CHECK_SHARE / 2)):
                break
            review_prompt = (
                f"## Task\n{session.instruction}\n\n## Constraint Spec\n{spec_brief}\n\n"
                f"## Files Written\n{written_files}\n\n## Engineer Summary\n{summary}"
            )
            verifier_msgs = [
                {"role": "system", "content": VERIFIER_SYS.format(workdir=session.workdir)},
                {"role": "user", "content": review_prompt},
            ]
            verdict = await run_agent_loop(session, llm, ledger, mcp_clients, guard, written_files, verifier_msgs, ro_tools, until(CHECK_SHARE / 2))
            await session.log(f"verifier round {round_idx + 1}: {verdict[:400]}")
            if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not has_time(WRAP_UP_SEC):
                break
            worker_msgs.append(
                {
                    "role": "user",
                    "content": f"Independent engineering audit found these gaps:\n{verdict}\n\nFix all gaps, recompute affected values, and return an updated final summary.",
                }
            )
            summary = await run_agent_loop(session, llm, ledger, mcp_clients, guard, written_files, worker_msgs, rw_tools, WRAP_UP_SEC, record_final=True) or summary

        await session.log(f"completed | {ledger.format_summary()} | files={written_files}")
        return summary or session.final_message or f"Completed task; deliverables written: {written_files}"
    finally:
        if owns_client:
            await llm.aclose()
