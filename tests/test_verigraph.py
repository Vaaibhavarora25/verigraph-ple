"""Comprehensive tests including official submission.yaml validation and real PLE WebSocket wire protocol."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import sys
import websockets
import yaml
import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import taskbridge
from verigraph.agent import build_toolset, solve
from verigraph.llm_client import PLEChatClient, build_chat_payload, resolve_reasoning_effort
from verigraph.memory import CostLedger, clip_text, shorten_oldest_tool_results
from verigraph.planner import EngineeringDomain, classify_domain, extract_task_spec, format_spec_brief
from verigraph.verifier import (
    StagnationGuard,
    check_physical_metrics,
    convert_to_si,
    verify_deliverable_content,
)


def test_submission_yaml_conforms_to_official_ple_spec():
    sub_path = ROOT / "submission.yaml"
    raw = sub_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) <= 16 * 1024
    doc = yaml.safe_load(raw)

    allowed_keys = {"name", "model_api", "model_base_url", "install", "serve", "env"}
    assert set(doc.keys()).issubset(allowed_keys)
    assert doc["name"] == "verigraph-ple"
    assert doc["model_api"] in {
        "google-cloud/gemini-4-argon",
        "google-cloud/gemini-4-carbon",
        "google-cloud/gemini-4-neon",
        "google-cloud/gemini-4-hydrogen",
        "google-cloud/gemini-3.8-flash",
        "google-cloud/gemini-3.1-pro-preview",
        "google-cloud/claude-opus-5-5",
        "google-cloud/gpt-oss-120b",
        "google-cloud/glm-5.2",
        "google-cloud/gemma-4-26b",
        "google-cloud/llama-4-maverick",
    }
    assert "{src}/serve.py" in doc["serve"]
    assert "/opt/harness/venv" in doc["install"]
    reserved_env = {"PORT", "HOME", "USER", "HTTP_PROXY", "HTTPS_PROXY", "OPENAI_API_KEY", "MODEL_API_KEY"}
    assert not (set(doc.get("env", {}).keys()) & reserved_env)

    # If the cloned official google-research/ple kit exists on this machine, validate directly with kit.spec
    official_ple = pathlib.Path(
        r"C:\Users\vabee\.gemini\antigravity\brain\8fd6320f-f07d-406f-b71a-cd18d1b2a254\scratch\google-research-ple"
    )
    if official_ple.exists():
        sys.path.insert(0, str(official_ple))
        try:
            from kit import spec as official_spec  # type: ignore

            loaded = official_spec.load(ROOT)
            assert loaded.name == "verigraph-ple"
            assert loaded.model.api == "google-cloud/claude-opus-5-5"
        finally:
            sys.path.remove(str(official_ple))


def test_planner_domain_and_spec_extraction():
    prompt = (
        "Design a W14 steel column under seismic ASCE 7 load.\n"
        "- Factor of safety must not fall below 1.67.\n"
        "- Minimize total steel mass in kg.\n"
        "Deliverables: /app/out/calc_package.json and out/summary.md."
    )
    assert classify_domain(prompt) == EngineeringDomain.STRUCTURAL
    spec = extract_task_spec(prompt, workdir="/app", mcp_count=1)
    assert spec.requires_mcp is True
    assert any("1.67" in c for c in spec.hard_constraints)
    assert any("Minimize total steel mass" in o for o in spec.objectives)
    assert "/app/out/calc_package.json" in spec.deliverable_paths
    assert "/app/out/summary.md" in spec.deliverable_paths
    brief = format_spec_brief(spec)
    assert "G=0" in brief

    assert classify_domain("Size NEC 240V feeder breaker kVA ampacity and voltage drop") == EngineeringDomain.ELECTRICAL
    assert classify_domain("Compute foundation bearing capacity and settlement on clay") == EngineeringDomain.CIVIL
    assert classify_domain("Optimize ASHRAE chiller plant BTU pump head and piping") == EngineeringDomain.MECHANICAL


def test_verifier_units_physics_and_deliverables():
    dim, val = convert_to_si(250.0, "MPa")
    assert dim == "stress_pa" and val == pytest.approx(250e6)

    bad = check_physical_metrics({"safety_factor_bending": 0.92, "demand_capacity_ratio": 1.15, "area_mm2": -5.0})
    codes = {i.code for i in bad.issues}
    assert bad.passed is False
    assert {"LOW_SAFETY_FACTOR", "OVERSTRESSED_DCR", "NON_POSITIVE_GEOMETRY"}.issubset(codes)

    good = check_physical_metrics({"safety_factor_bending": 2.1, "demand_capacity_ratio": 0.72, "area_mm2": 4500.0})
    assert good.passed is True

    rep_json = verify_deliverable_content("/app/calc.json", json.dumps({"safety_factor": 0.8}))
    assert rep_json.passed is False
    rep_csv = verify_deliverable_content("/app/table.csv", "col1,col2\n1,2\n")
    assert rep_csv.passed is True
    rep_py = verify_deliverable_content("/app/solve.py", "def ok(:\n")
    assert rep_py.passed is False


def test_stagnation_guard_triggers_at_threshold():
    g = StagnationGuard(max_repeats=3)
    assert g.record_failure("bash", '{"command":"x"}', "err") is False
    assert g.record_failure("bash", '{"command":"x"}', "err") is False
    assert g.record_failure("bash", '{"command":"x"}', "err") is True


def test_memory_and_claude_gemini_payload_rules():
    assert "characters cut" in clip_text("a" * 30000, max_chars=2000)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "tool", "tool_call_id": "1", "content": "x" * 5000},
        {"role": "tool", "tool_call_id": "2", "content": "y" * 5000},
    ]
    cut = shorten_oldest_tool_results(msgs, cut_keep=500)
    assert cut == 1 and len(msgs[2]["content"]) < 600 and len(msgs[3]["content"]) == 5000

    p_claude = build_chat_payload("claude-opus-5-5", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [], "auto", 32000, "max")
    assert p_claude["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in p_claude and "top_p" not in p_claude and "thinkingBudget" not in p_claude

    assert resolve_reasoning_effort("gemini-4-argon") == "high"
    assert resolve_reasoning_effort("claude-opus-5-5") == "max"
    assert len(build_toolset(has_mcp=True, readonly=False)) == 4
    assert len(build_toolset(has_mcp=False, readonly=True)) == 2

    ledger = CostLedger()
    ledger.add(1000, 200, 600)
    assert "uncached=400" in ledger.format_summary()


def test_end_to_end_websocket_protocol_with_mock_evaluator():
    turn_counter = {"n": 0}

    def mock_llm_handler(request: httpx.Request) -> httpx.Response:
        turn_counter["n"] += 1
        step = turn_counter["n"]
        # Step 1: Planner replies with plan (no tool calls)
        if step == 1:
            msg = {"role": "assistant", "content": "Plan: verify loads and write /app/result.json."}
        # Step 2: Worker issues bash + write_file tool calls
        elif step == 2:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc-1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls -la"}'}},
                    {
                        "id": "tc-2",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "/app/result.json", "content": json.dumps({"safety_factor": 2.4, "mass_kg": 180.0})}),
                        },
                    },
                ],
            }
        # Step 3: Worker replies final summary
        elif step == 3:
            msg = {"role": "assistant", "content": "Wrote /app/result.json with safety_factor=2.4 and mass_kg=180.0."}
        # Step 4: Verifier replies PASS
        else:
            msg = {"role": "assistant", "content": "PASS"}

        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 100}},
            },
        )

    async def run_scenario():
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(mock_llm_handler))
        llm = PLEChatClient(base_url="https://mock.local/v1", api_key="test-key", model_name="claude-opus-5-5")
        llm.client = mock_http
        written_store = {}
        seen_frames = []

        async def handle(ws):
            task = json.loads(await ws.recv())
            session = taskbridge.Session(ws, task)

            async def wrapped():
                return await solve(session, llm_client=llm)

            # Reuse taskbridge Session wire handling cleanly
            reader = asyncio.create_task(session._read())
            try:
                summary = await wrapped()
                await ws.send(json.dumps({"type": "done", "final_message": summary}))
            finally:
                reader.cancel()

        async with websockets.serve(handle, "127.0.0.1", 0, max_size=16 * 2**20, ping_interval=None) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as eval_ws:
                await eval_ws.send(
                    json.dumps(
                        {
                            "type": "task",
                            "protocol": 1,
                            "session": "test-sess-01",
                            "instruction": "Minimize mass_kg with safety_factor >= 1.5 and write /app/result.json.",
                            "workdir": "/app",
                            "limits": {"agent_timeout_sec": 3600, "exec_timeout_sec": 600, "max_output_bytes": 100000, "max_write_bytes": 10000000},
                            "mcp_servers": [],
                        }
                    )
                )
                while True:
                    frame = json.loads(await eval_ws.recv())
                    seen_frames.append(frame)
                    ftype = frame.get("type")
                    if ftype == "exec":
                        await eval_ws.send(json.dumps({"type": "result", "id": frame["id"], "exit_code": 0, "output": "ok\n", "truncated": False, "timed_out": False}))
                    elif ftype == "write_file":
                        raw = base64.b64decode(frame["content_b64"]).decode("utf-8")
                        written_store[frame["path"]] = raw
                        await eval_ws.send(json.dumps({"type": "result", "id": frame["id"], "ok": True, "size": len(raw)}))
                    elif ftype == "done":
                        break

        await mock_http.aclose()
        return written_store, seen_frames

    written, frames = asyncio.run(run_scenario())
    assert "/app/result.json" in written
    assert json.loads(written["/app/result.json"])["safety_factor"] == 2.4
    types = [f["type"] for f in frames]
    assert "usage" in types and "log" in types and types[-1] == "done"
    done_frame = [f for f in frames if f["type"] == "done"][0]
    assert "/app/result.json" in done_frame["final_message"]


def test_auto_check_flags_invalid_json_deliverable_in_tool_call():
    from verigraph.agent import run_tool_call

    class _FakeSession:
        async def write_file(self, path, content):
            return len(content.encode("utf-8"))

        async def exec(self, command):
            return {"exit_code": 1, "output": "boom"}

    guard = StagnationGuard(max_repeats=2)
    written: list[str] = []

    async def check():
        bad = await run_tool_call(
            _FakeSession(),
            {},
            {"name": "write_file", "arguments": json.dumps({"path": "/app/out.json", "content": json.dumps({"safety_factor": 0.7})})},
            guard,
            written,
        )
        assert "VeriGraph Auto-Check FAILED" in bad and "LOW_SAFETY_FACTOR" in bad
        good = await run_tool_call(
            _FakeSession(),
            {},
            {"name": "write_file", "arguments": json.dumps({"path": "/app/out.json", "content": json.dumps({"safety_factor": 1.9})})},
            guard,
            written,
        )
        assert "FAILED" not in good
        b1 = await run_tool_call(_FakeSession(), {}, {"name": "bash", "arguments": '{"command":"bad"}'}, guard, written)
        b2 = await run_tool_call(_FakeSession(), {}, {"name": "bash", "arguments": '{"command":"bad"}'}, guard, written)
        assert "VeriGraph Guard" not in b1 and "VeriGraph Guard" in b2

    asyncio.run(check())
    assert written == ["/app/out.json"]


def test_unit_conversions_imperial_and_si():
    assert convert_to_si(10.0, "kip") == ("force_n", pytest.approx(44482.216))
    assert convert_to_si(12.0, "ft") == ("length_m", pytest.approx(3.6576))
    assert convert_to_si(500.0, "kW") == ("power_w", pytest.approx(500000.0))
    with pytest.raises(ValueError):
        convert_to_si(1.0, "furlong")


def test_wrap_up_triggers_when_deadline_near():
    class _NearDeadlineSession:
        instruction = "Compute truss load and write /app/truss.md."
        workdir = "/app"
        mcp_servers = []
        final_message = ""
        _calls = 0

        def time_left(self):
            self._calls += 1
            return 1000.0 if self._calls == 1 else 50.0

        async def usage(self, *args):
            return None

        async def log(self, *args):
            return None

    async def run():
        seen_tool_choice = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            seen_tool_choice.append(body["tool_choice"])
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "Wrapped up safely."}, "finish_reason": "stop"}]},
            )

        llm = PLEChatClient(base_url="https://mock.local/v1", api_key="k", model_name="gemini-4-argon")
        llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            summary = await solve(_NearDeadlineSession(), llm_client=llm)
            assert "Wrapped up" in summary
            assert all(tc == "none" for tc in seen_tool_choice)
        finally:
            await llm.client.aclose()

    asyncio.run(run())

