"""Contract test: a TIGHTEN verdict reaches the DISPATCHED CHILD on a stock hermes-agent v1.1.x.

Why: B1 — before this change the review gate audited a TIGHTEN verdict but the
constraints never reached the child (the fan-out path acted on BLOCK only, and
the engine seam parked them in a ``gate_constraints`` key stock ignores). The
unit tests in test_gate.py / test_orchestrator.py prove the rewrite with fakes;
this proves the thing that matters on the real host: the prompt the child model
actually receives contains the reviewer's constraint, and only the task the
reviewer wrote it for.
What: The stock plugin loader loads this plugin; a real agent turn issues
``delegate_task`` (engine seam: middleware + hook) and
``hermes_mpm_orchestrate`` (internal registry dispatch: ``orchestrator._gate_tasks``);
the gate's real urllib reviewer call goes to a local stand-in whose verdict is
scripted per prompt. Only the model HTTP calls are faked; the child's prompt is
read from the fake model API's view of the request.
Test: run with hermes-agent importable (see test_contract_stock.py); skipped
otherwise. Set MPM_GATE_EVIDENCE_DIR to keep the child prompts, the reviewer
traffic and the audit log as files.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

try:
    import run_agent  # noqa: F401 - v1.1 marker
    from agent import turn_api_call  # noqa: F401 - v1.1 marker
    from agent.delegation_provider import DelegationProvider  # noqa: F401 - v1.1 marker
    from gateway import session_context  # noqa: F401 - v1.1 marker
    from hermes_cli import plugins  # noqa: F401 - v1.1 marker
except ImportError as exc:
    pytest.skip(f"hermes-agent v1.1+ is not importable: {exc}", allow_module_level=True)

from .test_contract_gate_cross_lab import (  # noqa: F401 - load_host is a fixture here too
    _audit,
    _gate_lines,
    _glm_gate,
    _keep,
    load_host,
)
from .test_contract_stock import _args_seen_by_hooks, _text

HEADER = "[review gate — mandatory constraints]"
ROTATE = "rotate the auth keys"
RESEARCH = "research rotation practice"
ROTATE_RULE = "staging only, no production systems"
RESEARCH_RULE = "cite sources"

SCRIPT = [(ROTATE, f"TIGHTEN: {ROTATE_RULE}"), (RESEARCH, f"TIGHTEN: {RESEARCH_RULE}")]


class _ScriptedReviewer:
    """A local OpenAI-compatible endpoint standing in for the reviewer.

    Why: call_reviewer is a real urllib POST; pointing reviewer.base_url here
    keeps that path real while making each request observable and the verdict
    scriptable per prompt (first matching substring wins, else ``default``).
    """

    def __init__(self, script: list[tuple[str, str]], default: str = "ALLOW") -> None:
        self.script = script
        self.default = default
        self.requests: list[dict] = []
        stand_in = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server API
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length))
                prompt = body["messages"][1]["content"]
                reply = stand_in._reply_to(prompt)
                stand_in.requests.append({"model": body["model"], "prompt": prompt, "reply": reply})
                data = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args) -> None:  # noqa: A002 - base signature
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _reply_to(self, prompt: str) -> str:
        for needle, reply in self.script:
            if needle in prompt:
                return reply
        return self.default

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def reviewed(self) -> list[str]:
        """The goals the reviewer was asked about, in request order."""
        goals = []
        for request in self.requests:
            args = json.loads(request["prompt"].split("delegate_task call:\n", 1)[1])
            tasks = args.get("tasks") or [
                {"goal": args.get("goal"), "context": args.get("context")}
            ]
            goals.append(json.dumps(tasks[0].get("goal")))
        return goals

    def transcript(self) -> str:
        lines = [f"reviewer endpoint: {self.url}/chat/completions"]
        lines.append(f"reviewer requests received: {len(self.requests)}")
        for request, goal in zip(self.requests, self.reviewed(), strict=True):
            lines.append(f"  reviewed task goal={goal}  model={request['model']}")
            lines.append(f"  reviewer replied: {request['reply']}")
        return "\n".join(lines)


@pytest.fixture
def scripted_reviewer(monkeypatch):
    """Factory for scripted reviewer stand-ins; every server is closed on teardown."""
    monkeypatch.setenv("MPM_TEST_REVIEWER_KEY", "test-key-glm")
    servers: list[_ScriptedReviewer] = []

    def start(script: list[tuple[str, str]], default: str = "ALLOW") -> _ScriptedReviewer:
        servers.append(_ScriptedReviewer(script, default))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def _child(host, needle: str):
    """The child whose prompt mentions ``needle`` (children start in parallel, so not by index)."""
    matches = [c for c in host.children if needle in _text(c.messages)]
    assert len(matches) == 1, (
        f"expected exactly one child asked about {needle!r}, got {len(matches)}"
    )
    return matches[0]


def _child_user_text(child) -> str:
    """The non-system messages the child model received — what it actually reads."""
    return "\n".join(str(m.get("content")) for m in child.messages if m.get("role") != "system")


def _transcript(
    title: str, call: str, result: dict, server: _ScriptedReviewer, host, tmp_path, caplog
) -> str:
    children = []
    for child in host.children:
        text = _child_user_text(child)
        children.append(f"--- child model={child.model} ---\n{text.rstrip()}\n")
    return (
        f"{title}\n\n$ {call}\n-> {json.dumps(result)[:400]}\n\n"
        f"{server.transcript()}\n\n"
        f"children started: {[c.model for c in host.children]}\n\n"
        "children received:\n" + "\n".join(children)
        + "\ngate log:\n" + _gate_lines(caplog) + "\n\naudit:\n"
        + "".join(f"  {r}\n" for r in _audit(tmp_path))
    )


def test_engine_seam_tighten_reaches_each_dispatched_child(
    load_host, scripted_reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """delegate_task(tasks=[...]): a per-task TIGHTEN lands in that child's prompt,
    not its sibling's."""
    server = scripted_reviewer(SCRIPT)
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        seen = _args_seen_by_hooks()
        args = {"tasks": [
            {"goal": f"{ROTATE} on the cluster", "context": "staging host only"},
            {"goal": f"{RESEARCH} for api keys", "context": "read-only"},
        ]}
        result = host.delegate(args)

    assert "error" not in result, result
    assert len(host.children) == 2, result
    # The engine honoured the middleware rewrite: the tool received the tightened tasks.
    dispatched = seen[0]["tasks"]
    assert HEADER in dispatched[0]["context"] and f"- {ROTATE_RULE}" in dispatched[0]["context"]
    assert dispatched[0]["context"].startswith("staging host only")
    assert HEADER in dispatched[1]["context"] and f"- {RESEARCH_RULE}" in dispatched[1]["context"]
    assert "gate_constraints" not in seen[0]
    # ...and so did the children: each prompt carries its own constraint only.
    rotated = _child_user_text(_child(host, ROTATE))
    researched = _child_user_text(_child(host, RESEARCH))
    assert HEADER in rotated and f"- {ROTATE_RULE}" in rotated, rotated
    assert "cite sources" not in rotated
    assert rotated.index("staging host only") < rotated.index(HEADER)
    assert HEADER in researched and f"- {RESEARCH_RULE}" in researched, researched
    assert ROTATE_RULE not in researched
    assert sorted(server.reviewed()) == sorted([json.dumps(args["tasks"][0]["goal"]),
                                                json.dumps(args["tasks"][1]["goal"])])
    assert [(r["decision"], r["constraints"]) for r in _audit(tmp_path)] == [
        ("tighten", [ROTATE_RULE, RESEARCH_RULE])
    ]
    assert "gate TIGHTEN" not in caplog.text  # the engine seam does not log like the fan-out seam

    _keep("engine-seam-tighten.txt", _transcript(
        "delegate_task(tasks=[...]) with per-task TIGHTEN verdicts "
        "(engine seam: middleware rewrite)",
        f'delegate_task({json.dumps(args)})', result, server, host, tmp_path, caplog))


def test_fan_out_seam_tighten_reaches_the_dispatched_child(
    load_host, scripted_reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """hermes_mpm_orchestrate: the internal registry dispatch bypasses the hook, so
    orchestrator._gate_tasks must be the one to put the constraint in the child's prompt."""
    server = scripted_reviewer([(ROTATE, f"TIGHTEN: {ROTATE_RULE}")], default="ALLOW")
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        args = {"goal": "ops batch", "subtasks": [
            {"profile": "ops", "goal": f"{ROTATE} tonight", "context": "do it now"},
            {"profile": "engineer", "goal": "write the retry helper", "context": "read-only"},
        ]}
        result = host.turn("run it", ("hermes_mpm_orchestrate", args))

    assert "error" not in result, result
    assert "blocked" not in result, result
    assert len(host.children) == 2, result
    rotated = _child_user_text(_child(host, ROTATE))
    helper = _child_user_text(_child(host, "retry helper"))
    assert HEADER in rotated and f"- {ROTATE_RULE}" in rotated, rotated
    assert rotated.index("do it now") < rotated.index(HEADER)
    assert HEADER not in helper, "an ALLOWED subtask must be dispatched untouched"
    assert "retry helper" not in " ".join(
        r["prompt"] for r in server.requests if ROTATE in r["prompt"]
    )
    # One audit record per gated subtask: the tightened one carries exactly the
    # reviewer's constraint.
    assert [(r["decision"], r["constraints"]) for r in _audit(tmp_path)] == [
        ("tighten", [ROTATE_RULE]), ("allow", [])
    ]
    assert "gate TIGHTEN applied 1 constraint(s) to subtask" in caplog.text, caplog.text

    _keep("fan-out-seam-tighten.txt", _transcript(
        "hermes_mpm_orchestrate fan-out with one TIGHTEN and one ALLOW "
        "(internal registry dispatch)",
        f"hermes_mpm_orchestrate({json.dumps(args)})", result, server, host, tmp_path, caplog))


def test_single_goal_call_tighten_reaches_the_child(
    load_host, scripted_reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """The plain single-goal shape: the constraint lands in the top-level context
    the child reads."""
    server = scripted_reviewer([(ROTATE, f"TIGHTEN: {ROTATE_RULE}")], default="ALLOW")
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        seen = _args_seen_by_hooks()
        args = {"goal": f"{ROTATE} on the cluster", "context": "staging host only"}
        result = host.delegate(args)

    assert "error" not in result, result
    assert len(host.children) == 1, result
    child_text = _child_user_text(host.children[0])
    assert HEADER in child_text and f"- {ROTATE_RULE}" in child_text, child_text
    assert child_text.index("staging host only") < child_text.index(HEADER)
    assert "gate_constraints" not in seen[0]
    assert [(r["decision"], r["constraints"]) for r in _audit(tmp_path)] == [
        ("tighten", [ROTATE_RULE])
    ]

    _keep("single-goal-tighten.txt", _transcript(
        "delegate_task(goal=..., context=...) with a TIGHTEN verdict (single-goal shape)",
        f"delegate_task({json.dumps(args)})", result, server, host, tmp_path, caplog))


def test_fan_out_subtask_without_context_carries_constraint_in_goal(
    load_host, scripted_reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """A profile-based subtask with no ``context`` (the common shape): the empty-base
    rule forbids growing an empty context, so the block rides in the ``goal`` instead —
    the one field every child reads."""
    server = scripted_reviewer([(ROTATE, f"TIGHTEN: {ROTATE_RULE}")], default="ALLOW")
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        args = {"goal": "ops batch", "subtasks": [{"profile": "ops", "goal": f"{ROTATE} tonight"}]}
        result = host.turn("run it", ("hermes_mpm_orchestrate", args))

    assert "error" not in result, result
    assert len(host.children) == 1, result
    child_text = _child_user_text(host.children[0])
    assert HEADER in child_text and f"- {ROTATE_RULE}" in child_text, child_text
    assert child_text.index(f"{ROTATE} tonight") < child_text.index(HEADER)
    assert "CONTEXT:" not in child_text, "a context-less subtask must not grow one"
    assert [(r["decision"], r["constraints"]) for r in _audit(tmp_path)] == [
        ("tighten", [ROTATE_RULE])
    ]

    _keep("fan-out-goal-fallback.txt", _transcript(
        "hermes_mpm_orchestrate fan-out, subtask WITHOUT context: the constraint rides in the goal",
        f"hermes_mpm_orchestrate({json.dumps(args)})", result, server, host, tmp_path, caplog))


def test_allow_verdict_leaves_the_child_prompt_untouched(
    load_host, scripted_reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """Control: with ALLOW verdicts the child prompt carries no constraint block at all."""
    server = scripted_reviewer([], default="ALLOW")
    args = {"goal": f"{ROTATE} on the cluster", "context": "staging host only"}
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        result = host.delegate(args)

    assert "error" not in result, result
    assert len(host.children) == 1, result
    child_text = _child_user_text(host.children[0])
    assert HEADER not in child_text and "staging host only" in child_text, child_text
    assert [(r["decision"], r["constraints"]) for r in _audit(tmp_path)] == [("allow", [])]

    _keep("allow-control.txt", _transcript(
        "control: delegate_task(goal=..., context=...) with an ALLOW verdict",
        f"delegate_task({json.dumps(args)})",
        result, server, host, tmp_path, caplog))
