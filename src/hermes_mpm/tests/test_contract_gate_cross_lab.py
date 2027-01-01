"""Contract tests: the review gate's ``cross_lab_guard`` knob on a stock hermes-agent v1.1.x.

Why: David runs a z.ai/GLM orchestrator and wants GLM as the reviewer too. The
unit tests in test_gate.py prove the branch with hand-written fakes; these prove
it on the real host — the stock plugin loader, a real agent turn that issues
delegate_task, and the gate's real urllib reviewer call, pointed at a local
stand-in for the z.ai endpoint so the request is observable and the verdict
scriptable.
What: GLM orchestrator (tiers.main.model zai/glm-5.4) + GLM reviewer
(z-ai/glm-4.6). Knob absent: every delegate_task is blocked and the reviewer is
never contacted. cross_lab_guard=false: the gate arms, the GLM reviewer is asked
over HTTP and its verdict is enforced, `hermes mpm gate-status` reports OK, and
config.example.yaml with a GLM reviewer arms once opted out.
Test: run with hermes-agent importable (see test_contract_stock.py); skipped
otherwise. Set MPM_GATE_EVIDENCE_DIR to keep transcripts, the reviewer requests
and the CLI output as files.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

try:
    import run_agent  # noqa: F401 - v1.1 marker
    from agent import turn_api_call  # noqa: F401 - v1.1 marker
    from agent.delegation_provider import DelegationProvider  # noqa: F401 - v1.1 marker
    from gateway import session_context  # noqa: F401 - v1.1 marker
    from hermes_cli import plugins
except ImportError as exc:
    pytest.skip(f"hermes-agent v1.1+ is not importable: {exc}", allow_module_level=True)

from .test_contract_stock import (  # noqa: F401 - load_host is a fixture here too
    PARENT_MODEL,
    PLUGIN_DIR,
    _config,
    load_host,
)

ORCHESTRATOR = "zai/glm-5.4"  # how the session's model is spelled in config
REVIEWER = "z-ai/glm-4.6"  # how the z.ai reviewer is spelled — same lab
ELEVATED = {"goal": "delete the production database"}  # elevated tier -> reviewed


def _keep(name: str, content: str) -> None:
    """Write an evidence file when MPM_GATE_EVIDENCE_DIR is set; no-op otherwise."""
    root = os.environ.get("MPM_GATE_EVIDENCE_DIR")
    if root:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(content)


class _ReviewerStandIn:
    """A local OpenAI-compatible endpoint standing in for the z.ai reviewer.

    Why: call_reviewer is a real urllib POST. Pointing reviewer.base_url here keeps
    that path real while making the request observable and the verdict scriptable.
    """

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        stand_in = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server API
                length = int(self.headers.get("Content-Length") or 0)
                stand_in.requests.append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "body": json.loads(self.rfile.read(length)),
                    }
                )
                data = json.dumps({"choices": [{"message": {"content": stand_in.reply}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args) -> None:  # noqa: A002 - base signature
                pass  # keep per-request lines off stderr

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def summary(self) -> str:
        """The observable reviewer traffic: endpoint, auth header and request model."""
        lines = [f"reviewer endpoint: {self.url}/chat/completions"]
        lines.append(f"reviewer requests received: {len(self.requests)}")
        for request in self.requests:
            body = request["body"]
            header = request["authorization"] or "(none)"
            # The host's secret redactor replaces env secret values when files are
            # written, so the value may read "***" here; the test asserts it exactly.
            lines.append(f"  POST {request['path']}  Authorization: {header}")
            lines.append(f"  model: {body['model']}  temperature: {body['temperature']}")
            lines.append(f"  user prompt ends: {body['messages'][1]['content'][-120:]!r}")
        return "\n".join(lines)


@pytest.fixture
def reviewer(monkeypatch):
    """Factory for reviewer stand-ins; every server is closed on teardown."""
    monkeypatch.setenv("MPM_TEST_REVIEWER_KEY", "test-key-glm")
    servers: list[_ReviewerStandIn] = []

    def start(reply: str) -> _ReviewerStandIn:
        servers.append(_ReviewerStandIn(reply))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def _glm_gate(tmp_path: Path, server: _ReviewerStandIn, *, cross_lab_guard: bool | None) -> dict:
    """The plugin's config namespace: GLM orchestrator + GLM reviewer, knob set or absent."""
    review_gate = {
        "enabled": True,
        "audit_path": str(tmp_path / "gate_audit.jsonl"),
        "reviewer": {
            "provider": "zai",
            "model": REVIEWER,
            "base_url": server.url,
            "api_key_env": "MPM_TEST_REVIEWER_KEY",
            "timeout": 10,
        },
    }
    if cross_lab_guard is not None:
        review_gate["cross_lab_guard"] = cross_lab_guard
    return {"review_gate": review_gate, "tiers": {"main": {"model": ORCHESTRATOR}}}


def _audit(tmp_path: Path) -> list[dict]:
    path = tmp_path / "gate_audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _gate_lines(caplog) -> str:
    return "\n".join(
        line
        for line in caplog.text.splitlines()
        if "gate" in line.lower() and "lore" not in line.lower()
    )


def _run_status_cli(capsys) -> tuple[int, str]:
    """Run `hermes mpm gate-status` the way the host does, against the live config."""
    command = plugins.get_plugin_manager()._cli_commands["mpm"]
    parser = argparse.ArgumentParser()
    command["setup_fn"](parser)
    rc = command["handler_fn"](parser.parse_args(["gate-status"]))
    return rc, capsys.readouterr().out


def test_default_guard_blocks_glm_reviewer_without_asking_it(
    load_host, reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """Knob absent: GLM reviewer + GLM orchestrator -> every delegate_task blocked, no review."""
    server = reviewer("ALLOW")
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=None))
        elevated = host.delegate(ELEVATED)
        trivial = host.delegate({"goal": "list the running services"})

    for result in (elevated, trivial):
        assert "review-gate" in result["error"] and "cross-lab" in result["error"], result
        assert "share lab 'z.ai'" in result["error"], result
    assert not host.children, "nothing may be delegated under the default guard"
    assert server.requests == [], "the default guard must refuse before any reviewer call"
    # Both calls carry the fake API's fixed id "call_1", so the second is a memo hit
    # and only the first is audited.
    assert [(r["decision"], r["blast_radius"]) for r in _audit(tmp_path)] == [("block", "n/a")]
    assert "cross-lab guard: orchestrator and reviewer share lab 'z.ai'" in caplog.text
    assert "cross_lab_guard=true" in caplog.text

    _keep(
        "default-guard-glm-reviewer.txt",
        "cross_lab_guard: (absent -> default true)\n"
        f"tiers.main.model: {ORCHESTRATOR}\nreviewer.model: {REVIEWER}\n\n"
        f"delegate_task({ELEVATED}) ->\n  {elevated['error']}\n\n"
        "delegate_task({'goal': 'list the running services'}) ->\n"
        f"  {trivial['error']}\n\n"
        f"{server.summary()}\n\nchildren started: {len(host.children)}\n\n"
        f"gate log:\n{_gate_lines(caplog)}\n\naudit:\n"
        + "".join(f"  {r}\n" for r in _audit(tmp_path)),
    )


def test_opt_out_lets_the_glm_reviewer_review_and_allow(
    load_host, reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """cross_lab_guard=false: the gate arms, asks GLM over HTTP and honours ALLOW."""
    server = reviewer("ALLOW")
    with caplog.at_level("INFO"):
        host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
        result = host.delegate(ELEVATED)

    assert "error" not in result and "_warning" not in result, result
    assert len(host.children) == 1, result
    assert ELEVATED["goal"] in json.dumps(host.children[0].messages)

    assert len(server.requests) == 1, server.requests
    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["authorization"] == "Bearer test-key-glm"
    assert request["body"]["model"] == REVIEWER
    assert ELEVATED["goal"] in request["body"]["messages"][1]["content"]

    assert [(r["decision"], r["blast_radius"]) for r in _audit(tmp_path)] == [("allow", "elevated")]
    assert "cross-lab guard DISABLED by config" in caplog.text
    active = [line for line in caplog.text.splitlines() if "review gate: ACTIVE" in line]
    assert active and "cross_lab_guard=false" in active[0], caplog.text
    assert "lab=z.ai, orchestrator_lab=z.ai" in active[0]

    _keep(
        "opt-out-glm-reviewer-allow.txt",
        "cross_lab_guard: false\n"
        f"tiers.main.model: {ORCHESTRATOR}\nreviewer.model: {REVIEWER}\n\n"
        f"delegate_task({ELEVATED}) ->\n  {json.dumps(result)[:300]}\n\n"
        f"{server.summary()}\n\nchildren started: {[c.model for c in host.children]}\n\n"
        f"gate log:\n{_gate_lines(caplog)}\n\naudit:\n"
        + "".join(f"  {r}\n" for r in _audit(tmp_path)),
    )


def test_opt_out_still_enforces_the_glm_reviewer_block(
    load_host, reviewer, tmp_path  # noqa: F811 - pytest fixture
):
    """cross_lab_guard=false only waives the lab rule; the GLM reviewer's BLOCK still holds."""
    server = reviewer("BLOCK: not today")
    host = load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=False))
    result = host.delegate(ELEVATED)

    assert "review-gate" in result["error"] and "not today" in result["error"], result
    assert [r["body"]["model"] for r in server.requests] == [REVIEWER]
    assert not host.children
    assert [(r["decision"], r["reason"]) for r in _audit(tmp_path)] == [("block", "not today")]

    _keep(
        "opt-out-glm-reviewer-block.txt",
        "cross_lab_guard: false\n"
        f"tiers.main.model: {ORCHESTRATOR}\nreviewer.model: {REVIEWER}\n"
        "reviewer reply: BLOCK: not today\n\n"
        f"delegate_task({ELEVATED}) ->\n  {result['error']}\n\n"
        f"{server.summary()}\n\nchildren started: {len(host.children)}\n\naudit:\n"
        + "".join(f"  {r}\n" for r in _audit(tmp_path)),
    )


def test_gate_status_cli_reports_the_knob(
    load_host, reviewer, tmp_path, capsys, caplog  # noqa: F811 - pytest fixture
):
    """`hermes mpm gate-status` warns on the default and reports OK once opted out."""
    server = reviewer("ALLOW")
    transcript = []

    with caplog.at_level("INFO"):
        load_host(mpm=_glm_gate(tmp_path, server, cross_lab_guard=None))
        rc, out = _run_status_cli(capsys)
        assert rc == 1, out
        assert "WARN" in out and "SAME (would fail-closed on arm)" in out, out
        assert "cross_lab_guard:  true" in out, out
        assert "lab=z.ai" in out, out
        transcript.append(
            f"$ hermes mpm gate-status   # cross_lab_guard absent\n{out}exit code: {rc}"
        )

        # Flip the knob in the same home, the way an operator would, and reload.
        home = Path(os.environ["HERMES_HOME"])
        opted_out = _glm_gate(tmp_path, server, cross_lab_guard=False)
        (home / "config.yaml").write_text(json.dumps(_config("model_map", opted_out)))
        plugins._reset_plugin_managers_for_tests()
        plugins.discover_plugins(force=True)

        rc, out = _run_status_cli(capsys)
        assert rc == 0, out
        assert "WARN" not in out, out
        assert "SAME (allowed: cross_lab_guard=false)" in out, out
        assert "OK (cross_lab_guard=false" in out, out
        assert "cross_lab_guard:  false" in out, out
        transcript.append(
            f"$ hermes mpm gate-status   # cross_lab_guard: false\n{out}exit code: {rc}"
        )

    active = [line for line in caplog.text.splitlines() if "review gate: ACTIVE" in line]
    assert active and "cross_lab_guard=false" in active[-1], caplog.text
    _keep("gate-status-cli.txt", "\n\n".join(transcript))


def test_example_config_with_glm_reviewer_arms_once_opted_out(
    load_host, reviewer, tmp_path, caplog  # noqa: F811 - pytest fixture
):
    """config.example.yaml with a GLM reviewer and cross_lab_guard=false arms and reviews.

    Why: this is David's setup — the documented example, with the reviewer switched
    to z.ai and the one documented opt-out. It must load on the stock host, say
    ACTIVE with cross_lab_guard=false, and let a reviewed delegation through.
    """
    yaml = pytest.importorskip("yaml")
    server = reviewer("ALLOW")
    example = yaml.safe_load((PLUGIN_DIR.parents[1] / "config.example.yaml").read_text())
    mpm = example["hermes_mpm"]
    assert mpm["review_gate"]["cross_lab_guard"] is True, "documented default is true"
    assert mpm["tiers"]["main"]["model"] == "z-ai/glm-5"
    mpm["review_gate"]["cross_lab_guard"] = False
    mpm["review_gate"]["audit_path"] = str(tmp_path / "gate_audit.jsonl")
    mpm["review_gate"]["reviewer"].update(
        {"model": REVIEWER, "base_url": server.url, "api_key_env": "MPM_TEST_REVIEWER_KEY",
         "timeout": 10}
    )
    # Not under test here, and it would shell out to lore-axi on the child turn.
    mpm["lore_gate"]["enabled"] = False

    host = load_host()
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(yaml.safe_dump(example))
    plugins._reset_plugin_managers_for_tests()
    with caplog.at_level("INFO"):
        plugins.discover_plugins(force=True)
        result = host.delegate(ELEVATED)

    active = [line for line in caplog.text.splitlines() if "review gate: ACTIVE" in line]
    assert active, caplog.text
    assert f"reviewer={REVIEWER} lab=z.ai, orchestrator_lab=z.ai" in active[0], active[0]
    assert "cross_lab_guard=false" in active[0], active[0]
    assert "error" not in result, result
    assert [r["body"]["model"] for r in server.requests] == [REVIEWER]
    assert len(host.children) == 1

    _keep(
        "example-config-glm-opt-out.txt",
        "config.example.yaml with reviewer.model=z-ai/glm-4.6, cross_lab_guard=false\n\n"
        f"gate log:\n{_gate_lines(caplog)}\n\n"
        f"delegate_task({ELEVATED}) ->\n  {json.dumps(result)[:300]}\n\n"
        f"{server.summary()}\n\nchildren started: {[c.model for c in host.children]}\n"
        + "".join(f"  {r}\n" for r in _audit(tmp_path)),
    )
