"""Contract tests: the plugin against a real, installed hermes-agent v1.1.x.

Why: The rest of the suite drives the plugin with hand-written fakes, so it stays
green while the plugin is broken on the host. These tests use the host's own
plugin loader, delegate_task validation and routing, and hook dispatch.
What: Only the model HTTP call is faked. Each test gets a throwaway HERMES_HOME
holding links to this plugin and to the ``advanced-delegation`` plugin, which
provides ``delegation.backend: model_map``.
Test: run with hermes-agent importable; point HERMES_ADVANCED_DELEGATION_DIR at
advanced-delegation if it is not in ``$HERMES_HOME/plugins``. Skipped otherwise.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import run_agent
    from agent import turn_api_call
    from agent.delegation_provider import DelegationProvider  # noqa: F401 - v1.1 marker
    from gateway import session_context
    from hermes_cli import plugins
except ImportError as exc:
    pytest.skip(f"hermes-agent v1.1+ is not importable: {exc}", allow_module_level=True)

_HOST_HOME = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
_ADVANCED = Path(
    os.environ.get("HERMES_ADVANCED_DELEGATION_DIR")
    or _HOST_HOME / "plugins" / "advanced-delegation"
)
if not (_ADVANCED / "model_map.py").is_file():
    pytest.skip(
        f"advanced-delegation plugin not found at {_ADVANCED}; "
        "set HERMES_ADVANCED_DELEGATION_DIR",
        allow_module_level=True,
    )

PLUGIN_DIR = Path(__file__).resolve().parents[1]
PARENT_MODEL = "fake-parent"
# "debugger" is deliberately not configured, although the plugin ships that archetype.
OPTIONS = {"engineer": "fake-eng", "ops": "fake-ops", "think": "fake-think"}
BASE_URL = "http://127.0.0.1:9/v1"


def _config(backend: str | None, mpm: dict, engineer: dict | None = None) -> dict:
    delegation: dict = {"max_concurrent_children": 2}
    if backend:
        delegation["backend"] = backend
        delegation["backends"] = {
            "model_map": {
                "options": [
                    {"name": n, "description": f"{n} work", "base_url": BASE_URL, "model": m}
                    for n, m in OPTIONS.items()
                ]
            }
        }
    if backend and engineer is not None:
        options = delegation["backends"]["model_map"]["options"]
        options[0] = {"name": "engineer", "description": "code", **engineer}
    return {
        "plugins": {
            "enabled": ["advanced-delegation", "hermes_mpm"],
            "entries": {
                "hermes_mpm": {
                    "review_gate": {"enabled": False},
                    "lore_gate": {"enabled": False},
                    **mpm,
                }
            },
        },
        "delegation": delegation,
    }


def _response(content: str | None = None, call: tuple[str, dict] | None = None):
    calls = None
    if call:
        name, args = call
        fn = SimpleNamespace(name=name, arguments=json.dumps(args))
        calls = [SimpleNamespace(id="call_1", type="function", function=fn)]
    message = SimpleNamespace(content=content, tool_calls=calls, reasoning_content=None,
                              reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")
    return SimpleNamespace(choices=[choice], model="fake", usage=None)


class Host:
    """A loaded stock host: run one tool call through a real agent and observe it."""

    def __init__(self, monkeypatch) -> None:
        self.parent_requests: list[list[dict]] = []
        self.children: list[SimpleNamespace] = []
        self._call: tuple[str, dict] | None = None
        host = self

        def fake_api(agent, api_kwargs):
            messages = api_kwargs["messages"]
            if agent.platform == "subagent":
                host.children.append(SimpleNamespace(model=agent.model, messages=messages))
                return _response("child done")
            host.parent_requests.append(messages)
            if host._call and messages[-1]["role"] != "tool":
                call, host._call = host._call, None
                return _response(call=call)
            return _response("ok")

        monkeypatch.setattr(run_agent.AIAgent, "_interruptible_api_call", fake_api)
        monkeypatch.setattr(turn_api_call, "_should_stream", lambda agent: False)
        # Join delegations inside the turn so results are observable when it returns.
        monkeypatch.setattr(session_context, "async_delivery_supported", lambda: False)

    def turn(self, message: str, call: tuple[str, dict] | None = None) -> dict | None:
        """Run one user turn; return the parsed result of the tool call, if any."""
        self._call = call
        self.parent_requests.clear()
        agent = run_agent.AIAgent(
            base_url=BASE_URL, api_key="unused", provider="custom", model=PARENT_MODEL,
            quiet_mode=True, enabled_toolsets=["delegation", "hermes-mpm"], platform="cli",
            skip_memory=True, skip_context_files=True,
        )
        agent.run_conversation(message)
        if call is None:
            return None
        results = [m for m in self.parent_requests[-1] if m["role"] == "tool"]
        assert results, "the tool call produced no result"
        return json.JSONDecoder().raw_decode(results[-1]["content"])[0]

    def delegate(self, args: dict) -> dict:
        return self.turn("run it", ("delegate_task", args))

    def orchestrate(self, *subtasks: tuple[str, str]) -> dict:
        args = {"goal": "g", "subtasks": [{"profile": p, "goal": g} for p, g in subtasks]}
        return self.turn("run it", ("hermes_mpm_orchestrate", args))


@pytest.fixture
def load_host(tmp_path, monkeypatch):
    """Factory: build a throwaway HERMES_HOME and load both plugins the stock way."""

    def load(backend: str | None = "model_map", mpm: dict | None = None,
             engineer: dict | None = None) -> Host:
        home = tmp_path / "home"
        (home / "plugins").mkdir(parents=True)
        (home / "plugins" / "advanced-delegation").symlink_to(_ADVANCED)
        (home / "plugins" / "hermes_mpm").symlink_to(PLUGIN_DIR)
        # JSON is valid YAML, so no yaml dependency in the test itself.
        (home / "config.yaml").write_text(json.dumps(_config(backend, mpm or {}, engineer)))
        monkeypatch.setenv("HERMES_HOME", str(home))
        plugins._reset_plugin_managers_for_tests()
        plugins.discover_plugins(force=True)
        return Host(monkeypatch)

    yield load
    plugins._reset_plugin_managers_for_tests()


def _loaded(name: str) -> dict:
    return next(p for p in plugins.get_plugin_manager().list_plugins() if p["name"] == name)


def _text(messages: list[dict]) -> str:
    return "\n".join(str(m.get("content")) for m in messages)


def _clean_run(host: Host, result: dict, models: list[str]) -> None:
    assert "error" not in result, result
    assert "_warning" not in result, result["_warning"]
    assert sorted(c.model for c in host.children) == sorted(models)


# ── loading and registration ────────────────────────────────────────────────


def test_plugin_loads_without_error(load_host):
    load_host()
    entry = _loaded("hermes_mpm")
    assert entry["enabled"] and not entry["error"], entry


@pytest.mark.parametrize("name", ["weather", "time", "diskfree", "svcstatus"])
def test_slash_command_is_registered(load_host, name):
    load_host()
    assert plugins.get_plugin_command_handler(name) is not None


def test_time_and_weather_commands_answer(load_host, monkeypatch):
    load_host()
    assert ":" in plugins.get_plugin_command_handler("time")("")
    weather = plugins.get_plugin_command_handler("weather")
    package = weather.__module__.rsplit(".", 1)[0]
    core = importlib.import_module(f"{package}.weather_core")
    monkeypatch.setattr(core, "answer_weather", lambda **kw: "Chicago: clear.")
    assert weather("Chicago") == "Chicago: clear."


# ── pre_llm_call ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "message", ["what time is it", "please implement the retry helper for the nightly job"]
)
def test_pre_llm_call_returns_only_what_stock_honours(load_host, message):
    load_host(mpm={"follow_default_model": False})
    results = plugins.invoke_hook(
        "pre_llm_call", user_message=message, platform="cli", model=PARENT_MODEL,
        session_id="s", conversation_history=[], is_first_turn=True,
    )
    for result in results:
        assert set(result) <= {"context"}, f"stock ignores {set(result) - {'context'}}"
    context = "\n".join(r["context"] for r in results)
    assert "[AXI TOOLS" in context
    # The orchestrator hint is withheld from very short messages.
    assert ("[MPM] You are an orchestrator" in context) == (len(message.split()) > 6)


def test_parent_hint_is_true_for_stock_delegate_task(load_host):
    host = load_host()
    host.turn("please look into the failing nightly build for me today")
    sent = _text(host.parent_requests[0])
    assert "[MPM] You are an orchestrator" in sent
    assert "`option`" in sent
    assert "set `profile`" not in sent
    assert "system_prompt replaces" not in sent


def test_child_turn_gets_leaf_hint_only(load_host):
    host = load_host()
    host.delegate({"tasks": [{"goal": "report the current state of the build"}]})
    sent = _text(host.children[0].messages)
    assert "PARALLEL tool calls" in sent
    assert "You are an orchestrator" not in sent
    assert "[AXI TOOLS" not in sent


# ── delegate_task injector ──────────────────────────────────────────────────


def test_single_goal_call_is_routed_to_inferred_option(load_host):
    host = load_host()
    result = host.delegate({"goal": "implement the retry helper", "context": "see utils"})
    _clean_run(host, result, ["fake-eng"])
    assert "see utils" in _text(host.children[0].messages)


def test_task_list_call_is_routed_to_inferred_option(load_host):
    host = load_host()
    result = host.delegate({"tasks": [{"goal": "restart the service on the cluster"}]})
    _clean_run(host, result, ["fake-ops"])


@pytest.mark.parametrize(
    "args",
    [
        {"goal": "please debug this traceback for me"},
        {"tasks": [{"goal": "please debug this traceback for me"}]},
    ],
    ids=["single-goal", "task-list"],
)
def test_unconfigured_option_is_never_injected(load_host, args):
    host = load_host()
    _clean_run(host, host.delegate(args), [PARENT_MODEL])


@pytest.mark.parametrize(
    "args",
    [
        {"goal": "implement the retry helper"},
        {"tasks": [{"goal": "implement the retry helper"}]},
    ],
    ids=["single-goal", "task-list"],
)
def test_nothing_injected_without_model_map(load_host, args):
    host = load_host(backend=None)
    _clean_run(host, host.delegate(args), [PARENT_MODEL])


def test_explicit_top_level_option_is_honoured(load_host):
    host = load_host()
    result = host.delegate({"goal": "implement the retry helper", "option": "think"})
    _clean_run(host, result, ["fake-think"])


def test_goal_the_task_list_form_would_refuse_is_left_alone(load_host):
    host = load_host()
    result = host.delegate({"goal": "implement the <feature name> helper"})
    assert "error" not in result, result
    assert [c.model for c in host.children] == [PARENT_MODEL]


def test_control_action_is_not_rewritten(load_host):
    host = load_host()
    seen = _args_seen_by_hooks()
    args = {"action": "list", "goal": "implement the retry helper"}
    result = host.delegate(args)
    assert "error" not in result, result
    assert seen == [args]
    assert not host.children


def test_rewrite_keeps_the_other_top_level_fields(load_host):
    host = load_host()
    seen = _args_seen_by_hooks()
    other = {"images": ["https://example.invalid/a.png"], "output_schema": {"type": "object"},
             "max_iterations": 3, "fail_fast": True}
    host.delegate({"goal": "implement the retry helper", **other})
    assert seen[0] == {**other, "tasks": [{"goal": "implement the retry helper",
                                           "option": "engineer"}]}


def test_pre_tool_call_sees_injected_args(load_host):
    host = load_host()
    seen: list[dict] = []
    plugins.get_plugin_manager()._hooks.setdefault("pre_tool_call", []).append(
        lambda **kw: seen.append(kw["args"])
    )
    host.delegate({"goal": "implement the retry helper"})
    assert seen[0]["tasks"][0]["option"] == "engineer"


# ── hermes_mpm_orchestrate ──────────────────────────────────────────────────


def test_orchestrate_fans_out_on_configured_options(load_host):
    host = load_host()
    result = host.orchestrate(("engineer", "write the retry helper"),
                              ("think", "weigh the two retry designs"))
    _clean_run(host, result, ["fake-eng", "fake-think"])


def test_orchestrate_names_the_missing_option(load_host):
    """Stock's own schema check refuses the call before the handler runs."""
    host = load_host()
    result = host.orchestrate(("debugger", "find why the build fails"))
    assert "debugger" in result["error"]
    assert all(name in result["error"] for name in OPTIONS)
    assert not host.children


def test_orchestrate_handler_also_checks_configured_options(load_host):
    """The handler's own check, for callers that skip schema validation."""
    load_host()
    from tools.registry import registry

    handler = registry.get_entry("hermes_mpm_orchestrate").handler
    subtask = {"profile": "debugger", "goal": "find why the build fails"}
    error = json.loads(handler({"goal": "g", "subtasks": [subtask]}))["error"]
    assert error.startswith("subtasks[0]") and "debugger" in error
    assert all(name in error for name in OPTIONS)


def test_orchestrate_explains_missing_model_map(load_host):
    host = load_host(backend=None)
    result = host.orchestrate(("engineer", "write the retry helper"))
    assert "model_map" in result["error"]
    assert not host.children


def test_orchestrate_schema_offers_the_configured_options(load_host):
    host = load_host()
    host.turn("hi")
    from tools.registry import registry

    schema = registry.get_entry("hermes_mpm_orchestrate").schema
    items = schema["parameters"]["properties"]["subtasks"]["items"]
    assert items["properties"]["profile"]["enum"] == list(OPTIONS)


# ── observers and config ────────────────────────────────────────────────────


def test_child_run_is_recorded_start_to_stop(load_host):
    host = load_host()
    host.delegate({"tasks": [{"goal": "report the current state of the build"}]})
    with sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "mpm_runs.db") as db:
        rows = db.execute("SELECT status, ended_at FROM runs").fetchall()
        batches = db.execute("SELECT tool_call_count FROM turn_batches").fetchall()
    assert rows and rows[0][1], rows
    assert batches and batches[0][0] == 1, batches


def test_model_swap_config_is_reported_as_unsupported(load_host, caplog):
    load_host(mpm={"follow_default_model": False})
    assert "follow_default_model" in caplog.text


# ── remaining registrations ─────────────────────────────────────────────────


def _gated(monkeypatch, host_factory, reply: str):
    """Load with the review gate armed and its reviewer HTTP call faked."""
    host = host_factory(
        mpm={"review_gate": {"enabled": True}, "tiers": {"main": {"model": "z-ai/glm"}}}
    )
    prompts: list = []
    adapter = importlib.import_module("hermes_plugins.hermes_mpm.gate.adapter")

    def fake_reviewer(prompt, config):
        prompts.append(prompt)
        return reply

    monkeypatch.setattr(adapter, "call_reviewer", fake_reviewer)
    return host, prompts


def test_review_gate_blocks_delegate_task_and_reviews_once(load_host, monkeypatch):
    host, prompts = _gated(monkeypatch, load_host, "BLOCK not today")
    result = host.delegate({"goal": "delete the production database"})
    assert "review-gate" in result["error"] and "not today" in result["error"]
    assert len(prompts) == 1
    assert not host.children


def test_cli_command_and_skill_are_registered(load_host, capsys):
    load_host()
    manager = plugins.get_plugin_manager()
    command = manager._cli_commands["mpm"]
    parser = argparse.ArgumentParser()
    command["setup_fn"](parser)
    command["handler_fn"](parser.parse_args(["list-profiles"]))
    assert "engineer" in capsys.readouterr().out
    assert manager.find_plugin_skill("hermes_mpm:pm_orchestrator").is_file()


def test_pipeline_tools_answer_through_the_registry(load_host):
    load_host()
    from tools.registry import registry

    started = registry.dispatch(
        "pipeline_init",
        {"task_id": "t1", "description": "d", "change_layer": "config"},
        task_id="x",
    )
    status = registry.dispatch("pipeline_status", {"task_id": "t1"}, task_id="x")
    assert "error" not in json.loads(started), started
    assert "t1" in status


def test_dashboard_api_imports(load_host):
    load_host()
    api = importlib.import_module("hermes_plugins.hermes_mpm.dashboard.plugin_api")
    assert api.router.routes


def test_background_child_run_is_also_closed(load_host, monkeypatch):
    host = load_host()
    monkeypatch.setattr(session_context, "async_delivery_supported", lambda: True)
    result = host.delegate({"tasks": [{"goal": "report the current state of the build"}]})
    assert result["status"] == "dispatched", result
    deadline = time.monotonic() + 30
    rows: list = []
    while time.monotonic() < deadline and not (rows and rows[0][0]):
        time.sleep(0.2)
        with sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "mpm_runs.db") as db:
            rows = db.execute("SELECT ended_at FROM runs").fetchall()
    assert rows and rows[0][0], rows


def test_example_config_arms_the_gate_and_offers_its_options(load_host, monkeypatch, caplog):
    yaml = pytest.importorskip("yaml")
    example = PLUGIN_DIR.parents[1] / "config.example.yaml"
    config = yaml.safe_load(example.read_text())
    host = load_host()
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(json.dumps(config))
    plugins._reset_plugin_managers_for_tests()
    with caplog.at_level("INFO"):
        plugins.discover_plugins(force=True)
    assert "review gate: ACTIVE" in caplog.text
    stock = importlib.import_module("hermes_plugins.hermes_mpm.stock")
    expected = [o["name"] for o in config["delegation"]["backends"]["model_map"]["options"]]
    assert stock.configured_options() == expected
    assert not host.children


@pytest.mark.parametrize(
    ("name", "args", "payload", "expected"),
    [
        ("diskfree", "", {"filesystems": [{"mount": "/", "total_gb": 10, "used_gb": 4}]},
         "6.0 GB free of 10.0 GB"),
        ("svcstatus", "gateway", {"active": "active", "sub_state": "running"}, "running"),
    ],
)
def test_cluster_commands_render_the_reply(load_host, monkeypatch, name, args, payload, expected):
    load_host()
    handler = plugins.get_plugin_command_handler(name)
    package = handler.__module__.rsplit(".", 1)[0]
    client = importlib.import_module(f"{package}.cluster_ops_client")
    monkeypatch.setattr(client, "call_tool", lambda tool, arguments: payload)
    assert expected in handler(args)


# ── options stock cannot run ────────────────────────────────────────────────

# The parent session has no "web" toolset, and no OpenRouter key is set.
UNRUNNABLE = {
    "toolsets-the-parent-lacks": {"base_url": BASE_URL, "model": "fake-eng", "toolsets": ["web"]},
    "provider-without-a-key": {"provider": "openrouter", "model": "some/model"},
}


@pytest.mark.parametrize("engineer", UNRUNNABLE.values(), ids=UNRUNNABLE)
@pytest.mark.parametrize(
    "args",
    [
        {"goal": "implement the retry helper"},
        {"tasks": [{"goal": "implement the retry helper"}]},
        {"goal": "implement the retry helper", "option": "engineer"},
    ],
    ids=["single-goal", "task-list", "explicit-top-level"],
)
def test_option_stock_cannot_run_is_not_injected(load_host, monkeypatch, caplog, engineer, args):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    host = load_host(engineer=engineer)
    result = host.delegate(args)
    assert "error" not in result, result
    assert [c.model for c in host.children] == [PARENT_MODEL]
    warnings = [r.getMessage() for r in caplog.records
                if r.levelname == "WARNING" and r.name == "hermes_mpm"]
    assert len(warnings) == 1 and "'engineer'" in warnings[0], warnings


# ── the reviewer sees what the child gets ───────────────────────────────────

IMAGE_URL = "https://example.invalid/schema-diagram.png"
SCHEMA = {"type": "object", "properties": {"dropped_tables": {"type": "integer"}}}


@pytest.mark.parametrize(
    "args",
    [
        {"goal": "implement a script to delete the production database"},
        {"tasks": [{"goal": "implement a script to delete the production database"}]},
    ],
    ids=["single-goal", "task-list"],
)
def test_reviewer_sees_top_level_fields(load_host, monkeypatch, args):
    host, prompts = _gated(monkeypatch, load_host, "BLOCK no")
    host.delegate({**args, "images": [IMAGE_URL], "output_schema": SCHEMA})
    assert len(prompts) == 1
    assert IMAGE_URL in prompts[0] and "dropped_tables" in prompts[0], prompts[0]
    assert not host.children


def test_reviewer_blocks_a_list_form_call(load_host, monkeypatch):
    host, prompts = _gated(monkeypatch, load_host, "BLOCK not today")
    result = host.delegate({"tasks": [{"goal": "delete the production database"}]})
    assert "not today" in result["error"], result
    assert "delete the production database" in prompts[0]
    assert not host.children


@pytest.mark.parametrize(
    "args",
    [
        {"goal": "implement the retry helper", "option": "bogus"},
        {"tasks": [{"goal": "implement the retry helper"}], "option": "bogus"},
        {"goal": "implement the retry helper", "profile": "engineer"},
    ],
    ids=["single-goal", "task-list", "profile"],
)
def test_caller_choice_is_never_replaced_by_a_guess(load_host, args):
    host = load_host()
    seen = _args_seen_by_hooks()
    host.delegate(args)
    assert seen == [args]
    assert [c.model for c in host.children] == [PARENT_MODEL]


def _args_seen_by_hooks() -> list[dict]:
    """Collect the delegate_task args as they are after the middleware ran."""
    seen: list[dict] = []
    plugins.get_plugin_manager()._hooks.setdefault("pre_tool_call", []).append(
        lambda **kw: seen.append(kw["args"])
    )
    return seen


# ── orchestrate duplicate suppression ───────────────────────────────────────


def test_refused_orchestrate_call_can_be_retried_at_once(load_host):
    host = load_host(engineer=UNRUNNABLE["toolsets-the-parent-lacks"])
    first = host.orchestrate(("engineer", "write the retry helper"))
    second = host.orchestrate(("engineer", "write the retry helper"))
    assert "none of this route's toolsets" in first["error"], first
    assert second == first


def test_repeated_orchestrate_call_is_still_suppressed(load_host):
    host = load_host()
    host.orchestrate(("engineer", "write the retry helper"))
    second = host.orchestrate(("engineer", "write the retry helper"))
    assert second["status"] == "duplicate_suppressed", second
    assert len(host.children) == 1
