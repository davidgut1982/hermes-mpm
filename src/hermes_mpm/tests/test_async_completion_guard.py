"""Tests for the async-completion re-entry guards (FIX 1 + FIX 2).

Why: When the engine re-injects a background delegation result as a user turn
prefixed with _ASYNC_MARKER_PREFIX, two hooks were still firing and pushing the
PM to re-dispatch the same hermes_mpm_orchestrate call — causing duplicate
calendar events and other side effects. This module pins the new guard behaviour.

FIX 1: hint_hook and axi_hook both return None on async-completion turns.
FIX 2: handle() suppresses a second identical dispatch within _DEDUP_TTL_SECONDS.

Test: ``pytest src/hermes_mpm/tests/test_async_completion_guard.py``.
"""

from __future__ import annotations

import json
import time
from unittest.mock import patch

import pytest

import hermes_mpm
from hermes_mpm import orchestrator, profiles, stock
from hermes_mpm.gate import adapter as gate_adapter
from hermes_mpm.gate.verdict import Verdict


# ── FIX 1: hint_hook async-completion guard ──────────────────────────────────


@pytest.fixture(autouse=True)
def every_archetype_configured(monkeypatch):
    """Stand in for the host; the host-backed check is in test_contract_stock.py."""
    monkeypatch.setattr(stock, "configured_options", profiles.list_archetypes)


@pytest.fixture(autouse=True)
def _reset_dedup_and_gate():
    """Why: Dedup dict and gate state must be clean per-test to avoid ordering
    sensitivity. Also clears the captured agent.
    What: Clears _RECENT_DISPATCHES, active gate adapter, and captured agent
    before and after each test.
    Test: implicit — every test in this module starts from a known-clean state.
    """
    orchestrator._RECENT_DISPATCHES.clear()
    gate_adapter.set_active_adapter(None)
    orchestrator.clear_agent()
    yield
    orchestrator._RECENT_DISPATCHES.clear()
    gate_adapter.set_active_adapter(None)
    orchestrator.clear_agent()


def _async_msg(suffix: str = " — some task results here") -> str:
    """Build a synthetic async-completion message starting with the marker prefix."""
    return hermes_mpm._ASYNC_MARKER_PREFIX + suffix


class _RecordingCtx:
    """Minimal ctx that records dispatch_tool calls."""

    def __init__(self, result: str = '{"results": []}'):
        self.calls: list = []
        self._result = result

    def dispatch_tool(self, tool_name: str, args: dict, **kwargs) -> str:
        self.calls.append((tool_name, args, kwargs))
        return self._result


# ── hint_hook ────────────────────────────────────────────────────────────────


def test_hint_hook_returns_none_on_async_completion_turn():
    """Why: FIX 1 — injecting _DECOMPOSE_HINT on async-completion re-entry caused
    duplicate delegations. The hook must return None for these turns.
    What: hook(user_message=<async-marker>) returns None regardless of platform.
    Test: this test.
    """
    hook = hermes_mpm._make_decompose_hint_hook()
    result = hook(platform="cli", user_message=_async_msg())
    assert result is None, (
        f"hint_hook must return None on async-completion turn; got {result!r}"
    )


def test_hint_hook_returns_none_on_async_completion_with_leading_whitespace():
    """Why: Messages may have leading whitespace; lstrip() ensures the guard fires.
    What: hook(user_message='  [ASYNC DELEGATION COMPLETE...') returns None.
    Test: this test.
    """
    hook = hermes_mpm._make_decompose_hint_hook()
    msg = "  \n" + _async_msg()
    assert hook(platform="cli", user_message=msg) is None


def test_hint_hook_still_returns_hint_for_normal_long_message():
    """Why: FIX 1 must not suppress hint on ordinary multi-word turns.
    What: hook(user_message=<normal long message>) returns _DECOMPOSE_HINT.
    Test: this test.
    """
    hook = hermes_mpm._make_decompose_hint_hook()
    out = hook(
        platform="cli",
        user_message="please research the latest changes in the hermes codebase and summarize",
    )
    assert out is not None
    assert out["context"] == hermes_mpm._DECOMPOSE_HINT


# ── axi_hook ─────────────────────────────────────────────────────────────────


def test_axi_hook_returns_none_on_async_completion_turn():
    """Why: FIX 1 — injecting the AXI cheatsheet on completion turns adds noise
    and can nudge re-dispatch of the just-completed delegation.
    What: axi_hook(user_message=<async-marker>) returns None.
    Test: this test.
    """
    hook = hermes_mpm._make_axi_cheatsheet_hook()
    result = hook(platform="cli", user_message=_async_msg())
    assert result is None, (
        f"axi_hook must return None on async-completion turn; got {result!r}"
    )


def test_axi_hook_still_returns_cheatsheet_for_normal_turn():
    """Why: FIX 1 must not suppress cheatsheet on ordinary PM turns.
    What: axi_hook(platform='cli', user_message=<normal>) returns the sheet.
    Test: this test.
    """
    hook = hermes_mpm._make_axi_cheatsheet_hook()
    out = hook(platform="cli", user_message="check the calendar for tomorrow")
    assert out is not None
    assert out["context"] == hermes_mpm._AXI_CHEATSHEET


# ── FIX 2: orchestrate dedup ─────────────────────────────────────────────────


_VALID_ARGS = {
    "goal": "schedule a meeting with alice",
    "subtasks": [
        {"profile": "ops", "goal": "check alice calendar availability"},
        {"profile": "engineer", "goal": "draft the invite body"},
    ],
}

_DIFFERENT_ARGS = {
    "goal": "research python packaging",
    "subtasks": [
        {"profile": "kb", "goal": "search kb for packaging"},
    ],
}


def test_second_identical_dispatch_is_suppressed():
    """Why: FIX 2 — duplicate calendar events caused by re-dispatch of the same
    goal within the TTL window.
    What: Two handle() calls with identical args → second returns
    status='duplicate_suppressed'; dispatch was called exactly once.
    Test: this test (dispatch is mocked; assert calls == 1).
    """
    ctx = _RecordingCtx(result='{"results": ["event_created"]}')
    orchestrator.set_ctx(ctx)

    first = json.loads(orchestrator.handle(_VALID_ARGS))
    second = json.loads(orchestrator.handle(_VALID_ARGS))

    # First call dispatched normally.
    assert "error" not in first, f"first call should succeed; got {first!r}"
    assert len(ctx.calls) == 1, "dispatch must fire exactly once"

    # Second call was suppressed.
    assert second.get("status") == "duplicate_suppressed", (
        f"expected duplicate_suppressed; got {second!r}"
    )
    assert "note" in second, "suppression result must carry a 'note' nudging the PM"
    assert len(ctx.calls) == 1, "dispatch must NOT fire a second time"


def test_different_goal_dispatches_normally():
    """Why: FIX 2 must not block fan-outs for genuinely different goals.
    What: handle() with a different goal after the first succeeds dispatches normally.
    Test: two distinct goals → two dispatch calls.
    """
    ctx = _RecordingCtx(result='{"results": ["ok"]}')
    orchestrator.set_ctx(ctx)

    orchestrator.handle(_VALID_ARGS)
    orchestrator.handle(_DIFFERENT_ARGS)

    assert len(ctx.calls) == 2, (
        f"different goals must each dispatch; got {len(ctx.calls)} call(s)"
    )


def test_dispatch_key_is_stable_and_deterministic():
    """Why: The dedup key must be identical for equivalent args regardless of
    dict ordering, and different for different payloads.
    What: Two calls with same goal+subtasks (one with subtasks re-ordered) produce
    the same key; a call with a different goal produces a different key.
    Test: this test — no mocking needed, just calls _dispatch_key directly.
    """
    args_a = {
        "goal": "Test Goal",
        "subtasks": [
            {"profile": "ops", "goal": "subtask one"},
            {"profile": "engineer", "goal": "subtask two"},
        ],
    }
    args_b = {
        "goal": "Test Goal",
        "subtasks": [
            {"profile": "engineer", "goal": "subtask two"},  # reversed order
            {"profile": "ops", "goal": "subtask one"},
        ],
    }
    args_c = {
        "goal": "Completely different goal",
        "subtasks": [{"profile": "ops", "goal": "subtask one"}],
    }

    key_a = orchestrator._dispatch_key(args_a)
    key_b = orchestrator._dispatch_key(args_b)
    key_c = orchestrator._dispatch_key(args_c)

    assert key_a == key_b, "key must be stable regardless of subtask list order"
    assert key_a != key_c, "different goals must produce different keys"
