"""pipeline_recover — B2: `skip` must not bypass the no-mistakes hard gate.

Why: handle_recover(strategy="skip") used to mark the failed phase as skipped and
advance with no gate check. For a CODE-layer change that is a silent bypass of the
qa hard gate. Now: skip at `qa` for a code-layer pipeline invokes the gate; if it
passes the phase is marked *done* (verified), otherwise the call is refused.
Earlier phases and non-code layers keep the old behaviour (guidance only).

All no-mistakes calls are mocked — zero real invocations.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from hermes_mpm.pipeline import _pipelines, _pipelines_lock, handle_init, handle_recover


@pytest.fixture(autouse=True)
def _reset_pipelines():
    with _pipelines_lock:
        _pipelines.clear()
    yield
    with _pipelines_lock:
        _pipelines.clear()


def _at_phase(task_id: str, phase: str) -> None:
    _pipelines[task_id]["current_phase"] = phase
    _pipelines[task_id]["phases"][phase]["status"] = "active"


def _gate(passed: bool) -> dict:
    return {
        "passed": passed,
        "outcome": "passed" if passed else "failed",
        "run_id": "01TEST",
        "details": "gate says " + ("pass" if passed else "fail"),
        "steps": {"review": "completed", "test": "completed" if passed else "failed"},
    }


class TestRecoverSkipGuard:
    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(False))
    def test_skip_qa_refused_for_code_layer_when_gate_fails(self, mock_gate):
        """B2: the bypass is closed — phase stays at qa, nothing is skipped, bypassed=False."""
        handle_init(
            {
                "task_id": "t-code",
                "description": "code change",
                "change_layer": "code",
                "repo_path": "/tmp/repo",
            }
        )
        _at_phase("t-code", "qa")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is False
        assert out["bypassed"] is False
        assert "Cannot skip 'qa'" in out["error"] and "retry" in out["error"]
        assert out["hard_gate"]["passed"] is False
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(True))
    def test_skip_qa_with_passing_gate_marks_phase_done_not_skipped(self, mock_gate):
        """When the gate passes for this HEAD, qa becomes done (verified) with gate evidence."""
        handle_init(
            {
                "task_id": "t-code",
                "description": "code change",
                "change_layer": "code",
                "repo_path": "/tmp/repo",
            }
        )
        _at_phase("t-code", "qa")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and out["hard_gate"]["passed"] is True
        assert "done (not skipped)" in out["message"]
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert qa["status"] == "done"
        assert any(e.get("hard_gate") and e["status"] == "pass" for e in qa["evidence"])
        assert _pipelines["t-code"]["current_phase"] == "documentation"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_earlier_phase_for_code_layer_does_not_invoke_gate(self, mock_gate):
        """Phases before qa are guidance: skipping them never touches the hard gate."""
        handle_init(
            {
                "task_id": "t-code",
                "description": "code change",
                "change_layer": "code",
                "repo_path": "/tmp/repo",
            }
        )
        _at_phase("t-code", "code-critic")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and "Skipped phase 'code-critic'" in out["message"]
        mock_gate.assert_not_called()
        assert _pipelines["t-code"]["phases"]["code-critic"]["status"] == "skipped"
        assert _pipelines["t-code"]["current_phase"] == "qa"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_qa_allowed_for_config_layer(self, mock_gate):
        """Non-code layers have no hard gate; skip keeps the old behaviour."""
        handle_init({"task_id": "t-cfg", "description": "config", "change_layer": "config"})
        _at_phase("t-cfg", "qa")

        out = json.loads(handle_recover({"task_id": "t-cfg", "strategy": "skip"}))

        assert out["success"] is True and "Skipped phase 'qa'" in out["message"]
        mock_gate.assert_not_called()
        assert _pipelines["t-cfg"]["phases"]["qa"]["status"] == "skipped"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=None)
    def test_skip_qa_code_layer_without_repo_falls_through_to_skip(self, mock_gate):
        """No repo_path -> gate returns None (not invoked for real) -> plain skip, as before."""
        handle_init(
            {"task_id": "t-norepo", "description": "code, no repo", "change_layer": "code"}
        )
        _at_phase("t-norepo", "qa")

        out = json.loads(handle_recover({"task_id": "t-norepo", "strategy": "skip"}))

        assert out["success"] is True
        assert _pipelines["t-norepo"]["phases"]["qa"]["status"] == "skipped"

    def test_retry_and_escalate_unchanged(self):
        """retry clears evidence; escalate blocks — neither consults the gate."""
        handle_init(
            {
                "task_id": "t-r",
                "description": "code",
                "change_layer": "code",
                "repo_path": "/tmp/repo",
            }
        )
        _at_phase("t-r", "qa")
        _pipelines["t-r"]["phases"]["qa"]["evidence"].append({"status": "fail"})

        out = json.loads(handle_recover({"task_id": "t-r", "strategy": "retry"}))
        assert out["success"] is True and _pipelines["t-r"]["phases"]["qa"]["evidence"] == []

        out = json.loads(handle_recover({"task_id": "t-r", "strategy": "escalate"}))
        assert out["success"] is True and _pipelines["t-r"]["status"] == "blocked"
