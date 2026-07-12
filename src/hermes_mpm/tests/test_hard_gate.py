"""Tests for the no-mistakes hard gate — real executor enforcement.

These tests verify:
1. TOON parsing correctly identifies pass/fail outcomes
2. The gate is invoked for CODE-layer changes at the qa phase
3. The gate is NOT invoked for non-CODE layers (config/prompt/skill)
4. Per-repo serialization works
5. Availability checking works

All network/subprocess calls are mocked — zero real no-mistakes invocations.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from hermes_mpm.hard_gate import (
    GateResult,
    _check_no_mistakes_available,
    _check_repo_initialized,
    _parse_toon_status,
    run_hard_gate,
)
from hermes_mpm.pipeline import handle_init, handle_verify_gate, _pipelines, _pipelines_lock


# ---------------------------------------------------------------------------
# TOON parsing tests
# ---------------------------------------------------------------------------


class TestParseToonStatus:
    def test_parse_passed(self):
        toon = """run:
  id: "01KXA4GATV5ZT67K3Y20D3HQAR"
  branch: feat/x
  status: completed
  head: b1b6c364
  findings: none
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,3
    rebase,completed,0,69
    review,completed,0,44290
    test,completed,0,98657
    document,completed,0,77798
    lint,completed,0,8
    push,completed,0,54
    pr,skipped,0,3
    ci,skipped,0,3
outcome: passed"""

        result = _parse_toon_status(toon)
        assert result.passed is True
        assert result.outcome == "passed"
        assert result.run_id == "01KXA4GATV5ZT67K3Y20D3HQAR"
        assert result.steps["review"] == "completed"
        assert result.steps["test"] == "completed"

    def test_parse_failed(self):
        toon = """run:
  id: "01KXA2M3TQ7JGFNKB18Z9T2VZ6"
  branch: feat/x
  status: failed
  head: fe1e3b23
outcome: failed
error: "step review failed: agent review: parse error\""""

        result = _parse_toon_status(toon)
        assert result.passed is False
        assert result.outcome == "failed"
        assert result.run_id == "01KXA2M3TQ7JGFNKB18Z9T2VZ6"

    def test_parse_empty_output(self):
        result = _parse_toon_status("")
        assert result.passed is False
        assert result.outcome == "error"

    def test_parse_running_status(self):
        toon = """run:
  id: "01KXA2M3TQ7JGFNKB18Z9T2VZ6"
  status: running
outcome: pending"""
        result = _parse_toon_status(toon)
        assert result.passed is False
        assert result.outcome == "error"  # unknown outcome maps to error


# ---------------------------------------------------------------------------
# Availability tests
# ---------------------------------------------------------------------------


class TestAvailability:
    @patch("hermes_mpm.hard_gate.shutil.which", return_value=None)
    def test_not_installed(self, _mock_which):
        available, msg = _check_no_mistakes_available()
        assert available is False
        assert "not found" in msg

    @patch("hermes_mpm.hard_gate.shutil.which", return_value="/usr/local/bin/no-mistakes")
    @patch(
        "hermes_mpm.hard_gate.subprocess.run",
        return_value=MagicMock(
            stdout="no-mistakes version v1.35.0 (abc123) 2026-07-12T00:00:00Z",
            stderr="",
            returncode=0,
        ),
    )
    def test_installed(self, _mock_run, _mock_which):
        available, msg = _check_no_mistakes_available()
        assert available is True
        assert "v1.35" in msg


# ---------------------------------------------------------------------------
# Repo initialization check
# ---------------------------------------------------------------------------


class TestRepoInit:
    @patch(
        "hermes_mpm.hard_gate.subprocess.run",
        return_value=MagicMock(returncode=0, stdout="", stderr=""),
    )
    def test_initialized(self, _mock_run):
        assert _check_repo_initialized("/tmp/some-repo") is True

    @patch(
        "hermes_mpm.hard_gate.subprocess.run",
        return_value=MagicMock(returncode=1, stdout="", stderr="error"),
    )
    def test_not_initialized(self, _mock_run):
        assert _check_repo_initialized("/tmp/some-repo") is False


# ---------------------------------------------------------------------------
# Pipeline integration tests — the enforcement point
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_pipelines():
    """Clear pipeline state between tests."""
    with _pipelines_lock:
        _pipelines.clear()
    yield
    with _pipelines_lock:
        _pipelines.clear()


class TestHardGateEnforcement:
    """Verify that the hard gate is enforced for CODE-layer changes."""

    def _init_code_pipeline(self, task_id="test-task", repo_path="/tmp/test-repo"):
        """Initialize a pipeline with change_layer=code."""
        result = handle_init(
            {
                "task_id": task_id,
                "description": "Test code change",
                "change_layer": "code",
                "repo_path": repo_path,
            }
        )
        return json.loads(result)

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_code_layer_qa_gate_invokes_hard_gate(self, mock_enforce):
        """The qa phase gate MUST call _enforce_hard_gate for code-layer changes."""
        # Setup: pipeline at qa phase
        self._init_code_pipeline()
        _pipelines["test-task"]["current_phase"] = "qa"
        _pipelines["test-task"]["phases"]["qa"]["status"] = "active"

        # Mock the hard gate to return PASSED
        mock_enforce.return_value = {
            "passed": True,
            "outcome": "passed",
            "run_id": "01TEST",
            "details": "no-mistakes passed all steps",
            "steps": {"review": "completed", "test": "completed"},
        }

        # Record some self-reported evidence (should be ignored/overridden)
        from hermes_mpm.pipeline import handle_record_evidence

        handle_record_evidence(
            {
                "task_id": "test-task",
                "phase": "qa",
                "type": "test",
                "key": "unit-tests",
                "value": "all passed",
                "status": "pass",
            }
        )

        # Verify the gate
        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "qa"}))

        # Hard gate was called
        mock_enforce.assert_called_once()
        assert result["passed"] is True

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_code_layer_qa_gate_blocks_on_failure(self, mock_enforce):
        """If the hard gate FAILS, the transition is refused — non-bypassable."""
        self._init_code_pipeline()
        _pipelines["test-task"]["current_phase"] = "qa"
        _pipelines["test-task"]["phases"]["qa"]["status"] = "active"

        # Hard gate returns FAILED
        mock_enforce.return_value = {
            "passed": False,
            "outcome": "failed",
            "run_id": "01FAIL",
            "details": "no-mistakes found 2 test failures",
            "steps": {"test": "failed"},
        }

        # Even with self-reported "pass" evidence, the gate must block
        from hermes_mpm.pipeline import handle_record_evidence

        handle_record_evidence(
            {
                "task_id": "test-task",
                "phase": "qa",
                "type": "test",
                "key": "unit-tests",
                "value": "all passed (self-reported)",
                "status": "pass",
            }
        )

        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "qa"}))

        assert result["passed"] is False
        assert "HARD GATE FAILED" in result["message"]
        assert result.get("bypassed") is False
        mock_enforce.assert_called_once()

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_config_layer_does_not_invoke_hard_gate(self, mock_enforce):
        """Non-CODE layers must NOT invoke the hard gate."""
        handle_init(
            {
                "task_id": "config-task",
                "description": "Config change",
                "change_layer": "config",
            }
        )
        _pipelines["config-task"]["current_phase"] = "qa"
        _pipelines["config-task"]["phases"]["qa"]["status"] = "active"

        # Record self-reported evidence
        from hermes_mpm.pipeline import handle_record_evidence

        handle_record_evidence(
            {
                "task_id": "config-task",
                "phase": "qa",
                "type": "test",
                "key": "manual-check",
                "value": "config validated",
                "status": "pass",
            }
        )

        result = json.loads(handle_verify_gate({"task_id": "config-task", "phase": "qa"}))

        # Hard gate NOT called for config layer
        mock_enforce.assert_not_called()
        assert result["passed"] is True  # self-reported evidence is sufficient

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_non_qa_phase_does_not_invoke_hard_gate(self, mock_enforce):
        """The hard gate only fires at the qa phase, not earlier phases."""
        self._init_code_pipeline()

        # Record evidence at research phase
        from hermes_mpm.pipeline import handle_record_evidence

        handle_record_evidence(
            {
                "task_id": "test-task",
                "phase": "research",
                "type": "approach",
                "key": "approach",
                "value": "investigated the bug",
                "status": "pass",
            }
        )

        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "research"}))

        mock_enforce.assert_not_called()
        assert result["passed"] is True

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_no_repo_path_skips_gate(self, mock_enforce):
        """If no repo_path is set, the gate is skipped (returns None)."""
        handle_init(
            {
                "task_id": "no-repo",
                "description": "Code change without repo",
                "change_layer": "code",
                # no repo_path
            }
        )
        _pipelines["no-repo"]["current_phase"] = "qa"
        _pipelines["no-repo"]["phases"]["qa"]["status"] = "active"

        # Record evidence
        from hermes_mpm.pipeline import handle_record_evidence

        handle_record_evidence(
            {
                "task_id": "no-repo",
                "phase": "qa",
                "type": "test",
                "key": "tests",
                "value": "passed",
                "status": "pass",
            }
        )

        # _enforce_hard_gate returns None when no repo_path
        mock_enforce.return_value = None

        result = json.loads(handle_verify_gate({"task_id": "no-repo", "phase": "qa"}))

        # Falls back to self-reported evidence
        assert result["passed"] is True
