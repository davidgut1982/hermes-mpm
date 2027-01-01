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
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from hermes_mpm.hard_gate import (
    _check_no_mistakes_available,
    _check_repo_initialized,
    _parse_toon_status,
    _repo_lock,
    _worktree_digest,
    run_hard_gate,
)
from hermes_mpm.pipeline import (
    PHASES,
    _pipelines,
    _pipelines_lock,
    handle_init,
    handle_verify_gate,
)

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
        assert result.head == "b1b6c364"
        assert result.to_dict()["head"] == "b1b6c364"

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
        """status: running with no passing outcome is a distinct non-terminal state (B6)."""
        toon = """run:
  id: "01KXA2M3TQ7JGFNKB18Z9T2VZ6"
  head: fe1e3b23
  status: running
  steps[9]{step,status,findings,duration_ms}:
    review,running,0,0
outcome: pending"""
        result = _parse_toon_status(toon)
        assert result.passed is False
        assert result.outcome == "running"
        assert result.run_id == "01KXA2M3TQ7JGFNKB18Z9T2VZ6"
        assert "re-verify later" in result.details and "review" in result.details

    def test_parse_checks_passed_while_ci_monitor_running_passes(self):
        """B6a: outcome=checks-passed + status=running (CI monitor still watching) is a PASS."""
        toon = """run:
  id: "01MB7A5KGW12HJRQNA91J618EV"
  branch: feat/x
  status: running
  head: aa04ad15
  findings: none
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,5
    review,completed,1,2215955
    test,completed,2,1211973
    lint,completed,0,428060
    push,completed,0,2216
    pr,completed,0,42758
    ci,running,0,0
outcome: checks-passed"""
        result = _parse_toon_status(toon)
        assert result.passed is True
        assert result.outcome == "passed"
        assert result.run_id == "01MB7A5KGW12HJRQNA91J618EV"
        assert "checks-passed" in result.details and "status=running" in result.details

    def test_parse_completed_passed_still_passes(self):
        """Control: the classic completed+passed shape is unaffected by the outcome-first rule."""
        toon = 'run:\n  id: "r1"\n  status: completed\n  head: abc\ngoal: x\noutcome: passed'
        assert _parse_toon_status(toon).passed is True

    def test_parse_failed_outcome_never_passes_even_if_status_running(self):
        """A failed outcome dominates; status cannot rescue it."""
        toon = 'run:\n  id: "r2"\n  status: running\noutcome: failed'
        assert _parse_toon_status(toon).outcome == "failed"

    def test_parse_running_with_all_required_steps_completed_is_a_pass(self):
        """Live shape observed 2027-01-01: `axi status` during the CI monitor prints
        status=running and NO outcome line; review/test/document/lint are all completed.
        That is the same state `axi run` reports as checks-passed -> pass."""
        toon = """run:
  id: "01MB7SE2JFC8YB7CS3YXV6PSHD"
  branch: fix/x
  status: running
  head: 000bab31
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,5
    rebase,completed,0,1280
    review,completed,6,5767842
    test,completed,1,793864
    document,completed,1,432739
    lint,completed,0,4
    push,completed,0,2216
    pr,completed,0,42758
    ci,running,0,0
  active_steps[1]{step,status,active_for,last_activity,agent_pid,round}:
    ci,running,1m6s,"0s ago: log: no CI checks reported - still monitoring","",starting
help[5]: "CI checks passed - the PR is ready."
"""
        result = _parse_toon_status(toon)
        assert result.passed is True and result.outcome == "passed"
        assert result.head == "000bab31"
        assert "CI monitor only" in result.details
        # the active_steps row must not have overwritten the ci step status
        assert result.steps["ci"] == "running" and result.steps["review"] == "completed"

    def test_parse_carries_run_id_head_and_steps_on_every_outcome(self):
        """run_id, head and steps are bound once, so every outcome branch carries them."""
        toon = "\n".join(
            [
                "run:",
                '  id: "r3"',
                "  head: c0ffee12",
                "  steps[2]{step,status,findings,duration_ms}:",
                "    review,completed,0,1",
                "    test,completed,0,1",
            ]
        )
        for tail, outcome in (
            ("outcome: passed", "passed"),
            ("outcome: failed", "failed"),
            ("status: running\noutcome: pending", "running"),
            ("status: weird\noutcome: odd", "error"),
        ):
            result = _parse_toon_status(f"{toon}\n{tail}")
            assert result.outcome == outcome
            assert result.run_id == "r3" and result.head == "c0ffee12"
            assert result.steps == {"review": "completed", "test": "completed"}

    def test_parse_ignores_table_following_steps(self):
        """A table following steps[] (e.g. active_steps[]) must not overwrite step statuses."""
        toon = """run:
  id: "01KXA4GATV5ZT67K3Y20D3HQAR"
  head: b1b6c364
  status: completed
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,3
    review,completed,0,44290
    test,completed,0,98657
    document,completed,0,77798
    lint,completed,0,8
    push,completed,0,54
    pr,skipped,0,3
    ci,skipped,0,3
  active_steps[1]{step,active_for,last_activity}:
    review,312,just now
outcome: passed"""

        result = _parse_toon_status(toon)

        assert result.passed is True
        assert result.steps["review"] == "completed"
        assert result.steps["test"] == "completed"
        assert len(result.steps) == 8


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
            "head": "fd0b8579",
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
        # The evidence records the commit the gate validated
        gate_entries = [
            e for e in _pipelines["test-task"]["phases"]["qa"]["evidence"] if e.get("hard_gate")
        ]
        assert len(gate_entries) == 1 and gate_entries[0]["head"] == "fd0b8579"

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
    def test_no_repo_path_refuses_gate(self, mock_enforce):
        """A code-layer qa gate with no repo_path fails closed — no self-reported fallback.

        pipeline_init refuses this combination; the pipeline is written directly
        to make sure verify_gate itself never falls back to the evidence.
        """
        with _pipelines_lock:
            _pipelines["no-repo"] = {
                "task_id": "no-repo",
                "description": "Code change without repo",
                "current_phase": "qa",
                "phases": {p: {"status": "pending", "evidence": []} for p in PHASES},
                "skip_phases": [],
                "change_layer": "code",
                "repo_path": "",
                "created_at": 0.0,
                "updated_at": 0.0,
                "status": "active",
            }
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

        assert result["passed"] is False
        assert result["bypassed"] is False
        assert result["message"] == (
            "HARD GATE UNAVAILABLE — code-layer change without repo_path; "
            "the no-mistakes gate cannot run"
        )
        assert _pipelines["no-repo"]["phases"]["qa"]["status"] == "active"

        # A stale 'done' cannot be transitioned on either: it is reopened.
        _pipelines["no-repo"]["phases"]["qa"]["status"] = "done"
        result = json.loads(handle_verify_gate({"task_id": "no-repo", "phase": "qa"}))

        assert result["passed"] is False
        assert _pipelines["no-repo"]["phases"]["qa"]["status"] == "active"

    def test_init_refuses_code_layer_without_repo_path(self):
        """A code-layer pipeline cannot be created without a repo — the hard gate needs one."""
        result = json.loads(
            handle_init({"task_id": "no-repo-init", "description": "x", "change_layer": "code"})
        )

        assert result["success"] is False
        assert "requires repo_path" in result["error"]
        assert "no-repo-init" not in _pipelines

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_code_layer_qa_gate_running_is_reported_in_progress(self, mock_enforce):
        """A run still in progress for this HEAD is not a failure and runs outside the lock."""
        self._init_code_pipeline()
        _pipelines["test-task"]["current_phase"] = "qa"
        _pipelines["test-task"]["phases"]["qa"]["status"] = "active"

        def gate_outside_lock(_pipeline, _task_id):
            assert not _pipelines_lock.locked(), "the hard gate must not run under the lock"
            return {
                "passed": False,
                "outcome": "running",
                "run_id": "01RUNNING",
                "details": "no-mistakes run 01RUNNING still running — re-verify later",
                "steps": {"review": "running"},
            }

        mock_enforce.side_effect = gate_outside_lock

        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "qa"}))

        assert result["passed"] is False
        assert result["in_progress"] is True
        assert "IN PROGRESS" in result["message"] and "FAILED" not in result["message"]
        assert result["bypassed"] is False
        assert _pipelines["test-task"]["phases"]["qa"]["status"] == "active"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_concurrent_completion_does_not_duplicate_gate_evidence(self, mock_enforce):
        """A concurrent call that already marked qa done gets no second evidence entry."""
        self._init_code_pipeline()
        _pipelines["test-task"]["current_phase"] = "qa"
        _pipelines["test-task"]["phases"]["qa"]["status"] = "active"

        def concurrent_pass(_pipeline, _task_id):
            qa = _pipelines["test-task"]["phases"]["qa"]
            qa["status"] = "done"
            qa["evidence"].append(
                {
                    "type": "test-suite",
                    "key": "no-mistakes-hard-gate",
                    "value": "already recorded",
                    "status": "pass",
                    "timestamp": 0,
                    "hard_gate": True,
                }
            )
            return {
                "passed": True,
                "outcome": "passed",
                "run_id": "01TEST",
                "details": "no-mistakes passed all steps",
                "steps": {"review": "completed", "test": "completed"},
            }

        mock_enforce.side_effect = concurrent_pass

        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "qa"}))

        assert result["passed"] is True
        gate_entries = [
            e for e in _pipelines["test-task"]["phases"]["qa"]["evidence"] if e.get("hard_gate")
        ]
        assert len(gate_entries) == 1 and gate_entries[0]["value"] == "already recorded"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_verify_replaces_stale_gate_evidence_for_new_head(self, mock_enforce):
        """qa already done for an older commit: a pass for the new HEAD replaces that evidence."""
        self._init_code_pipeline()
        _pipelines["test-task"]["current_phase"] = "qa"
        qa = _pipelines["test-task"]["phases"]["qa"]
        qa["status"] = "done"
        qa["evidence"].append(
            {
                "type": "test-suite",
                "key": "no-mistakes-hard-gate",
                "value": "validated at aaaa1111",
                "status": "pass",
                "timestamp": 0,
                "hard_gate": True,
                "head": "aaaa1111",
            }
        )
        mock_enforce.return_value = {
            "passed": True,
            "outcome": "passed",
            "run_id": "01NEW",
            "details": "no-mistakes passed all steps",
            "steps": {"review": "completed", "test": "completed"},
            "head": "bbbb2222",
        }

        result = json.loads(handle_verify_gate({"task_id": "test-task", "phase": "qa"}))

        assert result["passed"] is True
        assert qa["status"] == "done"
        gate_entries = [e for e in qa["evidence"] if e.get("hard_gate")]
        assert [(e["value"], e["head"]) for e in gate_entries] == [
            ("no-mistakes passed all steps", "bbbb2222")
        ]


# ---------------------------------------------------------------------------
# run_hard_gate — attach to an existing run for this HEAD (B6)
# ---------------------------------------------------------------------------


def _run_mock(stdout="", stderr="", returncode=0):
    return MagicMock(stdout=stdout, stderr=stderr, returncode=returncode)


_PASSED_STATUS = """run:
  id: "01MB7A5KGW12HJRQNA91J618EV"
  branch: feat/x
  status: completed
  head: fd0b8579
  findings: none
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,5
    review,completed,0,1
    test,completed,0,1
    document,completed,0,1
    lint,completed,0,1
    push,completed,0,1
    pr,completed,0,1
    ci,completed,0,1
outcome: passed
"""

_RUNNING_STATUS = """run:
  id: "01MBRUNNING01"
  branch: feat/x
  status: running
  head: fd0b8579abcd
  steps[9]{step,status,findings,duration_ms}:
    review,running,0,0
outcome: pending
"""

_RUN_STARTED_PASSED = """run:
  id: "01MBNEWRUN001"
  status: completed
  head: fd0b8579
  steps[4]{step,status,findings,duration_ms}:
    review,completed,0,1
    test,completed,0,1
    document,completed,0,1
    lint,completed,0,1
outcome: passed
"""

# A run started by hand with a weaker skip set: outcome passed, but review was skipped.
_WEAK_PASSED_STATUS = """run:
  id: "01MBWEAKRUN01"
  branch: feat/x
  status: completed
  head: fd0b8579
  steps[9]{step,status,findings,duration_ms}:
    intent,completed,0,5
    review,skipped,0,1
    test,completed,0,1
    document,completed,0,1
    lint,completed,0,1
outcome: passed
"""

_FAILED_STATUS = """run:
  id: "01MBFAILED01"
  branch: feat/x
  status: completed
  head: fd0b8579
  steps[9]{step,status,findings,duration_ms}:
    review,completed,0,1
    test,failed,0,1
    document,completed,0,1
    lint,completed,0,1
outcome: failed
"""


class TestRunHardGateAttach:
    """B6b: never start a new run when the current HEAD already has one."""

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_attaches_to_passed_run_for_same_head(self, _avail, _init, _head):
        """A passed run for this HEAD is returned as-is; `axi run` is never invoked."""
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(cmd)
            return _run_mock(stdout=_PASSED_STATUS)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is True and result.outcome == "passed"
        assert result.run_id == "01MB7A5KGW12HJRQNA91J618EV"
        assert not any("run" in c and "status" not in c for c in calls), (
            f"must not start a new run; calls={calls}"
        )

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_reports_running_run_instead_of_duplicating(self, _avail, _init, _head):
        """A run in progress for this HEAD -> outcome 'running', no second run started."""
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(cmd)
            return _run_mock(stdout=_RUNNING_STATUS)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "running"
        assert result.run_id == "01MBRUNNING01"
        # pass binding may add git calls; only no-mistakes commands count here
        nm = [c for c in calls if c[0] == "no-mistakes"]
        assert len(nm) == 1 and "status" in nm[0], "only axi status must be called"

    @patch("hermes_mpm.hard_gate._current_head", return_value="1111aaaa")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_starts_new_run_when_head_differs(self, _avail, _init, _head):
        """Existing run is for another commit -> start a fresh run and parse it."""
        outputs = iter([_run_mock(stdout=_PASSED_STATUS), _run_mock(stdout=_RUN_STARTED_PASSED)])
        cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            cmds.append(cmd)
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x", skip_steps=["push"])

        assert result.passed is True and result.run_id == "01MBNEWRUN001"
        nm = [c for c in cmds if c[0] == "no-mistakes"]  # pass binding adds git calls
        assert len(nm) == 2 and "status" in nm[0] and "run" in nm[1]
        assert "--skip" in cmds[1] and "push" in cmds[1]

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_start_failure_surfaces_real_error_not_update_notice(self, _avail, _init, _head):
        """B6c: the real reason is kept; the update notice and ANSI codes are stripped."""
        notice = (
            "\x1b[33mA new version of no-mistakes is available: v1.35 -> v1.106.1\n"
            'Run "no-mistakes update" to update\x1b[0m\n'
        )
        outputs = iter(
            [
                _run_mock(stdout=""),  # axi status: no run
                _run_mock(
                    stdout="",
                    stderr=notice + "Error: refusing to run on the default branch 'main'\n",
                    returncode=1,
                ),
            ]
        )

        def fake_run(cmd, **_kw):
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "error"
        assert "default branch" in result.details
        assert "new version" not in result.details and "\x1b" not in result.details

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_not_attached_when_required_step_skipped(self, _avail, _init, _head):
        """A manual run with --skip review is not an enforced pass -> fresh run (2 calls)."""
        outputs = iter(
            [_run_mock(stdout=_WEAK_PASSED_STATUS), _run_mock(stdout=_RUN_STARTED_PASSED)]
        )
        cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            cmds.append(cmd)
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is True and result.run_id == "01MBNEWRUN001"
        nm = [c for c in cmds if c[0] == "no-mistakes"]  # pass binding adds git calls
        assert len(nm) == 2 and "status" in nm[0] and "run" in nm[1]

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_failed_run_for_same_head_is_not_reattached(self, _avail, _init, _head):
        """A failed run for this HEAD is not sticky: a fresh run starts (2 calls)."""
        outputs = iter([_run_mock(stdout=_FAILED_STATUS), _run_mock(stdout=_RUN_STARTED_PASSED)])
        cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            cmds.append(cmd)
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is True and result.run_id == "01MBNEWRUN001"
        nm = [c for c in cmds if c[0] == "no-mistakes"]  # pass binding adds git calls
        assert len(nm) == 2 and "status" in nm[0] and "run" in nm[1]

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_fresh_run_with_required_step_skipped_is_not_a_pass(self, _avail, _init, _head):
        """A fresh run reporting passed with review skipped is failed, naming the step."""
        outputs = iter([_run_mock(stdout=""), _run_mock(stdout=_WEAK_PASSED_STATUS)])

        def fake_run(cmd, **_kw):
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "failed"
        assert result.run_id == "01MBWEAKRUN01"
        assert "review=skipped" in result.details and "test=" not in result.details

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_fresh_run_without_reported_steps_is_not_a_pass(self, _avail, _init, _head):
        """A fresh run reporting passed but no steps at all is failed on the same terms."""
        no_steps = """run:
  id: "01MBNOSTEPS1"
  head: fd0b8579
  status: completed
outcome: passed
"""
        outputs = iter([_run_mock(stdout=""), _run_mock(stdout=no_steps)])

        def fake_run(cmd, **_kw):
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "failed"
        assert result.run_id == "01MBNOSTEPS1"
        for step in ("review", "test", "document", "lint"):
            assert f"{step}=missing" in result.details

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_client_timeout_attaches_to_still_running_run(self, _avail, _init, _head):
        """axi run is only a blocking client: a timeout while the daemon keeps
        running is the run's state, not a gate failure."""
        status_outputs = iter([_run_mock(stdout=""), _run_mock(stdout=_RUNNING_STATUS)])
        cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            cmds.append(cmd)
            if "status" in cmd:
                return next(status_outputs)
            raise subprocess.TimeoutExpired(cmd, 600)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "running"
        assert result.run_id == "01MBRUNNING01"
        assert "timed out" not in result.details
        assert [c[2] for c in cmds] == ["status", "run", "status"]

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_client_timeout_without_visible_run_is_an_error(self, _avail, _init, _head):
        """Nothing to attach to after the timeout -> the timeout itself is reported."""

        def fake_run(cmd, **_kw):
            if "status" in cmd:
                return _run_mock(stdout="")
            raise subprocess.TimeoutExpired(cmd, 600)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "error"
        assert "timed out after 600s" in result.details

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_lock_timeout_attaches_to_still_running_run(self, _avail, _init, _head):
        """A concurrent gate call holding the repo lock is not a failure either:
        its run, when visible for this HEAD, is reported."""
        lock = _repo_lock("/tmp/repo")
        lock.acquire()
        try:
            with patch(
                "hermes_mpm.hard_gate.subprocess.run",
                return_value=_run_mock(stdout=_RUNNING_STATUS),
            ):
                result = run_hard_gate(repo_path="/tmp/repo", intent="x", timeout=0)
        finally:
            lock.release()

        assert result.passed is False and result.outcome == "running"
        assert result.run_id == "01MBRUNNING01"

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_client_timeout_does_not_attach_to_unenforced_pass(self, _avail, _init, _head):
        """A passed run with a skipped required step is not trusted on the timeout path."""
        status_outputs = iter([_run_mock(stdout=""), _run_mock(stdout=_WEAK_PASSED_STATUS)])

        def fake_run(cmd, **_kw):
            if "status" in cmd:
                return next(status_outputs)
            raise subprocess.TimeoutExpired(cmd, 600)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is False and result.outcome == "error"
        assert "timed out after 600s" in result.details
        assert "01MBWEAKRUN01" in result.details and "passed but unenforced" in result.details
        assert "review=skipped" in result.details

    @patch("hermes_mpm.hard_gate._current_head", return_value="fd0b8579")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_lock_timeout_does_not_attach_to_unenforced_pass(self, _avail, _init, _head):
        """Same rule on the lock-timeout path: the unenforced pass is reported, not trusted."""
        lock = _repo_lock("/tmp/repo")
        lock.acquire()
        try:
            with patch(
                "hermes_mpm.hard_gate.subprocess.run",
                return_value=_run_mock(stdout=_WEAK_PASSED_STATUS),
            ):
                result = run_hard_gate(repo_path="/tmp/repo", intent="x", timeout=0)
        finally:
            lock.release()

        assert result.passed is False and result.outcome == "error"
        assert "repo lock" in result.details
        assert "01MBWEAKRUN01" in result.details and "passed but unenforced" in result.details
        assert "review=skipped" in result.details


# ---------------------------------------------------------------------------
# Pass binding — head backfill + worktree digest (R2-F1, R2-F2)
# ---------------------------------------------------------------------------


class TestPassBinding:
    """A pass is bound to the repo state it validated before it is returned."""

    @patch("hermes_mpm.hard_gate._worktree_digest", return_value="deadbeefdeadbeef")
    @patch("hermes_mpm.hard_gate._current_head", return_value="abc12345")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_headless_pass_is_backfilled_and_digest_recorded(self, _a, _i, _h, _d):
        """TOON output without a head: line -> head comes from the repo; digest recorded."""
        headless = _PASSED_STATUS.replace("  head: fd0b8579\n", "")
        outputs = iter([_run_mock(stdout=""), _run_mock(stdout=headless)])

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=lambda c, **k: next(outputs)):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.passed is True
        assert result.head == "abc12345"
        assert result.worktree_digest == "deadbeefdeadbeef"
        assert result.to_dict()["worktree_digest"] == "deadbeefdeadbeef"

    @patch("hermes_mpm.hard_gate._worktree_digest", return_value="deadbeefdeadbeef")
    @patch("hermes_mpm.hard_gate._current_head", return_value="abc12345")
    @patch("hermes_mpm.hard_gate._check_repo_initialized", return_value=True)
    @patch("hermes_mpm.hard_gate._check_no_mistakes_available", return_value=(True, "v1.35"))
    def test_reported_head_is_kept(self, _a, _i, _h, _d):
        """A head reported by the gate is authoritative; only the digest is added."""
        outputs = iter([_run_mock(stdout=""), _run_mock(stdout=_PASSED_STATUS)])

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=lambda c, **k: next(outputs)):
            result = run_hard_gate(repo_path="/tmp/repo", intent="x")

        assert result.head == "fd0b8579" and result.worktree_digest == "deadbeefdeadbeef"

    def test_worktree_digest_hashes_status_and_diff(self):
        import hashlib

        outputs = iter(
            [_run_mock(stdout=" M src/a.py\n?? new.txt\n"), _run_mock(stdout="diff --git a/x\n")]
        )

        def fake_run(cmd, **_kw):
            assert cmd[0] == "git"
            return next(outputs)

        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=fake_run):
            digest = _worktree_digest("/tmp/repo")

        expected = hashlib.sha256(b" M src/a.py\n?? new.txt\n\0diff --git a/x\n").hexdigest()
        assert digest == expected

    def test_worktree_digest_none_when_git_fails(self):
        outputs = iter([_run_mock(stdout="", returncode=128), _run_mock(stdout="")])
        with patch("hermes_mpm.hard_gate.subprocess.run", side_effect=lambda c, **k: next(outputs)):
            assert _worktree_digest("/tmp/repo") is None
