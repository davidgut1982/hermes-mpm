"""pipeline_recover — B2: `skip` must not bypass the no-mistakes hard gate.

Why: handle_recover(strategy="skip") used to mark the failed phase as skipped and
advance with no gate check. For a CODE-layer change that is a silent bypass of the
qa hard gate. Now: skip at `qa` for a code-layer pipeline invokes the gate; if it
passes the phase is marked *done* (verified), otherwise the call is refused.
Earlier phases and non-code layers keep the old behaviour (guidance only). A gate
run still in progress is reported as in_progress, never as a failure to "fix".

The sibling routes to the same bypass are closed as well: pipeline_transition
cannot jump over a phase that was neither verified nor explicitly skipped, and
pipeline_init refuses skip_phases=['qa'] for a code layer and a reset of an
active run.

The gate runs outside the in-memory lock, so the phase it gated is re-validated
before anything is applied: a concurrent call that moved or completed the phase
makes the recover a no-op (refused or "already done"), never a double advance.

A hard-gate pass is bound to the commit it validated: the evidence records the
head, a transition refuses (and reopens the phase) when HEAD has moved since,
and a fresh pass replaces the evidence recorded for an older commit. A pipeline
whose last phase is done or skipped is 'completed' and may be re-initialised.

The gate's evidence entry is read-only: pipeline_record_evidence can neither
replace nor forge it, and a failed or still-running re-verify reopens the phase
instead of leaving a stale 'done' behind. A pipeline that resumes work (retry,
skip or a successful transition) is 'active' again, so a reset of its task_id
is refused for as long as it is in flight.

All no-mistakes calls are mocked — zero real invocations.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from hermes_mpm.pipeline import (
    INIT_SCHEMA,
    _pipelines,
    _pipelines_lock,
    handle_init,
    handle_record_evidence,
    handle_recover,
    handle_transition,
    handle_verify_gate,
)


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


def _init_code(task_id: str, phase: str) -> None:
    handle_init(
        {
            "task_id": task_id,
            "description": "code change",
            "change_layer": "code",
            "repo_path": "/tmp/repo",
        }
    )
    _at_phase(task_id, phase)


def _gate(passed: bool) -> dict:
    return {
        "passed": passed,
        "outcome": "passed" if passed else "failed",
        "run_id": "01TEST",
        "details": "gate says " + ("pass" if passed else "fail"),
        "steps": {"review": "completed", "test": "completed" if passed else "failed"},
    }


def _gate_at(head: str) -> dict:
    return {**_gate(True), "run_id": f"01AT{head}", "head": head}


def _record_pass(task_id: str, head: str, digest: str | None = None) -> None:
    """Mark qa done with a hard-gate pass bound to *head* (and a worktree digest)."""
    _pipelines[task_id]["phases"]["qa"]["status"] = "done"
    _pipelines[task_id]["phases"]["qa"]["evidence"].append(
        {
            "type": "test-suite",
            "key": "no-mistakes-hard-gate",
            "value": f"gate says pass at {head}",
            "status": "pass",
            "timestamp": 0,
            "hard_gate": True,
            "head": head,
            "worktree_digest": digest,
        }
    )


def _gate_evidence(qa: dict) -> list:
    return [e for e in qa["evidence"] if e.get("hard_gate")]


class TestRecoverSkipGuard:
    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(False))
    def test_skip_qa_refused_for_code_layer_when_gate_fails(self, mock_gate):
        """B2: the bypass is closed — phase stays at qa, nothing is skipped, bypassed=False."""
        _init_code("t-code", "qa")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is False
        assert out["bypassed"] is False
        assert "Cannot skip 'qa'" in out["error"] and "retry" in out["error"]
        assert out["hard_gate"]["passed"] is False
        assert not out.get("in_progress")
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_qa_refused_as_in_progress_while_gate_runs(self, mock_gate):
        """A run still in progress is not a failure: in_progress=True, no 'fix' advice."""
        _init_code("t-code", "qa")
        mock_gate.return_value = {
            "passed": False,
            "outcome": "running",
            "run_id": "01RUNNING",
            "details": "no-mistakes run 01RUNNING still running — re-verify later",
            "steps": {"review": "running"},
        }

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is False
        assert out["in_progress"] is True
        assert out["error"].startswith("HARD GATE IN PROGRESS")
        assert "01RUNNING still running" in out["error"]
        assert "fix" not in out["error"] and "retry" not in out["error"]
        assert out["hard_gate"]["outcome"] == "running"
        assert out["bypassed"] is False
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(True))
    def test_skip_qa_with_passing_gate_marks_phase_done_not_skipped(self, mock_gate):
        """When the gate passes for this HEAD, qa becomes done (verified) with gate evidence."""
        _init_code("t-code", "qa")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and out["hard_gate"]["passed"] is True
        assert "done (not skipped)" in out["message"]
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert qa["status"] == "done"
        assert len(_gate_evidence(qa)) == 1 and _gate_evidence(qa)[0]["value"] == "gate says pass"
        assert _pipelines["t-code"]["current_phase"] == "documentation"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_earlier_phase_for_code_layer_does_not_invoke_gate(self, mock_gate):
        """Phases before qa are guidance: skipping them never touches the hard gate."""
        _init_code("t-code", "code-critic")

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
    def test_skip_qa_code_layer_without_repo_is_refused(self, mock_gate):
        """No repo_path -> the gate cannot run -> skip is refused, never silently honoured."""
        _init_code("t-norepo", "qa")
        _pipelines["t-norepo"]["repo_path"] = ""

        out = json.loads(handle_recover({"task_id": "t-norepo", "strategy": "skip"}))

        assert out["success"] is False
        assert out["bypassed"] is False
        assert "Cannot skip 'qa'" in out["error"] and "retry" in out["error"]
        assert out["hard_gate"] is None
        assert not out.get("in_progress")
        mock_gate.assert_called_once()
        assert _pipelines["t-norepo"]["current_phase"] == "qa"
        assert _pipelines["t-norepo"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-norepo"]["phases"]["documentation"]["status"] == "pending"

    def test_retry_and_escalate_unchanged(self):
        """retry clears evidence; escalate blocks — neither consults the gate."""
        _init_code("t-r", "qa")
        _pipelines["t-r"]["phases"]["qa"]["evidence"].append({"status": "fail"})

        out = json.loads(handle_recover({"task_id": "t-r", "strategy": "retry"}))
        assert out["success"] is True and _pipelines["t-r"]["phases"]["qa"]["evidence"] == []

        out = json.loads(handle_recover({"task_id": "t-r", "strategy": "escalate"}))
        assert out["success"] is True and _pipelines["t-r"]["status"] == "blocked"


class TestRecoverSkipConcurrency:
    """The gate runs outside the lock; its verdict only applies to the phase it gated."""

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_refused_when_phase_moves_while_gate_runs(self, mock_gate):
        """A concurrent advance while the gate ran -> refused, nothing changes."""
        _init_code("t-code", "qa")

        def concurrent_advance(_pipeline, _task_id):
            _pipelines["t-code"]["current_phase"] = "documentation"
            return _gate(True)

        mock_gate.side_effect = concurrent_advance

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is False
        assert "Phase moved from 'qa' to 'documentation'" in out["error"]
        assert out["hard_gate"]["passed"] is True
        assert _pipelines["t-code"]["current_phase"] == "documentation"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["phases"]["qa"]["evidence"] == []

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_is_noop_when_phase_completed_while_gate_runs(self, mock_gate):
        """A concurrent verify already marked qa done -> 'already done', no duplicate evidence."""
        _init_code("t-code", "qa")

        def concurrent_verify(_pipeline, _task_id):
            qa = _pipelines["t-code"]["phases"]["qa"]
            qa["status"] = "done"
            qa["evidence"].append(
                {
                    "type": "test-suite",
                    "key": "no-mistakes-hard-gate",
                    "value": "gate says pass",
                    "status": "pass",
                    "timestamp": 0,
                    "hard_gate": True,
                }
            )
            return _gate(True)

        mock_gate.side_effect = concurrent_verify

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and "'qa' already done" in out["message"]
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert len(_gate_evidence(_pipelines["t-code"]["phases"]["qa"])) == 1
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_skip_already_done_phase_is_not_downgraded(self, mock_gate):
        """Non-gated path: an already-completed phase is not re-skipped or advanced."""
        handle_init({"task_id": "t-cfg", "description": "config", "change_layer": "config"})
        _at_phase("t-cfg", "qa")
        _pipelines["t-cfg"]["phases"]["qa"]["status"] = "done"

        out = json.loads(handle_recover({"task_id": "t-cfg", "strategy": "skip"}))

        assert out["success"] is True and "'qa' already done" in out["message"]
        mock_gate.assert_not_called()
        assert _pipelines["t-cfg"]["phases"]["qa"]["status"] == "done"
        assert _pipelines["t-cfg"]["current_phase"] == "qa"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate_at("bbbb2222"))
    def test_skip_replaces_stale_evidence_for_new_head(self, mock_gate):
        """qa done for an older commit: a fresh pass replaces the evidence and advances."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and "done (not skipped)" in out["message"]
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert qa["status"] == "done"
        assert [e["head"] for e in _gate_evidence(qa)] == ["bbbb2222"]
        assert _pipelines["t-code"]["current_phase"] == "documentation"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate_at("bbbb2222"))
    def test_skip_already_done_rebinds_headless_gate_evidence(self, mock_gate):
        """qa already done with a headless gate entry: the pass in hand records
        its head, no double advance."""
        _init_code("t-code", "qa")
        qa = _pipelines["t-code"]["phases"]["qa"]
        qa["status"] = "done"
        qa["evidence"].append(
            {
                "type": "test-suite",
                "key": "no-mistakes-hard-gate",
                "value": "gate says pass without a head",
                "status": "pass",
                "timestamp": 0,
                "hard_gate": True,
            }
        )

        out = json.loads(handle_recover({"task_id": "t-code", "strategy": "skip"}))

        assert out["success"] is True and "'qa' already done" in out["message"]
        assert [(e["value"], e["head"]) for e in _gate_evidence(qa)] == [
            ("gate says pass", "bbbb2222")
        ]
        assert qa["status"] == "done"
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"


class TestTransitionAdjacency:
    """B2: pipeline_transition must not jump over a phase whose gate was never verified."""

    def test_transition_cannot_jump_over_unverified_qa(self):
        """code-critic done, qa pending -> documentation is refused; adjacent step works."""
        _init_code("t-code", "code-critic")
        _pipelines["t-code"]["phases"]["code-critic"]["status"] = "done"

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False
        assert "Cannot jump over 'qa'" in out["error"] and "status=pending" in out["error"]
        assert "only a verified (done) or skipped phase" in out["error"]
        assert _pipelines["t-code"]["current_phase"] == "code-critic"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "pending"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "qa"}))

        assert out["success"] is True and out["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"

    def test_transition_steps_over_phases_skipped_at_init(self):
        """A phase marked skipped via skip_phases may be stepped over; an unverified one may not."""
        handle_init(
            {
                "task_id": "t-skip",
                "description": "code change",
                "change_layer": "code",
                "repo_path": "/tmp/repo",
                "skip_phases": ["code-analysis", "implementation"],
            }
        )
        _pipelines["t-skip"]["phases"]["research"]["status"] = "done"

        out = json.loads(handle_transition({"task_id": "t-skip", "phase": "code-critic"}))

        assert out["success"] is True and out["current_phase"] == "code-critic"

        _pipelines["t-skip"]["phases"]["code-critic"]["status"] = "done"
        out = json.loads(handle_transition({"task_id": "t-skip", "phase": "documentation"}))

        assert out["success"] is False and "Cannot jump over 'qa'" in out["error"]
        assert _pipelines["t-skip"]["current_phase"] == "code-critic"

    @patch("hermes_mpm.pipeline._current_head", return_value="bbbb2222")
    def test_transition_steps_over_verified_done_phase(self, mock_head):
        """code-critic done, qa verified earlier via verify_gate -> documentation is allowed."""
        _init_code("t-code", "code-critic")
        _pipelines["t-code"]["phases"]["code-critic"]["status"] = "done"

        with patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate_at("bbbb2222")):
            out = json.loads(handle_verify_gate({"task_id": "t-code", "phase": "qa"}))
        assert out["passed"] is True
        assert _pipelines["t-code"]["current_phase"] == "code-critic"

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is True and out["current_phase"] == "documentation"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "done"
        assert mock_head.call_count == 1

    @patch("hermes_mpm.pipeline._current_head", return_value="cccc3333")
    def test_transition_over_done_phase_with_moved_head_is_refused(self, _mock_head):
        """A stepped-over qa pass validated at another commit is refused like a
        moved current phase."""
        _init_code("t-code", "code-critic")
        _pipelines["t-code"]["phases"]["code-critic"]["status"] = "done"
        _record_pass("t-code", "bbbb2222")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False
        assert "qa was validated at bbbb2222 but HEAD is now cccc3333" in out["error"]
        assert out["current_phase"] == "code-critic"
        assert _pipelines["t-code"]["current_phase"] == "code-critic"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"
        assert _gate_evidence(_pipelines["t-code"]["phases"]["qa"])[0]["head"] == "bbbb2222"


class TestTransitionHeadBinding:
    """B2: a hard-gate pass only covers the commit it validated."""

    @patch("hermes_mpm.pipeline._current_head", return_value="bbbb2222")
    def test_transition_refused_when_head_moved_since_gate_pass(self, _mock_head):
        """qa done at aaaa1111 but HEAD is bbbb2222 -> refused, qa reopened, stale evidence kept."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False
        assert "qa was validated at aaaa1111 but HEAD is now bbbb2222" in out["error"]
        assert "re-verify the gate for the new commit" in out["error"]
        assert out["current_phase"] == "qa"
        assert _pipelines["t-code"]["current_phase"] == "qa"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _gate_evidence(_pipelines["t-code"]["phases"]["qa"])[0]["head"] == "aaaa1111"
        assert _pipelines["t-code"]["phases"]["documentation"]["status"] == "pending"

    @patch("hermes_mpm.pipeline._current_head", return_value="aaaa1111abcdef")
    def test_transition_allowed_when_head_unchanged(self, _mock_head):
        """Same commit (long sha, prefix match) -> the transition goes through."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is True and out["current_phase"] == "documentation"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "done"

    @patch("hermes_mpm.pipeline._worktree_digest", return_value="ffff0000ffff")
    @patch("hermes_mpm.pipeline._current_head", return_value="aaaa1111")
    def test_transition_refused_when_worktree_changed_after_pass(self, _head, _digest):
        """Uncommitted edits after a pass: HEAD unchanged but the tree differs -> refused."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111", digest="dddd4444dddd")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False and "working tree" in out["error"]
        assert out["validated_digest"] == "dddd4444dddd" and out["current_digest"] == "ffff0000ffff"
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-code"]["current_phase"] == "qa"
        # the stale pass is kept for the record
        assert len(_gate_evidence(_pipelines["t-code"]["phases"]["qa"])) == 1

    @patch("hermes_mpm.pipeline._worktree_digest", return_value="dddd4444dddd")
    @patch("hermes_mpm.pipeline._current_head", return_value="aaaa1111")
    def test_transition_allowed_when_worktree_digest_matches(self, _head, _digest):
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111", digest="dddd4444dddd")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is True and out["current_phase"] == "documentation"

    @patch("hermes_mpm.pipeline._worktree_digest", return_value=None)
    @patch("hermes_mpm.pipeline._current_head", return_value="aaaa1111")
    def test_transition_digest_unknown_skips_worktree_check(self, _head, _digest):
        """git unavailable for the digest -> the check is skipped, HEAD binding still applies."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111", digest="dddd4444dddd")

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is True

    @patch("hermes_mpm.pipeline._current_head")
    def test_transition_without_gate_evidence_does_not_read_head(self, mock_head):
        """Phases verified by self-reported evidence carry no head to bind."""
        _init_code("t-code", "code-critic")
        _pipelines["t-code"]["phases"]["code-critic"]["status"] = "done"

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "qa"}))

        assert out["success"] is True
        mock_head.assert_not_called()

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate_at("bbbb2222"))
    def test_verify_replaces_headless_gate_evidence(self, mock_gate):
        """A headless gate entry would disable the HEAD-binding check: a pass
        carrying a head replaces it."""
        _init_code("t-code", "qa")
        qa = _pipelines["t-code"]["phases"]["qa"]
        qa["status"] = "done"
        qa["evidence"].append(
            {
                "type": "test-suite",
                "key": "no-mistakes-hard-gate",
                "value": "gate says pass without a head",
                "status": "pass",
                "timestamp": 0,
                "hard_gate": True,
            }
        )

        out = json.loads(handle_verify_gate({"task_id": "t-code", "phase": "qa"}))

        assert out["passed"] is True
        assert qa["status"] == "done"
        assert [(e["value"], e["head"]) for e in _gate_evidence(qa)] == [
            ("gate says pass", "bbbb2222")
        ]

        with patch("hermes_mpm.pipeline._current_head", return_value="cccc3333"):
            out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False
        assert "qa was validated at bbbb2222 but HEAD is now cccc3333" in out["error"]
        assert qa["status"] == "active"


class TestHardGateEvidenceReadOnly:
    """B2: the record behind the head binding cannot be overwritten or forged."""

    def test_record_evidence_cannot_replace_hard_gate_entry(self):
        """Same key/type as the gate entry -> refused; entry and head survive."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")

        out = json.loads(
            handle_record_evidence(
                {
                    "task_id": "t-code",
                    "phase": "qa",
                    "type": "test-suite",
                    "key": "no-mistakes-hard-gate",
                    "value": "smuggled pass",
                    "status": "pass",
                }
            )
        )

        assert out["success"] is False
        assert "hard-gate evidence is read-only" in out["error"]
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert len(_gate_evidence(qa)) == 1
        assert _gate_evidence(qa)[0]["head"] == "aaaa1111"
        assert all(e["value"] != "smuggled pass" for e in qa["evidence"])

    def test_record_evidence_cannot_forge_hard_gate_flag(self):
        """A caller-supplied hard_gate flag is dropped; other keys are still accepted."""
        _init_code("t-code", "qa")

        out = json.loads(
            handle_record_evidence(
                {
                    "task_id": "t-code",
                    "phase": "qa",
                    "type": "test",
                    "key": "unit-tests",
                    "value": "passed",
                    "status": "pass",
                    "hard_gate": True,
                }
            )
        )

        assert out["success"] is True
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert _gate_evidence(qa) == []
        assert qa["evidence"][0]["key"] == "unit-tests"

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(False))
    def test_failed_reverify_revokes_done_and_blocks_transition(self, _mock_gate):
        """A pass on record does not survive a failed re-verify: qa reopens."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")

        out = json.loads(handle_verify_gate({"task_id": "t-code", "phase": "qa"}))

        assert out["passed"] is False
        qa = _pipelines["t-code"]["phases"]["qa"]
        assert qa["status"] == "active"
        assert _gate_evidence(qa)[0]["head"] == "aaaa1111"

        out = json.loads(handle_transition({"task_id": "t-code", "phase": "documentation"}))

        assert out["success"] is False
        assert "gate not passed" in out["error"]
        assert _pipelines["t-code"]["current_phase"] == "qa"

    @patch("hermes_mpm.pipeline._enforce_hard_gate")
    def test_running_reverify_revokes_done_phase(self, mock_gate):
        """A run still in progress for the current HEAD is no pass either: qa reopens."""
        _init_code("t-code", "qa")
        _record_pass("t-code", "aaaa1111")
        mock_gate.return_value = {
            "passed": False,
            "outcome": "running",
            "run_id": "01RUNNING",
            "details": "no-mistakes run 01RUNNING still running",
            "steps": {"review": "running"},
        }

        out = json.loads(handle_verify_gate({"task_id": "t-code", "phase": "qa"}))

        assert out["in_progress"] is True
        assert _pipelines["t-code"]["phases"]["qa"]["status"] == "active"


class TestInitGuard:
    """B2: pipeline_init must not be able to configure the hard gate away or reset evidence."""

    def test_init_refuses_missing_change_layer(self):
        """The layer must be declared explicitly; omitting it yields no gate-less pipeline."""
        out = json.loads(handle_init({"task_id": "t-nolayer", "description": "code change"}))

        assert out["success"] is False
        assert "change_layer is required" in out["error"]
        assert "t-nolayer" not in _pipelines
        assert "change_layer" in INIT_SCHEMA["parameters"]["required"]

    def test_init_refuses_unknown_change_layer(self):
        """The registry dispatches args without schema validation: 'Code' would fail
        every `== "code"` check and silently yield a pipeline with no hard gate."""
        out = json.loads(
            handle_init({"task_id": "t-case", "description": "x", "change_layer": "Code"})
        )

        assert out["success"] is False
        assert "change_layer must be one of code, config, prompt, skill" in out["error"]
        assert "got 'Code'" in out["error"]
        assert "t-case" not in _pipelines

        out = json.loads(
            handle_init(
                {
                    "task_id": "t-exact",
                    "description": "x",
                    "change_layer": "code",
                    "repo_path": "/tmp/repo",
                }
            )
        )

        assert out["success"] is True
        assert _pipelines["t-exact"]["change_layer"] == "code"
        assert INIT_SCHEMA["parameters"]["properties"]["change_layer"]["enum"] == [
            "code",
            "config",
            "prompt",
            "skill",
        ]

    def test_init_refuses_qa_in_skip_phases_for_code_layer(self):
        out = json.loads(
            handle_init(
                {
                    "task_id": "t-skipqa",
                    "description": "code change",
                    "change_layer": "code",
                    "repo_path": "/tmp/repo",
                    "skip_phases": ["qa"],
                }
            )
        )

        assert out["success"] is False
        assert "skip_phases cannot include qa" in out["error"]
        assert "t-skipqa" not in _pipelines

    def test_init_allows_qa_in_skip_phases_for_non_code_layer(self):
        out = json.loads(
            handle_init(
                {
                    "task_id": "t-cfg",
                    "description": "config",
                    "change_layer": "config",
                    "skip_phases": ["qa"],
                }
            )
        )

        assert out["success"] is True
        assert _pipelines["t-cfg"]["phases"]["qa"]["status"] == "skipped"

    def test_init_refuses_to_reset_active_pipeline(self):
        _init_code("t-live", "qa")
        _pipelines["t-live"]["phases"]["qa"]["evidence"].append({"key": "keep", "status": "pass"})

        out = json.loads(
            handle_init(
                {
                    "task_id": "t-live",
                    "description": "reset",
                    "change_layer": "code",
                    "repo_path": "/tmp/repo",
                }
            )
        )

        assert out["success"] is False
        assert "already active at phase 'qa'" in out["error"]
        assert "use a new task_id" in out["error"]
        assert _pipelines["t-live"]["current_phase"] == "qa"
        kept = _pipelines["t-live"]["phases"]["qa"]["evidence"]
        assert kept == [{"key": "keep", "status": "pass"}]

    def test_init_allows_reset_of_blocked_pipeline(self):
        handle_init(
            {"task_id": "t-blocked", "description": "config", "change_layer": "config"}
        )
        handle_recover({"task_id": "t-blocked", "strategy": "escalate"})

        out = json.loads(
            handle_init(
                {"task_id": "t-blocked", "description": "again", "change_layer": "config"}
            )
        )

        assert out["success"] is True
        assert _pipelines["t-blocked"]["status"] == "active"


class TestResumeClearsBlocked:
    """B2: a pipeline that resumed work is 'active' again, so its state cannot be reset."""

    def test_retry_clears_blocked_and_blocks_reinit(self):
        """escalate -> retry: work resumed -> 'active' -> same task_id cannot be reset."""
        _init_code("t-live", "qa")
        _pipelines["t-live"]["phases"]["qa"]["evidence"].append({"key": "keep", "status": "pass"})

        handle_recover({"task_id": "t-live", "strategy": "escalate"})
        assert _pipelines["t-live"]["status"] == "blocked"

        out = json.loads(handle_recover({"task_id": "t-live", "strategy": "retry"}))

        assert out["success"] is True
        assert _pipelines["t-live"]["status"] == "active"
        assert _pipelines["t-live"]["phases"]["qa"]["status"] == "active"

        out = json.loads(
            handle_init(
                {
                    "task_id": "t-live",
                    "description": "reset",
                    "change_layer": "code",
                    "repo_path": "/tmp/repo",
                }
            )
        )

        assert out["success"] is False
        assert "already active at phase 'qa'" in out["error"]

    def test_skip_and_transition_clear_blocked(self):
        """skip and a successful move resume the pipeline as well."""
        handle_init({"task_id": "t-cfg", "description": "config", "change_layer": "config"})
        _at_phase("t-cfg", "code-critic")
        handle_recover({"task_id": "t-cfg", "strategy": "escalate"})
        assert _pipelines["t-cfg"]["status"] == "blocked"

        out = json.loads(handle_recover({"task_id": "t-cfg", "strategy": "skip"}))

        assert out["success"] is True
        assert _pipelines["t-cfg"]["status"] == "active"
        assert _pipelines["t-cfg"]["current_phase"] == "qa"

        handle_recover({"task_id": "t-cfg", "strategy": "escalate"})
        assert _pipelines["t-cfg"]["status"] == "blocked"
        _pipelines["t-cfg"]["phases"]["qa"]["status"] = "done"

        out = json.loads(handle_transition({"task_id": "t-cfg", "phase": "documentation"}))

        assert out["success"] is True
        assert _pipelines["t-cfg"]["status"] == "active"


class TestCompletionStatus:
    """A finished pipeline leaves 'active' so its task_id can be reused."""

    def test_verify_last_phase_marks_pipeline_completed_and_allows_reinit(self):
        handle_init(
            {"task_id": "t-done", "description": "config", "change_layer": "config"}
        )
        _at_phase("t-done", "documentation")
        handle_record_evidence(
            {
                "task_id": "t-done",
                "phase": "documentation",
                "type": "documentation",
                "key": "docs",
                "value": "written",
                "status": "pass",
            }
        )

        out = json.loads(handle_verify_gate({"task_id": "t-done", "phase": "documentation"}))

        assert out["passed"] is True
        assert _pipelines["t-done"]["phases"]["documentation"]["status"] == "done"
        assert _pipelines["t-done"]["status"] == "completed"

        out = json.loads(
            handle_init(
                {"task_id": "t-done", "description": "again", "change_layer": "config"}
            )
        )

        assert out["success"] is True
        assert _pipelines["t-done"]["status"] == "active"
        assert _pipelines["t-done"]["current_phase"] == "research"

    def test_verify_earlier_phase_keeps_pipeline_active(self):
        handle_init(
            {"task_id": "t-mid", "description": "config", "change_layer": "config"}
        )
        _at_phase("t-mid", "qa")
        handle_record_evidence(
            {
                "task_id": "t-mid",
                "phase": "qa",
                "type": "test",
                "key": "tests",
                "value": "passed",
                "status": "pass",
            }
        )

        handle_verify_gate({"task_id": "t-mid", "phase": "qa"})

        assert _pipelines["t-mid"]["phases"]["qa"]["status"] == "done"
        assert _pipelines["t-mid"]["status"] == "active"

    def test_skip_last_phase_marks_pipeline_completed(self):
        handle_init(
            {"task_id": "t-last", "description": "config", "change_layer": "config"}
        )
        _at_phase("t-last", "documentation")

        out = json.loads(handle_recover({"task_id": "t-last", "strategy": "skip"}))

        assert out["success"] is True
        assert _pipelines["t-last"]["phases"]["documentation"]["status"] == "skipped"
        assert _pipelines["t-last"]["status"] == "completed"

        out = json.loads(
            handle_init(
                {"task_id": "t-last", "description": "again", "change_layer": "config"}
            )
        )

        assert out["success"] is True


class TestSkipRefusalRevokesStalePass:
    """R2-F3: recover's refusal must not leave a stale 'done' transitionable."""

    @patch("hermes_mpm.pipeline._enforce_hard_gate", return_value=_gate(False))
    def test_skip_refusal_reopens_a_done_qa(self, _mock_gate):
        _init_code("t-revoke", "qa")
        _record_pass("t-revoke", "aaaa1111")

        out = json.loads(handle_recover({"task_id": "t-revoke", "strategy": "skip"}))

        assert out["success"] is False and out["bypassed"] is False
        assert _pipelines["t-revoke"]["phases"]["qa"]["status"] == "active"
        assert _pipelines["t-revoke"]["current_phase"] == "qa"
        assert len(_gate_evidence(_pipelines["t-revoke"]["phases"]["qa"])) == 1  # kept

    @patch(
        "hermes_mpm.pipeline._enforce_hard_gate",
        return_value={**_gate(False), "outcome": "running", "details": "still running"},
    )
    def test_skip_in_progress_reopens_a_done_qa(self, _mock_gate):
        _init_code("t-revoke2", "qa")
        _record_pass("t-revoke2", "aaaa1111")

        out = json.loads(handle_recover({"task_id": "t-revoke2", "strategy": "skip"}))

        assert out["success"] is False and out["in_progress"] is True
        assert _pipelines["t-revoke2"]["phases"]["qa"]["status"] == "active"
