"""Pipeline state tracking tools for hermes-mpm — 6-stage quality gate.

Provides tools for managing the bug-fix pipeline:
- pipeline_init: Start a pipeline run
- pipeline_transition: Move to next phase
- pipeline_record_evidence: Record gate evidence
- pipeline_verify_gate: Check gate conditions
- pipeline_status: Show pipeline state
- pipeline_recover: Handle failures

State is tracked in-memory keyed by task_id.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, Optional

from .hard_gate import _current_head, _heads_match, _worktree_digest, run_hard_gate

logger = logging.getLogger("hermes_mpm.pipeline")

TOOLSET_NAME = "hermes-mpm"

# Pipeline phases in order
PHASES = [
    "research",
    "code-analysis",
    "implementation",
    "code-critic",
    "qa",
    "documentation",
]

CHANGE_LAYERS = ("code", "config", "prompt", "skill")

# In-memory pipeline state: {task_id: {phase, status, evidence, ...}}
_pipelines: Dict[str, Dict[str, Any]] = {}
_pipelines_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _next_phase(current: str) -> str | None:
    """Return the next phase after *current*, or None if already at the end."""
    try:
        idx = PHASES.index(current)
        if idx + 1 < len(PHASES):
            return PHASES[idx + 1]
        return None
    except ValueError:
        return None


def _phase_index(phase: str) -> int:
    try:
        return PHASES.index(phase)
    except ValueError:
        return -1


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

INIT_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_init",
    "description": (
        "Initialize a new pipeline run for a bug fix or feature. Sets up state tracking. "
        "An active pipeline with the same task_id is not reset — use a new task_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": (
                    "Unique identifier for this pipeline run (e.g., issue number or UUID)."
                ),
            },
            "description": {
                "type": "string",
                "description": "Description of the bug or feature being worked on.",
            },
            "skip_phases": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional list of phase names to skip "
                    "(e.g. ['research'] when requirements are clear). 'qa' cannot be "
                    "skipped for code-layer changes — the no-mistakes hard gate is mandatory."
                ),
            },
            "change_layer": {
                "type": "string",
                "enum": list(CHANGE_LAYERS),
                "description": (
                    "Required. The layer being modified. 'code' triggers no-mistakes hard "
                    "gate enforcement at the qa phase. Other layers use self-reported evidence."
                ),
            },
            "repo_path": {
                "type": "string",
                "description": (
                    "Absolute path to the git repository for no-mistakes hard gate. "
                    "Required for code-layer changes."
                ),
            },
        },
        "required": ["task_id", "description", "change_layer"],
    },
}

TRANSITION_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_transition",
    "description": (
        "Transition the pipeline to the next phase. Validates that the current phase's "
        "gate has passed before allowing the move; no phase that is neither verified (done) "
        "nor explicitly skipped may be jumped over, and a hard-gate pass only covers the "
        "commit it validated — a moved HEAD reopens the phase for re-verification."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Pipeline task ID.",
            },
            "phase": {
                "type": "string",
                "enum": PHASES,
                "description": "Target phase to transition to.",
            },
        },
        "required": ["task_id", "phase"],
    },
}

RECORD_EVIDENCE_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_record_evidence",
    "description": (
        "Record evidence at the current pipeline phase gate. Evidence is used to verify "
        "that a gate passes before transitioning to the next phase."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Pipeline task ID.",
            },
            "phase": {
                "type": "string",
                "enum": PHASES,
                "description": "Phase this evidence belongs to.",
            },
            "type": {
                "type": "string",
                "enum": [
                    "file",
                    "constraint",
                    "approach",
                    "verdict",
                    "test",
                    "lint",
                    "review",
                    "test-suite",
                    "documentation",
                ],
                "description": "Evidence type.",
            },
            "key": {
                "type": "string",
                "description": (
                    "Short identifier for this evidence (e.g. 'auth-service', 'lint-pass')."
                ),
            },
            "value": {
                "type": "string",
                "description": "Description of what was found or done.",
            },
            "status": {
                "type": "string",
                "enum": ["pass", "fail", "pending"],
                "description": "pass = gate met, fail = gate blocked, pending = not yet checked.",
            },
        },
        "required": ["task_id", "phase", "type", "key", "value", "status"],
    },
}

VERIFY_GATE_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_verify_gate",
    "description": (
        "Verify whether all conditions for the current phase's gate have been met. "
        "Returns pass/fail with details on missing evidence. For CODE-layer changes at "
        "the qa phase the no-mistakes hard gate decides; in_progress=true means a run "
        "is already active for this HEAD — re-verify later, do not start another."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Pipeline task ID.",
            },
            "phase": {
                "type": "string",
                "enum": PHASES,
                "description": "Phase whose gate to verify.",
            },
        },
        "required": ["task_id", "phase"],
    },
}

STATUS_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_status",
    "description": (
        "Show the current pipeline state: which phase is active, which gates have passed, "
        "and evidence summary."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Pipeline task ID. If omitted, lists all active pipelines.",
            },
        },
    },
}

RECOVER_SCHEMA: Dict[str, Any] = {
    "name": "pipeline_recover",
    "description": (
        "Handle a pipeline failure by retrying, skipping the failed phase, "
        "or escalating to the user."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Pipeline task ID.",
            },
            "strategy": {
                "type": "string",
                "enum": ["retry", "skip", "escalate"],
                "description": (
                    "retry = re-run the current phase, skip = skip this phase and proceed "
                    "(REFUSED at the qa phase for CODE-layer changes unless the no-mistakes "
                    "hard gate passes for the current HEAD — then the phase is marked done), "
                    "escalate = surface to user."
                ),
            },
            "error_message": {
                "type": "string",
                "description": "Description of the error encountered.",
            },
        },
        "required": ["task_id", "strategy"],
    },
}


def _enforce_hard_gate(pipeline: Dict[str, Any], task_id: str) -> Dict[str, Any] | None:
    """Invoke the no-mistakes hard gate for CODE-layer changes.

    Returns a dict with the gate result, or None if the gate was not invoked
    (no repo_path configured — pipeline_init refuses that for code-layer
    changes). The caller treats None like any non-pass outcome: refused, never
    a self-reported fallback.

    Fail-closed: every non-pass outcome — "unavailable" (no-mistakes not
    installed, not initialized, or no gate in the repo), failed, running,
    error — has passed=False and is refused by the caller; there is no
    self-reported fallback.
    """
    repo_path = pipeline.get("repo_path", "")
    if not repo_path:
        logger.warning(
            "hard_gate: CODE-layer change but no repo_path set for task %s — "
            "gate not invoked",
            task_id,
        )
        return None

    description = pipeline.get("description", task_id)

    logger.info("hard_gate: invoking no-mistakes for task %s in %s", task_id, repo_path)

    # Skip push/pr/ci — Hermes/David decides when to create PRs.
    # The gate validates code quality (review/test/lint), not PR mechanics.
    result = run_hard_gate(
        repo_path=repo_path,
        intent=description,
        skip_steps=["push", "pr", "ci"],
    )

    return result.to_dict()


def _hard_gate_evidence(gate_result: Dict[str, Any]) -> Dict[str, Any]:
    """Evidence entry recorded when the no-mistakes hard gate passes.

    Carries the commit the gate validated so a later transition can tell
    whether the pass still applies to the repository's HEAD.
    """
    return {
        "type": "test-suite",
        "key": "no-mistakes-hard-gate",
        "value": gate_result["details"],
        "status": "pass",
        "timestamp": time.time(),
        "hard_gate": True,
        "head": gate_result.get("head"),
        "worktree_digest": gate_result.get("worktree_digest"),
    }


def _validated_head(phase_data: Dict[str, Any]) -> Optional[str]:
    """Commit the most recent hard-gate pass recorded for a phase validated, if any."""
    for ev in reversed(phase_data.get("evidence", [])):
        if ev.get("hard_gate"):
            return ev.get("head")
    return None


def _validated_digest(phase_data: Dict[str, Any]) -> Optional[str]:
    """Working-tree digest recorded with the phase's most recent hard-gate pass."""
    for ev in reversed(phase_data.get("evidence", [])):
        if ev.get("hard_gate"):
            return ev.get("worktree_digest")
    return None


def _stale_gate_evidence(evidence: list, head: Optional[str]) -> list:
    """Hard-gate entries recorded for a commit other than *head*.

    Only entries whose head and *head* are both known can be judged stale;
    a headless entry is never treated as stale.
    """
    if not head:
        return []
    return [
        e
        for e in evidence
        if e.get("hard_gate") and e.get("head") and not _heads_match(e["head"], head)
    ]


def _unbound_gate_evidence(evidence: list) -> list:
    """Hard-gate entries that carry no commit, so the HEAD binding cannot see them."""
    return [e for e in evidence if e.get("hard_gate") and not e.get("head")]


def _mark_phase_done(pipeline: Dict[str, Any], phase: str, phase_data: Dict[str, Any]) -> None:
    """Mark a phase done; a pipeline whose last phase is done is completed, not active."""
    phase_data["status"] = "done"
    if phase == PHASES[-1]:
        pipeline["status"] = "completed"


def _record_gate_pass(
    pipeline: Dict[str, Any], phase: str, phase_data: Dict[str, Any], gate_result: Dict[str, Any]
) -> None:
    """Record a hard-gate pass for the current commit, replacing evidence recorded
    for another commit or without one."""
    evidence = phase_data.setdefault("evidence", [])
    for ev in _stale_gate_evidence(evidence, gate_result.get("head")):
        evidence.remove(ev)
    if gate_result.get("head"):
        for ev in _unbound_gate_evidence(evidence):
            evidence.remove(ev)
    if not any(e.get("hard_gate") for e in evidence):
        evidence.append(_hard_gate_evidence(gate_result))
    _mark_phase_done(pipeline, phase, phase_data)


def _revoke_stale_pass(task_id: str, phase: Optional[str]) -> None:
    """Reopen a phase whose recorded pass no longer holds.

    Called when the gate now fails, is unavailable or is still running for the
    current state: a stale ``done`` must not be transitionable, whatever the
    evidence says. The evidence is kept for the record. No-op when the phase is
    not done or carries no hard-gate pass.
    """
    if not phase:
        return
    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return
        phase_data = pipeline["phases"].get(phase)
        if not phase_data or phase_data["status"] != "done":
            return
        if any(e.get("hard_gate") for e in phase_data.get("evidence", [])):
            phase_data["status"] = "active"


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


def handle_init(args: Dict[str, Any], **_ctx: Any) -> str:
    """Initialize a pipeline run."""
    task_id = args["task_id"]
    description = args.get("description", "")
    skip_phases = args.get("skip_phases", [])
    change_layer = args.get("change_layer") or ""
    repo_path = args.get("repo_path", "")

    if not change_layer:
        return json.dumps(
            {
                "success": False,
                "task_id": task_id,
                "error": (
                    "change_layer is required: declare code, config, prompt or skill — "
                    "the qa hard gate only fires for code"
                ),
            }
        )

    if change_layer not in CHANGE_LAYERS:
        return json.dumps(
            {
                "success": False,
                "task_id": task_id,
                "error": (
                    f"change_layer must be one of {', '.join(CHANGE_LAYERS)} — "
                    f"got '{change_layer}'"
                ),
            }
        )

    if change_layer == "code" and not repo_path:
        return json.dumps(
            {
                "success": False,
                "task_id": task_id,
                "error": (
                    "change_layer=code requires repo_path "
                    "(the no-mistakes hard gate needs a repository)"
                ),
            }
        )

    if change_layer == "code" and "qa" in skip_phases:
        return json.dumps(
            {
                "success": False,
                "task_id": task_id,
                "error": (
                    "skip_phases cannot include qa for a CODE-layer change — "
                    "the no-mistakes hard gate is mandatory"
                ),
            }
        )

    with _pipelines_lock:
        existing = _pipelines.get(task_id)
        if existing and existing.get("status") == "active":
            return json.dumps(
                {
                    "success": False,
                    "task_id": task_id,
                    "error": (
                        f"pipeline {task_id} is already active at phase "
                        f"'{existing['current_phase']}'; use a new task_id"
                    ),
                }
            )
        _pipelines[task_id] = {
            "task_id": task_id,
            "description": description,
            "current_phase": "research",
            "phases": {p: {"status": "pending", "evidence": []} for p in PHASES},
            "skip_phases": skip_phases,
            "change_layer": change_layer,
            "repo_path": repo_path,
            "created_at": time.time(),
            "updated_at": time.time(),
            "status": "active",
        }
        # Mark skip phases as done
        for sp in skip_phases:
            if sp in _pipelines[task_id]["phases"]:
                _pipelines[task_id]["phases"][sp]["status"] = "skipped"
        # Find first non-skipped phase
        for p in PHASES:
            if p not in skip_phases:
                _pipelines[task_id]["current_phase"] = p
                _pipelines[task_id]["phases"][p]["status"] = "active"
                break

    return json.dumps(
        {
            "success": True,
            "task_id": task_id,
            "current_phase": _pipelines[task_id]["current_phase"],
            "message": f"Pipeline initialized for task {task_id}",
        }
    )


def handle_transition(args: Dict[str, Any], **_ctx: Any) -> str:
    """Transition to the next phase."""
    task_id = args["task_id"]
    target = args["phase"]

    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return json.dumps(
                {
                    "success": False,
                    "error": f"Pipeline {task_id} not found. Call pipeline_init first.",
                }
            )

        current = pipeline["current_phase"]
        if pipeline["phases"].get(current, {}).get("status") not in ("done", "skipped"):
            return json.dumps(
                {
                    "success": False,
                    "error": (
                        f"Cannot transition from '{current}' to '{target}': "
                        "current phase gate not passed. Verify the gate first."
                    ),
                    "current_phase": current,
                }
            )

        # Validate phase order
        if _phase_index(target) <= _phase_index(current):
            return json.dumps(
                {
                    "success": False,
                    "error": f"Cannot go backward from '{current}' to '{target}'.",
                    "current_phase": current,
                }
            )

        if pipeline["phases"].get(target, {}).get("status") == "skipped":
            return json.dumps(
                {
                    "success": False,
                    "error": f"Phase '{target}' was skipped. Cannot transition to a skipped phase.",
                    "current_phase": current,
                }
            )

        stepping_over = PHASES[_phase_index(current) + 1 : _phase_index(target)]
        for between in stepping_over:
            between_status = pipeline["phases"][between]["status"]
            if between_status not in ("skipped", "done"):
                return json.dumps(
                    {
                        "success": False,
                        "error": (
                            f"Cannot jump over '{between}' (status={between_status}) — only a "
                            f"verified (done) or skipped phase can be stepped over; "
                            f"verify its gate first."
                        ),
                        "current_phase": current,
                    }
                )

        # A hard-gate pass only covers the commit it validated. If HEAD moved
        # since, the phase is no longer verified: reopen it instead of letting
        # unvalidated commits through. The stale evidence is kept for the record.
        for bound_phase in [current] + [
            p for p in stepping_over if pipeline["phases"][p]["status"] == "done"
        ]:
            if pipeline.get("change_layer") != "code" or not pipeline.get("repo_path"):
                continue
            phase_evidence = pipeline["phases"][bound_phase]
            validated = _validated_head(phase_evidence)
            now_head = _current_head(pipeline["repo_path"]) if validated else None
            if validated and not _heads_match(validated, now_head):
                phase_evidence["status"] = "active"
                return json.dumps(
                    {
                        "success": False,
                        "error": (
                            f"{bound_phase} was validated at {validated} but HEAD is now "
                            f"{now_head or 'unknown'} — re-verify the gate for the new commit"
                        ),
                        "current_phase": current,
                        "validated_head": validated,
                        "current_head": now_head,
                    }
                )
            # Same for uncommitted edits: HEAD did not move, but the working
            # tree is no longer what the gate validated.
            validated_digest = _validated_digest(phase_evidence)
            if validated_digest:
                now_digest = _worktree_digest(pipeline["repo_path"])
                if now_digest and now_digest != validated_digest:
                    phase_evidence["status"] = "active"
                    return json.dumps(
                        {
                            "success": False,
                            "error": (
                                f"{bound_phase} was validated with a different working tree "
                                f"({validated_digest[:12]} vs {now_digest[:12]}) — commit or "
                                f"revert the uncommitted edits, then re-verify"
                            ),
                            "current_phase": current,
                            "validated_digest": validated_digest,
                            "current_digest": now_digest,
                        }
                    )

        pipeline["current_phase"] = target
        pipeline["phases"][target]["status"] = "active"
        pipeline["status"] = "active"
        pipeline["updated_at"] = time.time()

    return json.dumps(
        {
            "success": True,
            "task_id": task_id,
            "previous_phase": current,
            "current_phase": target,
            "message": f"Transitioned to '{target}'",
        }
    )


def handle_record_evidence(args: Dict[str, Any], **_ctx: Any) -> str:
    """Record evidence at a gate."""
    task_id = args["task_id"]
    phase = args["phase"]
    evidence = {
        "type": args["type"],
        "key": args["key"],
        "value": args["value"],
        "status": args["status"],
        "timestamp": time.time(),
    }

    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return json.dumps({"success": False, "error": f"Pipeline {task_id} not found."})

        if phase not in pipeline["phases"]:
            return json.dumps({"success": False, "error": f"Unknown phase '{phase}'."})

        ev_list = pipeline["phases"][phase]["evidence"]
        for ev in ev_list:
            if (
                ev.get("hard_gate")
                and ev["key"] == evidence["key"]
                and ev["type"] == evidence["type"]
            ):
                return json.dumps(
                    {
                        "success": False,
                        "task_id": task_id,
                        "phase": phase,
                        "error": (
                            "hard-gate evidence is read-only; "
                            "it can only be produced by the gate itself"
                        ),
                    }
                )

        # Replace existing evidence with same key, or append
        replaced = False
        for i, ev in enumerate(ev_list):
            if ev["key"] == evidence["key"] and ev["type"] == evidence["type"]:
                ev_list[i] = evidence
                replaced = True
                break
        if not replaced:
            ev_list.append(evidence)

        pipeline["updated_at"] = time.time()

    return json.dumps(
        {
            "success": True,
            "task_id": task_id,
            "phase": phase,
            "evidence_key": args["key"],
            "status": args["status"],
        }
    )


def handle_verify_gate(args: Dict[str, Any], **_ctx: Any) -> str:
    """Verify that a phase gate has passed."""
    task_id = args["task_id"]
    phase = args["phase"]

    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return json.dumps({"success": False, "error": f"Pipeline {task_id} not found."})

        if phase not in pipeline["phases"]:
            return json.dumps({"success": False, "error": f"Unknown phase '{phase}'."})

        if pipeline["phases"][phase]["status"] == "skipped":
            return json.dumps(
                {
                    "success": True,
                    "task_id": task_id,
                    "phase": phase,
                    "passed": True,
                    "message": f"Phase '{phase}' was skipped.",
                    "evidence_count": 0,
                }
            )
        needs_hard_gate = phase == "qa" and pipeline.get("change_layer") == "code"

    # ── HARD GATE ENFORCEMENT (Option B) ────────────────────────────
    # For CODE-layer changes at the qa phase, the gate shells out to
    # no-mistakes as a real executor. The LLM cannot bypass this — the
    # code independently verifies that tests/lint/review actually pass.
    # This is the difference between Option A (guidance) and Option B
    # (enforcement): the gate call lives in the code, not in the LLM's
    # discretion. It runs outside the in-memory lock (slow, external) so a
    # concurrent status/recover call is not blocked behind it.
    gate_result = _enforce_hard_gate(pipeline, task_id) if needs_hard_gate else None

    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return json.dumps({"success": False, "error": f"Pipeline {task_id} not found."})

        phase_data = pipeline["phases"][phase]

        # Evidence is required: at least one evidence with status="pass"
        evidence = phase_data.get("evidence", [])
        passed_items = [e for e in evidence if e.get("status") == "pass"]
        failed_items = [e for e in evidence if e.get("status") == "fail"]
        pending = [e for e in evidence if e.get("status") == "pending"]

        all_pass = len(evidence) > 0 and len(failed_items) == 0 and len(pending) == 0

        if needs_hard_gate and gate_result is None:
            if phase_data["status"] == "done":
                phase_data["status"] = "active"
            return json.dumps(
                {
                    "success": True,
                    "task_id": task_id,
                    "phase": phase,
                    "passed": False,
                    "message": (
                        "HARD GATE UNAVAILABLE — code-layer change without repo_path; "
                        "the no-mistakes gate cannot run"
                    ),
                    "evidence_count": len(evidence),
                    "bypassed": False,
                }
            )

        if gate_result is not None:
            # A pass on record does not survive a gate that now fails or is
            # still running for the current HEAD: reopen the phase so the
            # stale 'done' cannot be transitioned on, whatever the evidence.
            if phase_data["status"] == "done" and not gate_result["passed"]:
                phase_data["status"] = "active"
            if gate_result["outcome"] == "running":
                # A run is already active for this HEAD — not a failure. The
                # caller must re-verify later, never start a second run.
                return json.dumps(
                    {
                        "success": True,
                        "task_id": task_id,
                        "phase": phase,
                        "passed": False,
                        "in_progress": True,
                        "hard_gate": gate_result,
                        "message": f"HARD GATE IN PROGRESS — {gate_result['details']}",
                        "evidence_count": len(evidence),
                        "bypassed": False,
                    }
                )
            if not gate_result["passed"]:
                # Hard gate FAILED — refuse the transition regardless of
                # self-reported evidence. This is non-bypassable.
                return json.dumps(
                    {
                        "success": True,
                        "task_id": task_id,
                        "phase": phase,
                        "passed": False,
                        "hard_gate": gate_result,
                        "message": f"HARD GATE FAILED — no-mistakes enforcement "
                        f"refuses transition. {gate_result['details']}",
                        "evidence_count": len(evidence),
                        "bypassed": False,
                    }
                )
            # Hard gate PASSED — record it as evidence and allow transition.
            # A concurrent call that already completed this phase for the same
            # commit must not get a second copy; a pass for a newer commit
            # replaces the evidence recorded for the old one.
            _record_gate_pass(pipeline, phase, phase_data, gate_result)
            return json.dumps(
                {
                    "success": True,
                    "task_id": task_id,
                    "phase": phase,
                    "passed": True,
                    "hard_gate": gate_result,
                    "message": f"HARD GATE PASSED — no-mistakes enforcement "
                    f"confirmed. {gate_result.get('details', '')[:200]}",
                    "evidence_count": len(evidence),
                }
            )
        # ── END HARD GATE ────────────────────────────────────────────────

        if all_pass:
            _mark_phase_done(pipeline, phase, phase_data)

        return json.dumps(
            {
                "success": True,
                "task_id": task_id,
                "phase": phase,
                "passed": all_pass,
                "message": "All evidence checks passed"
                if all_pass
                else (
                    f"{len(failed_items)} failed, {len(pending)} pending, "
                    f"{len(passed_items)} passed"
                ),
                "evidence_count": len(evidence),
                "passed_count": len(passed_items),
                "failed_count": len(failed_items),
                "pending_count": len(pending),
            }
        )


def handle_status(args: Dict[str, Any], **_ctx: Any) -> str:
    """Show pipeline status."""
    task_id = args.get("task_id", "")

    with _pipelines_lock:
        if task_id:
            pipeline = _pipelines.get(task_id)
            if not pipeline:
                return json.dumps({"success": False, "error": f"Pipeline {task_id} not found."})

            result = {
                "task_id": pipeline["task_id"],
                "description": pipeline["description"],
                "current_phase": pipeline["current_phase"],
                "status": pipeline["status"],
                "phases": {},
            }
            for p, data in pipeline["phases"].items():
                result["phases"][p] = {
                    "status": data["status"],
                    "evidence_count": len(data.get("evidence", [])),
                    "passed_count": len(
                        [e for e in data.get("evidence", []) if e.get("status") == "pass"]
                    ),
                }
            return json.dumps({"success": True, "pipeline": result})
        else:
            # List all pipelines
            summary = {}
            for tid, p in _pipelines.items():
                summary[tid] = {
                    "description": p["description"][:80],
                    "current_phase": p["current_phase"],
                    "status": p["status"],
                }
            return json.dumps({"success": True, "pipelines": summary, "count": len(summary)})


def handle_recover(args: Dict[str, Any], **_ctx: Any) -> str:
    """Handle a pipeline failure.

    B2: ``strategy="skip"`` must never bypass the no-mistakes hard gate. For a
    CODE-layer change at the ``qa`` phase, skip is only honoured when the gate
    actually passes for the current HEAD (then the phase is marked *done*, not
    skipped); otherwise the call is refused and the caller must retry or
    escalate. Skipping earlier phases remains allowed (they are guidance).
    """
    task_id = args["task_id"]
    strategy = args["strategy"]

    # The hard gate shells out to no-mistakes (slow, external) — do it outside
    # the in-memory lock so a concurrent status call is not blocked behind it.
    # The phase observed here is re-validated under the second lock before
    # anything is applied: a gate verdict only holds for the phase it gated.
    gate_result = None
    observed_phase = None
    if strategy == "skip":
        with _pipelines_lock:
            pipeline = _pipelines.get(task_id)
            observed_phase = pipeline["current_phase"] if pipeline else None
            layer = pipeline.get("change_layer", "") if pipeline else ""
        if pipeline and observed_phase == "qa" and layer == "code":
            gate_result = _enforce_hard_gate(pipeline, task_id)
            if gate_result is not None and gate_result["outcome"] == "running":
                _revoke_stale_pass(task_id, observed_phase)
                return json.dumps(
                    {
                        "success": False,
                        "task_id": task_id,
                        "strategy": strategy,
                        "phase": observed_phase,
                        "in_progress": True,
                        "error": (
                            f"HARD GATE IN PROGRESS — {gate_result['details']} "
                            f"Re-verify later; do not start another run."
                        ),
                        "hard_gate": gate_result,
                        "bypassed": False,
                    }
                )
            if gate_result is None or not gate_result["passed"]:
                _revoke_stale_pass(task_id, observed_phase)
                return json.dumps(
                    {
                        "success": False,
                        "task_id": task_id,
                        "strategy": strategy,
                        "phase": observed_phase,
                        "error": (
                            f"Cannot skip '{observed_phase}' for a CODE-layer change: "
                            f"the no-mistakes hard gate has not passed. Use strategy='retry' "
                            f"(fix, then re-verify) or 'escalate'."
                        ),
                        "hard_gate": gate_result,
                        "bypassed": False,
                    }
                )

    gate_field = {"hard_gate": gate_result} if gate_result is not None else {}
    with _pipelines_lock:
        pipeline = _pipelines.get(task_id)
        if not pipeline:
            return json.dumps({"success": False, "error": f"Pipeline {task_id} not found."})

        current = pipeline["current_phase"]

        if strategy == "retry":
            pipeline["phases"][current]["status"] = "active"
            pipeline["phases"][current]["evidence"] = []
            pipeline["status"] = "active"
            msg = f"Retrying phase '{current}'"
        elif strategy == "skip":
            if current != observed_phase:
                return json.dumps(
                    {
                        "success": False,
                        "task_id": task_id,
                        "strategy": strategy,
                        "phase": current,
                        "error": (
                            f"Phase moved from '{observed_phase}' to '{current}' while the hard "
                            f"gate was running; nothing changed — re-issue"
                        ),
                        **gate_field,
                        "bypassed": False,
                    }
                )
            phase_data = pipeline["phases"][current]
            # A phase completed for an older commit is not done for this one: a
            # fresh pass replaces the stale evidence instead of being a no-op.
            stale = _stale_gate_evidence(phase_data["evidence"], (gate_result or {}).get("head"))
            if phase_data["status"] in ("done", "skipped") and not stale:
                if (
                    gate_result is not None
                    and gate_result.get("head")
                    and _unbound_gate_evidence(phase_data["evidence"])
                ):
                    _record_gate_pass(pipeline, current, phase_data, gate_result)
                return json.dumps(
                    {
                        "success": True,
                        "task_id": task_id,
                        "strategy": strategy,
                        "phase": current,
                        "message": f"'{current}' already done",
                        **gate_field,
                    }
                )
            if gate_result is not None and gate_result["passed"]:
                # Gate passed for this HEAD: qa is DONE (verified), not skipped.
                _record_gate_pass(pipeline, current, phase_data, gate_result)
                msg = f"Hard gate passed for '{current}' — phase marked done (not skipped)"
            else:
                phase_data["status"] = "skipped"
                msg = f"Skipped phase '{current}'"
            next_p = _next_phase(current)
            if next_p:
                pipeline["current_phase"] = next_p
                pipeline["phases"][next_p]["status"] = "active"
                pipeline["status"] = "active"
            else:
                pipeline["status"] = "completed"
        else:  # escalate
            pipeline["status"] = "blocked"
            msg = f"Escalated — pipeline blocked at '{current}'"

        pipeline["updated_at"] = time.time()

    return json.dumps(
        {
            "success": True,
            "task_id": task_id,
            "strategy": strategy,
            "phase": current,
            "message": msg,
            **gate_field,
        }
    )
