"""no-mistakes hard gate — real executor enforcement for CODE-layer changes.

This module shells out to `no-mistakes axi run` and parses the TOON output to
determine a real pass/fail. Before starting a run it reads `no-mistakes axi
status` and attaches to an existing run for the repo's HEAD instead of
duplicating it (see `_existing_run_status`). It is called by
pipeline_verify_gate / pipeline_recover for the qa phase when the change is
CODE-layer, making the gate a CODE-side enforcement point that the LLM cannot
bypass by self-reporting evidence.

The gate is per-repo serialized via an in-process lock to prevent concurrent
no-mistakes runs from colliding on .no-mistakes/ on-disk state (finding G3
from the Option 1.5 critic review).

The gate is fail-closed: any outcome other than a pass (failed, running,
"unavailable", error — see `run_hard_gate`) has passed=False and makes the
caller refuse the transition or skip. There is no self-reported fallback for
a CODE-layer qa gate, and a pass is trusted only when every step in
REQUIRED_GATE_STEPS completed, whether the run was attached to or freshly
started.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("hermes_mpm.hard_gate")

# Per-repo serialization: prevents two concurrent pipeline tasks from
# colliding on the same .no-mistakes/ on-disk state.
_repo_locks: dict[str, threading.Lock] = {}
_repo_locks_guard = threading.Lock()

# Pin the no-mistakes version we've tested against. A mismatch warns but
# does not block — the CLI surface is stable across patch releases.
_PINNED_VERSION_PREFIX = "v1.35"

# Gate outcomes that mean "the gate decided: pass". `checks-passed` is emitted
# while the CI monitor step is still watching the PR (status: running) — the
# decision is already final, only the post-merge monitoring is not.
PASSING_OUTCOMES = ("passed", "checks-passed")

# Steps a run must have completed before its pass is trusted, whether the run
# was attached to or freshly started. A run started with a weaker --skip set
# (e.g. a manual `axi run --skip review,test`) did not enforce the gate.
REQUIRED_GATE_STEPS = ("review", "test", "document", "lint")

# Lines that carry no signal and must never mask a real error (B6).
_NOISE_LINE = re.compile(
    r"new version of no-mistakes is available|no-mistakes update|^\s*$"
)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_TOON_TABLE_HEADER = re.compile(r"^\w+\[\d*\]\{[^}]*\}:$")


def _repo_lock(repo_path: str) -> threading.Lock:
    """Return a process-wide lock for a given repo path."""
    with _repo_locks_guard:
        if repo_path not in _repo_locks:
            _repo_locks[repo_path] = threading.Lock()
        return _repo_locks[repo_path]


@dataclass
class GateResult:
    """Structured result of a hard gate invocation."""

    passed: bool
    outcome: str  # "passed", "failed", "running", "unavailable", "error"
    run_id: Optional[str]
    details: str
    steps: dict[str, str]  # step_name -> status
    head: Optional[str] = None  # commit the run validated, when reported
    # Working-tree state the pass was bound to (see _worktree_digest), so a
    # transition can refuse uncommitted edits made after the pass.
    worktree_digest: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "outcome": self.outcome,
            "run_id": self.run_id,
            "details": self.details,
            "steps": self.steps,
            "head": self.head,
            "worktree_digest": self.worktree_digest,
        }


def _check_no_mistakes_available() -> tuple[bool, str]:
    """Check if no-mistakes binary is installed and version is compatible.

    Returns (available, message).
    """
    binary = shutil.which("no-mistakes")
    if not binary:
        return False, "no-mistakes binary not found in PATH"

    try:
        result = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        version_output = (result.stdout + result.stderr).strip()
        if _PINNED_VERSION_PREFIX not in version_output:
            logger.warning(
                "no-mistakes version mismatch: expected %s*, got %s",
                _PINNED_VERSION_PREFIX,
                version_output,
            )
        return True, version_output
    except Exception as exc:
        return False, f"no-mistakes version check failed: {exc}"


def _check_repo_initialized(repo_path: str) -> bool:
    """Check if the repo has a no-mistakes gate initialized."""
    # no-mistakes creates a "no-mistakes" git remote when init has been run
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "no-mistakes"],
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _parse_toon_status(output: str) -> GateResult:
    """Parse TOON output from `no-mistakes axi run` or `axi status`.

    The TOON format uses key:value pairs. The critical fields are:
      status: completed | failed | running
      outcome: passed | checks-passed | failed
      id: <run_id>
      head: <commit>
      steps[9]{step,status,findings,duration_ms}:
        intent,completed,0,3
        rebase,completed,0,69
        ...

    Decision rule (B6): the OUTCOME decides. `passed` / `checks-passed` pass
    regardless of `status` — `checks-passed` + `status: running` only means
    the CI monitor is still watching the PR after the gate already decided.
    `status: running` with no outcome is reported as outcome="running" (a
    distinct non-terminal state) so the caller can wait instead of starting a
    duplicate run.
    """
    lines = output.strip().split("\n")
    run_id: Optional[str] = None
    head: Optional[str] = None
    status = "unknown"
    outcome = "unknown"
    steps: dict[str, str] = {}

    in_steps = False
    for line in lines:
        stripped = line.strip()

        # Detect steps section start
        if stripped.startswith("steps[") and stripped.endswith(":"):
            in_steps = True
            continue

        # Steps section ends at a non-indented line or a new key:
        if in_steps:
            if not line.startswith(" ") and not line.startswith("\t"):
                in_steps = False
            elif stripped == "" or _TOON_TABLE_HEADER.match(stripped):
                in_steps = False
            else:
                parts = stripped.split(",")
                if len(parts) >= 2 and ":" not in stripped:
                    steps[parts[0]] = parts[1]
                    continue

        if stripped.startswith("id:"):
            run_id = stripped.split(":", 1)[1].strip().strip('"')
        elif stripped.startswith("head:"):
            head = stripped.split(":", 1)[1].strip().strip('"')
        elif stripped.startswith("status:"):
            status = stripped.split(":", 1)[1].strip().strip('"')
        elif stripped.startswith("outcome:"):
            outcome = stripped.split(":", 1)[1].strip().strip('"')

    steps_txt = ", ".join(f"{k}={v}" for k, v in steps.items())
    failed = outcome == "failed" or status == "failed"

    def _result(passed: bool, result_outcome: str, details: str) -> GateResult:
        return GateResult(
            passed=passed,
            outcome=result_outcome,
            run_id=run_id,
            details=details,
            steps=steps,
            head=head,
        )

    if outcome in PASSING_OUTCOMES and not failed:
        return _result(
            True,
            "passed",
            f"no-mistakes run {run_id} {outcome} (status={status}, head={head}). "
            f"Steps: {steps_txt}",
        )
    if failed:
        return _result(False, "failed", f"no-mistakes run {run_id} FAILED. Steps: {steps_txt}")
    if status == "running":
        # `axi status` prints no `outcome:` while the CI monitor step is still
        # watching the PR. If every enforced quality step has already completed,
        # the gate has decided — only post-merge monitoring remains (the same
        # state `axi run` reports as outcome=checks-passed).
        if not _unverified_steps(steps):
            return _result(
                True,
                "passed",
                f"no-mistakes run {run_id} checks-passed (status=running — CI monitor only, "
                f"head={head}). Steps: {steps_txt}",
            )
        active = next((k for k, v in steps.items() if v in ("running", "fixing")), None)
        return _result(
            False,
            "running",
            f"no-mistakes run {run_id} still running (head={head}"
            f"{f', active step: {active}' if active else ''}) — re-verify later, "
            f"do not start another run",
        )
    return _result(
        False, "error", f"no-mistakes returned unexpected status={status} outcome={outcome}"
    )


def _strip_noise(text: str) -> str:
    """Drop ANSI codes and the update notice so a real error is never masked (B6)."""
    text = _ANSI.sub("", text or "")
    kept = [ln for ln in text.splitlines() if not _NOISE_LINE.search(ln)]
    return "\n".join(kept).strip()


def _current_head(repo_path: str) -> Optional[str]:
    """Short HEAD of the repo, or None (detached/unknown)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def _worktree_digest(repo_path: str) -> Optional[str]:
    """Digest of the repo's uncommitted state, or None when git is unavailable.

    Why: a pass bound to the commit alone does not catch edits made *after*
    the pass without a commit — HEAD does not move, so a transition would
    accept a working tree the gate never validated. Hashing
    ``git status --porcelain`` together with ``git diff HEAD`` captures both
    untracked and modified files; the digest is recorded with the pass and
    compared at transition time.
    """
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=10,
        )
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=20,
        )
    except Exception:
        return None
    if status.returncode != 0:
        return None
    h = hashlib.sha256()
    h.update(status.stdout.encode("utf-8", "replace"))
    h.update(b"\0")
    h.update(diff.stdout.encode("utf-8", "replace"))
    return h.hexdigest()


def _heads_match(a: Optional[str], b: Optional[str]) -> bool:
    """True when both are known and one is a prefix of the other (short vs long sha)."""
    if not a or not b:
        return False
    return a.startswith(b) or b.startswith(a)


def _unverified_steps(steps: dict[str, str]) -> list[str]:
    """Required gate steps a run did not complete, as 'name=status' entries.

    A pass is trusted on exactly the same terms whether the run was attached
    to or freshly started: every required step must report 'completed'.
    """
    return [
        f"{step}={steps.get(step, 'missing')}"
        for step in REQUIRED_GATE_STEPS
        if steps.get(step) != "completed"
    ]


def _attachable(existing: GateResult) -> bool:
    """Whether an existing run for this HEAD may be attached to.

    A running run is awaited, not duplicated; a passed run is trusted only
    when every required gate step completed, on the same terms as a fresh run.
    """
    return existing.outcome == "running" or (
        existing.outcome == "passed" and not _unverified_steps(existing.steps)
    )


def _existing_run_status(repo_path: str) -> Optional[GateResult]:
    """Read `no-mistakes axi status` for the repo's current HEAD without starting a run.

    Why (B6): a gate that already passed for this HEAD must be accepted as-is;
    a run in progress for this HEAD must be awaited, not duplicated.
    What: Returns a GateResult for the existing run when its head matches the
    repo's HEAD (outcome passed/failed/running), else None.
    Test: mocked `axi status` output with a matching/non-matching head.
    """
    try:
        result = subprocess.run(
            ["no-mistakes", "axi", "status"],
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=30,
        )
    except Exception:
        return None
    combined = _strip_noise(result.stdout) + "\n" + _strip_noise(result.stderr)
    if "run:" not in combined or "status:" not in combined:
        return None
    parsed = _parse_toon_status(combined)
    if parsed.outcome == "error" and not parsed.run_id:
        return None
    if not _heads_match(parsed.head, _current_head(repo_path)):
        return None
    return parsed


def run_hard_gate(
    repo_path: str,
    intent: str,
    skip_steps: Optional[list[str]] = None,
    timeout: int = 600,
) -> GateResult:
    """Run no-mistakes as a real executor gate; bind every pass to the repo state.

    A pass is only meaningful for the state it validated, so a passing result
    is always bound before it is returned: ``head`` is backfilled from the repo
    when the TOON output carried none, and ``worktree_digest`` is recorded so
    a later transition can refuse uncommitted edits made after the pass.
    """
    result = _run_hard_gate_inner(repo_path, intent, skip_steps, timeout)
    if result.passed:
        if not result.head:
            result.head = _current_head(repo_path)
        result.worktree_digest = _worktree_digest(repo_path)
    return result


def _run_hard_gate_inner(
    repo_path: str,
    intent: str,
    skip_steps: Optional[list[str]] = None,
    timeout: int = 600,
) -> GateResult:
    """Run no-mistakes as a real executor gate.

    Args:
        repo_path: Absolute path to the git repository to validate.
        intent: What the change accomplishes (passed as --intent to axi run).
        skip_steps: Pipeline steps to skip (e.g. ["push", "pr", "ci"]).
        timeout: Maximum seconds to wait for the run to complete.

    Returns:
        GateResult with structured pass/fail and step details. Before a run is
        started, an existing run for the repo's HEAD is attached to
        (`_existing_run_status`): a passed run with every required step
        completed is returned as-is, a running one as outcome="running" with
        passed=False. The same attach is attempted after a lock wait or a
        client timeout. A pass with a required step not completed is
        downgraded to outcome="failed".

    The callers (pipeline_verify_gate / pipeline_recover) use .passed to
    determine whether the gate transition or skip is allowed; every other
    outcome — failed, running, "unavailable" (no-mistakes not installed, not
    initialized, or no gate in the repo), error — has passed=False and is
    refused. The pipeline does not fall back to self-reported evidence.
    """
    # 1. Check availability
    available, version_msg = _check_no_mistakes_available()
    if not available:
        return GateResult(
            passed=False,
            outcome="unavailable",
            run_id=None,
            details=f"no-mistakes unavailable: {version_msg}",
            steps={},
        )

    # 2. Check repo initialization
    if not _check_repo_initialized(repo_path):
        return GateResult(
            passed=False,
            outcome="unavailable",
            run_id=None,
            details=f"Repo {repo_path} has no no-mistakes gate. Run 'no-mistakes init' first.",
            steps={},
        )

    # 3. Serialize per-repo
    lock = _repo_lock(repo_path)
    if not lock.acquire(timeout=timeout):
        existing = _existing_run_status(repo_path)
        if existing is not None and _attachable(existing):
            logger.info(
                "hard_gate: repo lock for %s timed out but run %s is %s — attaching",
                repo_path,
                existing.run_id,
                existing.outcome,
            )
            return existing
        details = (
            f"Could not acquire repo lock for {repo_path} within {timeout}s — "
            f"another no-mistakes run may be in progress."
        )
        if existing is not None and existing.outcome == "passed":
            details += (
                f" Latest run {existing.run_id} for this HEAD is passed but unenforced "
                f"({', '.join(_unverified_steps(existing.steps))})."
            )
        return GateResult(
            passed=False,
            outcome="error",
            run_id=None,
            details=details,
            steps={},
        )

    try:
        # 4. Attach to an existing run for this HEAD before starting a new one (B6).
        #    A passed run with every required step completed is returned as-is; a
        #    running one is reported as "running" so the caller re-verifies instead
        #    of spawning a duplicate review. Anything else (failed, errored, or
        #    passed with a weaker skip set) is re-run so a transient failure can
        #    be re-validated.
        existing = _existing_run_status(repo_path)
        if existing is not None:
            if _attachable(existing):
                logger.info(
                    "hard_gate: attaching to existing run %s for %s — outcome=%s",
                    existing.run_id, repo_path, existing.outcome,
                )
                return existing
            logger.info(
                "hard_gate: previous run %s for this HEAD ended %s; starting a fresh run",
                existing.run_id, existing.outcome,
            )

        # 5. Run no-mistakes axi run
        cmd = [
            "no-mistakes",
            "axi",
            "run",
            "--intent",
            intent,
            "--yes",
        ]
        if skip_steps:
            cmd.extend(["--skip", ",".join(skip_steps)])

        logger.info("hard_gate: running no-mistakes in %s: %s", repo_path, " ".join(cmd))

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=repo_path,
            timeout=timeout,
        )

        # 6. Parse output — TOON goes to stdout; keep stderr too, with the
        #    update notice and ANSI codes stripped so a real start failure is
        #    never masked by "A new version is available" (B6).
        stripped_out = _strip_noise(result.stdout)
        stripped_err = _strip_noise(result.stderr)
        combined = stripped_out or stripped_err or "(no output)"

        gate_result = _parse_toon_status(combined)

        # If the run failed to start (parse returned error with no run_id),
        # surface the real reason from both streams.
        if gate_result.outcome == "error" and not gate_result.run_id:
            error_detail = "\n".join(part for part in (stripped_out, stripped_err) if part)
            gate_result.details = f"no-mistakes run failed to start: {error_detail[:800]}"

        # A pass that skipped (or never reported) a required step did not
        # enforce the gate, whichever --skip set the run was started with.
        unverified = _unverified_steps(gate_result.steps) if gate_result.passed else []
        if unverified:
            gate_result = GateResult(
                passed=False,
                outcome="failed",
                run_id=gate_result.run_id,
                details=(
                    f"no-mistakes run {gate_result.run_id} reported passed but required "
                    f"steps were not completed: {', '.join(unverified)}"
                ),
                steps=gate_result.steps,
                head=gate_result.head,
            )

        logger.info(
            "hard_gate: result for %s — passed=%s outcome=%s run_id=%s",
            repo_path,
            gate_result.passed,
            gate_result.outcome,
            gate_result.run_id,
        )

        return gate_result

    except subprocess.TimeoutExpired:
        existing = _existing_run_status(repo_path)
        if existing is not None and _attachable(existing):
            logger.info(
                "hard_gate: client timed out after %ss but run %s for %s is %s — attaching",
                timeout,
                existing.run_id,
                repo_path,
                existing.outcome,
            )
            return existing
        details = f"no-mistakes run timed out after {timeout}s in {repo_path}"
        if existing is not None and existing.outcome == "passed":
            details += (
                f" Latest run {existing.run_id} for this HEAD is passed but unenforced "
                f"({', '.join(_unverified_steps(existing.steps))})."
            )
        return GateResult(
            passed=False,
            outcome="error",
            run_id=None,
            details=details,
            steps={},
        )
    except Exception as exc:
        return GateResult(
            passed=False,
            outcome="error",
            run_id=None,
            details=f"no-mistakes run exception: {exc}",
            steps={},
        )
    finally:
        lock.release()
