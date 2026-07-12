"""no-mistakes hard gate — real executor enforcement for CODE-layer changes.

This module shells out to `no-mistakes axi run` and parses the TOON output to
determine a real pass/fail. It is called by pipeline_verify_gate / pipeline_transition
for the qa phase when the change is CODE-layer, making the gate a CODE-side
enforcement point that the LLM cannot bypass by self-reporting evidence.

The gate is per-repo serialized via a file lock to prevent concurrent
no-mistakes runs from colliding on .no-mistakes/ on-disk state (finding G3
from the Option 1.5 critic review).

If no-mistakes is not installed, not initialized, or the repo has no
no-mistakes gate, the hard gate returns a structured "unavailable" result
rather than blocking — the pipeline falls back to self-reported evidence.
This fallback does NOT apply to CB#8-governed changes (those HALT).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("hermes_mpm.hard_gate")

# Per-repo serialization: prevents two concurrent pipeline tasks from
# colliding on the same .no-mistakes/ on-disk state.
_repo_locks: dict[str, threading.Lock] = {}
_repo_locks_guard = threading.Lock()

# Pin the no-mistakes version we've tested against. A mismatch warns but
# does not block — the CLI surface is stable across patch releases.
_PINNED_VERSION_PREFIX = "v1.35"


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
    outcome: str  # "passed", "failed", "unavailable", "error"
    run_id: Optional[str]
    details: str
    steps: dict[str, str]  # step_name -> status

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "outcome": self.outcome,
            "run_id": self.run_id,
            "details": self.details,
            "steps": self.steps,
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
      outcome: passed | failed
      id: <run_id>
      steps[9]{step,status,findings,duration_ms}:
        intent,completed,0,3
        rebase,completed,0,69
        ...
    """
    lines = output.strip().split("\n")
    run_id: Optional[str] = None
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
            elif stripped == "":
                in_steps = False
            else:
                parts = stripped.split(",")
                if len(parts) >= 2 and not ":" in stripped:
                    steps[parts[0]] = parts[1]
                    continue

        if stripped.startswith("id:"):
            run_id = stripped.split(":", 1)[1].strip().strip('"')
        elif stripped.startswith("status:"):
            status = stripped.split(":", 1)[1].strip().strip('"')
        elif stripped.startswith("outcome:"):
            outcome = stripped.split(":", 1)[1].strip().strip('"')

    passed = outcome == "passed" and status == "completed"
    failed = outcome == "failed" or status == "failed"

    if passed:
        return GateResult(
            passed=True,
            outcome="passed",
            run_id=run_id,
            details=f"no-mistakes run {run_id} completed with outcome: passed. "
            f"Steps: {', '.join(f'{k}={v}' for k, v in steps.items())}",
            steps=steps,
        )
    elif failed:
        return GateResult(
            passed=False,
            outcome="failed",
            run_id=run_id,
            details=f"no-mistakes run {run_id} FAILED. "
            f"Steps: {', '.join(f'{k}={v}' for k, v in steps.items())}",
            steps=steps,
        )
    else:
        return GateResult(
            passed=False,
            outcome="error",
            run_id=run_id,
            details=f"no-mistakes returned unexpected status={status} outcome={outcome}",
            steps=steps,
        )


def run_hard_gate(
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
        GateResult with structured pass/fail and step details.

    The caller (pipeline_verify_gate) uses .passed to determine whether
    the gate transition is allowed. If no-mistakes is unavailable, the
    result is outcome="unavailable" with passed=False — the caller decides
    whether to fall back to self-reported evidence or HALT.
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
        return GateResult(
            passed=False,
            outcome="error",
            run_id=None,
            details=f"Could not acquire repo lock for {repo_path} within {timeout}s — "
            f"another no-mistakes run may be in progress.",
            steps={},
        )

    try:
        # 4. Run no-mistakes axi run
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

        # 5. Parse output — combine stdout and stderr since TOON goes to stdout
        # but error details may go to stderr
        combined = result.stdout
        if result.returncode != 0 and not combined.strip():
            combined = result.stderr

        gate_result = _parse_toon_status(combined)

        # If the run failed to start (parse returned error with no run_id),
        # check if it's a transient error
        if gate_result.outcome == "error" and not gate_result.run_id:
            error_detail = result.stderr.strip() or result.stdout.strip()
            gate_result.details = f"no-mistakes run failed to start: {error_detail[:500]}"

        logger.info(
            "hard_gate: result for %s — passed=%s outcome=%s run_id=%s",
            repo_path,
            gate_result.passed,
            gate_result.outcome,
            gate_result.run_id,
        )

        return gate_result

    except subprocess.TimeoutExpired:
        return GateResult(
            passed=False,
            outcome="error",
            run_id=None,
            details=f"no-mistakes run timed out after {timeout}s in {repo_path}",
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
