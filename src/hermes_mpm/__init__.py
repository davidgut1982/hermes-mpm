"""hermes-mpm — multi-agent profile management plugin for Hermes.

Why: Centralizes "which archetype / tier handles this" for a Hermes install.
v0.1 is a loadable skeleton: real profile loading + ``hermes mpm list-profiles``,
with stub routing/orchestrator/intent capabilities the next task fills in.
What: ``register(ctx)`` is the entry-point hub. It reads plugin config from the
``hermes_mpm`` namespace, then wires each capability in its own try/except so an
unknown hook on an older core can never block plugin load (mirrors the
hermes-diagnostics pattern).
Test: Import this module, call register(<fake ctx recording calls>); assert it
registers a CLI command "mpm", a "pre_llm_call" hook, the
"hermes_mpm_orchestrate" tool, and the "pm_orchestrator" skill, without raising.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from . import cli, intent, lore_gate, orchestrator, runs_db, stock
from . import pipeline as mpm_pipeline
from .gate.tighten import coerce_tasks

logger = logging.getLogger("hermes_mpm")

CONFIG_NAMESPACE = "hermes_mpm"

# Default run-retention when ``plugins.entries.hermes_mpm.runs.retention_days``
# is unset. 30 days keeps recent history queryable without unbounded growth.
DEFAULT_RETENTION_DAYS = 30

# Retention captured at register() time so the LAZY startup-maintenance path
# (which fires from a hook, after register has returned) has the operator's value
# without re-reading config on a hot hook. Defaults until register() resolves it.
_RUNS_RETENTION_DAYS = DEFAULT_RETENTION_DAYS

# Once-per-process latch for the startup crash-sweep + retention purge. The
# gateway sets _HERMES_GATEWAY=1 only AFTER plugin register() runs (run.py), so a
# register-time guard always misses and the sweep never fires. Instead we run it
# LAZILY from the first hook of the gateway turn, exactly once, guarded by this
# flag + lock (double-checked). CLI/dashboard never set the env, so they never
# sweep — preserving the cross-process data-corruption fix.
_startup_maintenance_done = False
_startup_maintenance_lock = threading.Lock()

# Maps the engine's child_status vocabulary (from the subagent_stop hook and the
# async-complete marker) onto our terminal run statuses. Anything finished but
# unrecognized is treated as ``failed`` — a completed-but-unclassified run is not
# a success, so we fail closed.
_CHILD_STATUS_MAP = {
    "completed": runs_db.STATUS_DONE,
    "success": runs_db.STATUS_DONE,
    "done": runs_db.STATUS_DONE,
    "error": runs_db.STATUS_FAILED,
    "failed": runs_db.STATUS_FAILED,
    "spawn_failed": runs_db.STATUS_FAILED,
    "interrupted": runs_db.STATUS_FAILED,
    "timed_out": runs_db.STATUS_TIMED_OUT,
    "timeout": runs_db.STATUS_TIMED_OUT,
    "crashed": runs_db.STATUS_CRASHED,
}

# Parser for the async-delegation completion marker re-injected as a user
# message (see tools/process_registry._format_async_delegation). The header
# carries the delegation_id; a later line carries the Status. We also read the
# "Original goal:" line to correlate back to the start row (subagent_start does
# NOT carry the delegation_id).
_ASYNC_MARKER_PREFIX = "[ASYNC DELEGATION COMPLETE — deleg_"
_RE_DELEG_ID = re.compile(r"\[ASYNC DELEGATION COMPLETE — (deleg_[0-9a-f]+)\]")
_RE_ASYNC_STATUS = re.compile(r"^Status:\s*(\S+)", re.MULTILINE)
_RE_ASYNC_GOAL = re.compile(r"^Original goal:\s*(.+)$", re.MULTILINE)
# Duration appears inline on the Status line, e.g. "… Duration: 12s". Captured so
# async runs record a duration like sync runs do (which get duration_ms from the
# subagent_stop hook). Bare seconds only — the marker never emits sub-second.
_RE_ASYNC_DURATION = re.compile(r"Duration:\s*(\d+)\s*s", re.IGNORECASE)


def _parse_async_duration_ms(msg: str) -> int | None:
    """Parse the ``Duration: Ns`` field from an async-complete marker → ms.

    Why: Async runs are closed by the pre_llm_call fallback (not subagent_stop),
    so without parsing the marker they'd show no duration while sync runs do. This
    surfaces the wall-clock the engine already printed in the marker.
    What: Returns the integer seconds from ``Duration: <N>s`` × 1000, or None when
    the field is absent/malformed (record_end then leaves duration_ms NULL).
    Test: ``test_async_complete_handler_parses_duration`` (5s → 5000).
    """
    m = _RE_ASYNC_DURATION.search(msg or "")
    if not m:
        return None
    try:
        return int(m.group(1)) * 1000
    except (TypeError, ValueError):
        return None


def _map_child_status(child_status) -> str:
    """Map an engine child_status onto our terminal run status (fail-closed).

    Why: subagent_stop and the async marker speak the engine's vocabulary
    (completed/error/timed_out/…); the DB stores our normalized statuses.
    What: Case-insensitive lookup in _CHILD_STATUS_MAP; unknown/None → 'failed'.
    Test: ``test_status_mapping_table``.
    """
    if not child_status:
        return runs_db.STATUS_FAILED
    return _CHILD_STATUS_MAP.get(str(child_status).strip().lower(), runs_db.STATUS_FAILED)


def _make_subagent_start_handler():
    """Build the subagent_start hook → record_start (running row).

    Why: Every spawned child (sync OR async) fires subagent_start; this is where a
    run becomes durable. Must never raise into the engine — a tracking failure
    cannot be allowed to break a delegation.
    What: Returns handler(**kw) that records a running row keyed by
    child_session_id (run_id), run_type='subagent'. Wraps everything in
    try/except that logs+swallows.
    Test: ``test_subagent_start_handler_creates_running`` +
    ``test_subagent_start_handler_swallows_db_error``.
    """

    def handler(**kw) -> None:
        # Lazy once-per-process startup sweep+purge (gateway only). Whichever hook
        # fires first in the gateway turn runs it; the latch no-ops the rest. Never
        # raises (the function swallows internally) — defensive belt below too.
        try:
            _maybe_run_startup_maintenance()
        except Exception:  # never break a delegation
            pass
        try:
            run_id = kw.get("child_session_id")
            if not run_id:
                return  # nothing to key on — skip cleanly
            # Prefer a REAL profile/archetype key if the engine ever provides one.
            # LIMITATION (verified 2026-07 against hermes-current
            # tools/delegate_tool.py): the engine's subagent_start emission
            # (_build_child_agent, ~L1431) passes ONLY child_role=effective_role —
            # it does NOT forward the resolved ``profile_name`` local (which it
            # otherwise stashes as ``child.profile`` for pre_llm_call routing).
            # So today ``child_role`` ('leaf'/'orchestrator') is the only signal
            # available here and profile falls back to it. Recording the true
            # archetype needs either an engine change (add child_profile=profile_name
            # to that hook call) or a different capture point — the tool_request
            # profile-injector sees args["profile"] but on the PARENT side before the
            # child session_id exists, so it is not cleanly correlatable to this run
            # without a racy parent-keyed global (deliberately avoided). The lookup
            # below is future-proof: the day the engine forwards the profile, it is
            # recorded with zero further plugin changes.
            profile = (
                kw.get("child_profile")
                or kw.get("profile")
                or kw.get("archetype")
                or kw.get("child_role")  # fallback: engine does not expose profile yet
            )
            runs_db.record_start(
                run_id=str(run_id),
                parent_session_id=kw.get("parent_session_id"),
                role=kw.get("child_role"),
                profile=profile,
                goal=kw.get("child_goal"),
                started_at=int(time.time()),
                run_type="subagent",
            )
        except Exception as exc:  # never break a delegation
            logger.debug("mpm-runs: subagent_start tracking failed (ignored): %s", exc)

    handler.__name__ = "hermes_mpm_runs_subagent_start"
    return handler


def _make_subagent_stop_handler():
    """Build the subagent_stop hook → record_end (close the run).

    Why: Closes sync (and any stop-firing) runs with their mapped terminal status
    so they stop counting as in-flight. Async children do NOT fire this — they are
    closed by the async-complete fallback below.
    What: Returns handler(**kw) that maps child_status and UPDATEs the run by
    child_session_id. Logs+swallows on error.
    Test: ``test_subagent_stop_handler_closes_with_mapped_status`` +
    ``test_subagent_stop_handler_swallows_db_error``.
    """

    def handler(**kw) -> None:
        try:
            run_id = kw.get("child_session_id")
            if not run_id:
                return
            runs_db.record_end(
                run_id=str(run_id),
                status=_map_child_status(kw.get("child_status")),
                ended_at=int(time.time()),
                duration_ms=kw.get("duration_ms"),
                summary=kw.get("child_summary"),
            )
        except Exception as exc:
            logger.debug("mpm-runs: subagent_stop tracking failed (ignored): %s", exc)

    handler.__name__ = "hermes_mpm_runs_subagent_stop"
    return handler


def _make_async_complete_handler():
    """Build the pre_llm_call fallback that closes ASYNC runs.

    Why: VERIFIED against tools/delegate_tool.py + tools/async_delegation.py —
    background (fire-and-forget) children do NOT fire subagent_stop. Their result
    re-enters the turn as a user message ``[ASYNC DELEGATION COMPLETE — deleg_…]``.
    Without this handler those runs would be falsely marked ``crashed`` by the
    next restart sweep. This closes them when the marker arrives.
    What: Returns handler(**kw); if user_message starts with the async marker,
    parse delegation_id + Status + Original goal, find the matching running run
    (by delegation_id, else by goal), and record_end it. Always returns None
    (never alters the turn). Logs+swallows on error.
    Test: ``test_async_complete_handler_closes_run_by_goal`` +
    ``test_async_complete_handler_ignores_non_marker``.
    """

    def handler(**kw):
        # Lazy once-per-process startup sweep+purge (gateway only). pre_llm_call
        # fires on every turn, so if subagent_start hasn't run yet this closes the
        # window. The latch no-ops once done. Never raises into the engine.
        try:
            _maybe_run_startup_maintenance()
        except Exception:
            pass
        try:
            msg = (kw.get("user_message") or "").lstrip()
            if not msg.startswith(_ASYNC_MARKER_PREFIX):
                return None
            m_id = _RE_DELEG_ID.search(msg)
            delegation_id = m_id.group(1) if m_id else None
            m_status = _RE_ASYNC_STATUS.search(msg)
            status = _map_child_status(m_status.group(1) if m_status else None)
            m_goal = _RE_ASYNC_GOAL.search(msg)
            goal = m_goal.group(1).strip() if m_goal else None

            # Correlate to the start row: delegation_id is most precise, but
            # subagent_start does not carry it, so fall back to goal match.
            run_id = None
            if delegation_id:
                run_id = runs_db.find_running_by_delegation(delegation_id)
            if not run_id and goal:
                run_id = runs_db.find_running_by_goal(goal)
            if not run_id:
                return None
            runs_db.record_end(
                run_id=run_id,
                status=status,
                ended_at=int(time.time()),
                duration_ms=_parse_async_duration_ms(msg),
            )
            # Stamp the delegation_id onto the row for cross-ref if it wasn't set
            # at start (the common case — start has no delegation_id).
            if delegation_id:
                runs_db._write(
                    "UPDATE runs SET delegation_id = ? WHERE run_id = ?",
                    (delegation_id, run_id),
                )
        except Exception as exc:
            logger.debug("mpm-runs: async-complete tracking failed (ignored): %s", exc)
        return None

    handler.__name__ = "hermes_mpm_runs_async_complete"
    return handler


def _coerce_result_dict(result) -> dict | None:
    """Best-effort coerce a tool result into a dict, else None.

    Why: post_tool_call delivers ``delegate_task``'s result as either a JSON
    string (the common case — delegate_tool returns ``json.dumps(...)``) or a
    pre-parsed dict, depending on the call path. The stamping logic needs a dict
    and must never raise on a malformed/odd-typed result.
    What: Returns the dict unchanged; json.loads a str and returns it only if it
    parses to a dict; returns None for anything else or on parse failure.
    Test: ``test_post_tool_call_swallows_malformed_result_and_db_error`` (str/int/
    missing) + the background-dispatch tests (str and dict forms).
    """
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _is_background_dispatch(data: dict) -> bool:
    """True iff a delegate_task result represents a background (async) dispatch.

    Why: Only direct ``delegate_task(background=True)`` produces an async run that
    needs delegation_id correlation; a SYNC result closes via subagent_stop and
    must be left alone. The async result (delegate_tool.py) carries
    ``delegation_id`` plus ``mode == "background"`` / ``status == "dispatched"``.
    What: Returns True when a non-empty ``delegation_id`` is present AND
    (mode == 'background' OR status == 'dispatched'). Sync results lack the id.
    Test: background tests stamp; ``test_post_tool_call_ignores_sync_delegate_result``.
    """
    if not data.get("delegation_id"):
        return False
    return data.get("mode") == "background" or data.get("status") == "dispatched"


def _dispatch_goals(data: dict, args: dict | None) -> list[str]:
    """Goals a background delegate_task result refers to, as a list.

    Why: the stock v1.1.1 ``delegate_task`` returns ``{"status": "dispatched",
    "mode": "background", "delegation_id": ..., "goals": [...]}`` — a LIST keyed
    ``goals`` (one per task, ``agent/subagents/batch.py``) — while the v0.18
    shape carried a single ``goal``. Reading only ``goal`` left every v1.1.1
    background run un-stamped (observed live 2027-01-01: 58 rows, 0 stamped).
    What: ``data["goal"]`` (non-empty str) -> [it]; ``data["goals"]`` -> the
    non-empty str items; else the original call's ``args``: each
    ``tasks[i]["goal"]`` (``tasks`` as a list OR a JSON-array string, the way
    stock v1.1.1 recovers a string batch) or ``args["goal"]``. Never raises.
    Test: ``test_post_tool_call_stamps_v11_background_result_with_goals_list``,
    ``test_post_tool_call_falls_back_to_json_string_tasks_in_args``.
    """
    goal = data.get("goal")
    if isinstance(goal, str) and goal.strip():
        return [goal]
    goals = data.get("goals")
    if isinstance(goals, list):
        picked = [g for g in goals if isinstance(g, str) and g.strip()]
        if picked:
            return picked
    if isinstance(args, dict):
        tasks = coerce_tasks(args.get("tasks"))
        if tasks:
            picked = [
                t["goal"]
                for t in tasks
                if isinstance(t, dict) and isinstance(t.get("goal"), str) and t["goal"].strip()
            ]
            if picked:
                return picked
        goal = args.get("goal")
        if isinstance(goal, str) and goal.strip():
            return [goal]
    return []


def _make_post_tool_call_handler():
    """Build the post_tool_call hook → stamp delegation_id onto the async run rows.

    Why: For a direct ``delegate_task(background=True)``, subagent_start creates
    the run row (delegation_id NULL) and then delegate_task returns and fires this
    SYNCHRONOUS post_tool_call carrying the delegation_id. Stamping it onto the
    row lets the later async-complete marker close the run by EXACT delegation_id
    rather than fragile goal-text matching (which breaks on truncation / shared
    goals). Must never raise into the engine — post_tool_call is observational.
    What: Returns handler(**kw); for tool_name == 'delegate_task' it coerces the
    result to a dict and, if it is a background dispatch, calls
    runs_db.stamp_delegation_id(goal, delegation_id) for EVERY goal the dispatch
    refers to (v1.1.1 ``goals`` list, v0.18 ``goal``, else the call's args).
    Sync results / other tools / malformed results are no-ops. Logs+swallows on error.
    Test: ``test_post_tool_call_*`` in test_runs_hooks.py.
    """

    def handler(**kw) -> None:
        try:
            if kw.get("tool_name") != "delegate_task":
                return
            data = _coerce_result_dict(kw.get("result"))
            if not data or not _is_background_dispatch(data):
                return  # sync dispatch / not a dispatch → subagent_stop closes it
            delegation_id = data.get("delegation_id")
            if not delegation_id:
                return
            args = kw.get("args") if isinstance(kw.get("args"), dict) else None
            for goal in _dispatch_goals(data, args):
                runs_db.stamp_delegation_id(str(goal), str(delegation_id))
        except Exception as exc:  # never break the turn — observational hook
            logger.debug("mpm-runs: post_tool_call stamping failed (ignored): %s", exc)

    handler.__name__ = "hermes_mpm_runs_post_tool_call"
    return handler


def _extract_tool_call_count(kw: dict) -> int:
    """Resolve the assistant tool-call count for a post_api_request turn.

    Why: The batch signal is "how many tool calls did the assistant emit this
    turn" (>1 = parallel batch). The engine passes ``assistant_tool_call_count``
    (verified in agent/conversation_loop.py), but we extract defensively so a core
    that only carries the raw tool-call list still yields a count — a missing/odd
    field must degrade to 0 (recorded as nothing), never raise.
    What: Returns int(assistant_tool_call_count) when present and coercible; else
    len(assistant_tool_calls) when that is a sized collection; else 0.
    Test: ``test_post_api_request_derives_count_from_tool_calls_when_count_absent``
    + the count==0 / swallow tests.
    """
    raw = kw.get("assistant_tool_call_count")
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0
    calls = kw.get("assistant_tool_calls")
    try:
        return len(calls) if calls is not None else 0
    except TypeError:
        return 0


def _make_post_api_request_handler():
    """Build the post_api_request hook → batch telemetry (turn + per-run).

    Why: Per-turn tool-call counts are the trustworthy parallelism signal. This
    hook fires once per LLM response for the MAIN agent AND every subagent, so it
    is the single place that captures "is batching happening?" durably. It must
    never raise into the engine — telemetry can never break a turn.
    What: Returns handler(**kw) that extracts the tool-call count + session_id +
    turn_id + api_request_id + model. When count >= 1 it records the global
    turn-level signal (record_turn_batch, keyed by api_request_id) AND folds it
    into the matching running run (record_run_turn, correlated by
    session_id == run_id). count == 0 records nothing (no batch signal). A missing
    api_request_id (no PK) is skipped cleanly. All errors are logged+swallowed.
    Test: ``test_post_api_request_*`` in test_runs_hooks.py.
    """

    def handler(**kw) -> None:
        try:
            count = _extract_tool_call_count(kw)
            if count < 1:
                return  # a 0-tool turn carries no batch signal
            session_id = kw.get("session_id") or ""
            api_request_id = kw.get("api_request_id")
            if not api_request_id:
                return  # no PK to key the turn row on — skip cleanly
            # Capture the LLM call latency the engine measured for this turn
            # (api_duration is SECONDS; store ms) so the ~10s inter-turn gap can be
            # split into model time (llm_ms) vs tool time (gap - llm_ms) — the data
            # needed to aim latency work at the bigger half.
            api_duration = kw.get("api_duration")
            llm_ms = (
                int(api_duration * 1000)
                if isinstance(api_duration, (int, float))
                else None
            )
            # D3: record the turn-level signal AND fold it into the matching
            # running run in ONE transaction (was two separate writes). The fold
            # is gated INSIDE record_turn_and_fold on the turn being NEWLY recorded
            # (INSERT OR IGNORE), so a duplicate hook fire (same api_request_id)
            # never double-counts turn_count; it is a no-op for the main agent
            # (session_id matches no run row) and for unknown/ended runs.
            runs_db.record_turn_and_fold(
                turn_id=kw.get("turn_id"),
                api_request_id=str(api_request_id),
                session_id=session_id,
                model=kw.get("model"),
                tool_call_count=count,
                llm_ms=llm_ms,
                ts=int(time.time()),
            )
        except Exception as exc:  # never break a turn — telemetry is observational
            logger.debug("mpm-runs: post_api_request telemetry failed (ignored): %s", exc)

    handler.__name__ = "hermes_mpm_runs_post_api_request"
    return handler


SKILL_NAME = "pm_orchestrator"
_SKILL_PATH = Path(__file__).resolve().parent / "skills" / "pm_orchestrator" / "SKILL.md"


def _read_config(ctx) -> dict:
    """Best-effort read of this plugin's config namespace.

    Why: The routing/tier config lives at the TOP-LEVEL ``hermes_mpm`` block
    (``tiers``, ``openrouter``, ``profile_tier_map`` …), while the review-gate
    config lives under ``plugins.entries.hermes_mpm`` (host convention for
    plugin-entry config). Routing must read the top-level block or it silently
    falls back to DEFAULT_TIERS (ignoring the operator's z.ai tier remap). We
    merge both, top-level winning, so routing sees its tiers AND the gate keeps
    its entry-scoped keys.
    What: Returns ``{**plugins.entries.hermes_mpm, **hermes_mpm}`` (top-level
    wins), or {} when neither exists. Never fails load if config is absent.
    Test: a config with top-level ``hermes_mpm.tiers.strong.model == glm-5.2``
    yields a cfg whose ``tiers['strong']['model'] == 'glm-5.2'``.
    """
    try:
        from hermes_cli.config import cfg_get, load_config

        config = load_config()
        entry = cfg_get(config, "plugins", "entries", CONFIG_NAMESPACE, default={})
        top = cfg_get(config, CONFIG_NAMESPACE, default={})
        merged: dict = {}
        if isinstance(entry, dict):
            merged.update(entry)
        if isinstance(top, dict):
            merged.update(top)
        return merged
    except Exception as exc:  # never block load on config read
        logger.debug("hermes-mpm: config read skipped: %s", exc)
        return {}


def _runs_retention_days(cfg: dict) -> int:
    """Resolve run-retention days from the merged plugin config.

    Why: Operators need to bound run history without code changes; this reads
    ``plugins.entries.hermes_mpm.runs.retention_days`` (surfaced into the merged
    cfg under the ``runs`` key) with a 30-day default.
    What: Returns cfg['runs']['retention_days'] as an int, or DEFAULT_RETENTION_DAYS
    when absent/invalid. A non-positive value disables purging (handled by purge_old).
    Test: ``test_runs_retention_days_reads_config`` + default fallback test.
    """
    try:
        runs_cfg = cfg.get("runs") if isinstance(cfg, dict) else None
        if isinstance(runs_cfg, dict) and "retention_days" in runs_cfg:
            return int(runs_cfg["retention_days"])
    except (TypeError, ValueError):
        pass
    return DEFAULT_RETENTION_DAYS


def _maybe_run_startup_maintenance() -> None:
    """Run the gateway startup crash-sweep + retention purge exactly once, lazily.

    Why: register() runs in EVERY process (gateway, ``hermes mpm runs`` CLI,
    dashboard) BEFORE the gateway sets _HERMES_GATEWAY=1 (run.py sets it after
    plugins load), so a register-time env guard always misses and the durability
    sweep never fires. Deferring it to the first hook of a real turn lets the env
    be set by then; the latch makes every later hook a no-op. CLI/dashboard never
    set the env, so they never sweep — preserving the cross-process fix that stops
    them from marking the live gateway's in-flight runs ``crashed``.
    What: Fast-returns if already done. Returns without sweeping when
    _HERMES_GATEWAY != "1". Otherwise takes the lock, re-checks the latch
    (double-checked locking), runs sweep_orphaned + purge_old, logs the counts at
    INFO, swallows any error, and latches done in a ``finally`` so a failure never
    retry-loops on every hook.
    Test: ``test_maybe_startup_maintenance_*`` in test_runs_hooks.py — gateway runs
    once (second call no-op), non-gateway never sweeps, DB error is swallowed +
    latched, and two concurrent threads sweep EXACTLY once.
    """
    global _startup_maintenance_done
    if _startup_maintenance_done:
        return
    # CLI/dashboard never sweep — only the gateway (which sets this at runtime) may.
    if os.environ.get("_HERMES_GATEWAY") != "1":
        return
    with _startup_maintenance_lock:
        if _startup_maintenance_done:  # double-checked: another thread won the race
            return
        try:
            now = int(time.time())
            orphaned = runs_db.sweep_orphaned(now, os.getpid())
            purged = runs_db.purge_old(_RUNS_RETENTION_DAYS, now)
            purged_turns = runs_db.purge_old_turn_batches(_RUNS_RETENTION_DAYS, now)
            logger.info(
                "mpm-runs: startup maintenance — %d orphaned marked crashed, "
                "%d runs purged, %d turn-batches purged",
                orphaned,
                purged,
                purged_turns,
            )
        except Exception as exc:  # never raise into the engine from a hook
            logger.warning("mpm-runs: startup maintenance failed (ignored): %s", exc)
        finally:
            # Latch even on failure so a broken DB doesn't retry-sweep every hook.
            _startup_maintenance_done = True


# Concise decomposition instruction injected as user-message context every turn.
# Kept as a module constant so tests can read it without instantiating the hook.
# Length target: <200 tokens. Do NOT add examples here — the SKILL.md has them.
_DECOMPOSE_HINT: str = (
    "[MPM] You are an orchestrator. DELEGATE substantive work to the matching specialist"
    " via hermes_mpm_orchestrate instead of doing it inline -- each subtask names a"
    " `profile`: a configured delegation option that sets the child's model, instructions"
    " and toolsets. One specialist task -> one subtask; several INDEPENDENT tasks -> batch"
    " them in ONE call for parallel fan-out. Route by profile: code/implement/refactor/audit->"
    "engineer; diagnose failures or tracebacks->debugger; web/news/current/arxiv/fetch/extract->"
    "search; our KB/notes/lore->kb; services/cluster/deploy->ops; proxmox/prometheus->homelab;"
    " file ops or OCR->files; email->mail; scheduling/calendar events->calendar;"
    " git/PRs->version-control; build an MCP server->mcp-builder."
    " If you call delegate_task directly, set `option` on each entry of `tasks` to the"
    " matching specialist. Only names offered by the tool's enum exist; if none fits, or"
    " delegate_task offers no `option`, omit it. Otherwise never delegate substantive work"
    " without one."
    " For a search subtask, put the actual query in its `context` so the child searches"
    " the live web with its own tools, not training data."
    " Handle inline ONLY when the turn is trivial conversation, a clarifying question,"
    " or reformatting content already in front of you -- or when the user explicitly"
    " says to do it yourself. When the user says 'do it'/'go ahead'/'lore it' about"
    " the immediately-preceding topic, act on that topic (delegate it if it is"
    " substantive)."
)

# Compact, leaf-appropriate batching hint injected on subagent/leaf turns.
# A leaf CANNOT delegate or orchestrate, so this carries NO PM/orchestration
# framing (unlike _DECOMPOSE_HINT) — it only tells the leaf to parallelize its
# OWN independent tool calls. Kept as a module constant so tests can assert on
# it without instantiating the hook. Length target: <80 tokens.
_LEAF_BATCH_HINT: str = (
    "[MPM] If your task needs several INDEPENDENT lookups or commands (e.g. "
    "multiple package/version checks, multiple file reads, multiple searches), "
    "issue them as PARALLEL tool calls in a SINGLE response rather than one at a "
    "time, running each distinct lookup EXACTLY ONCE — do not re-call a tool with "
    "arguments you have already used, and once you have all the results, stop and "
    "report rather than repeating calls. Only serialize when a later call "
    "genuinely depends on an earlier call's result."
)

# Always-on AXI cheatsheet — injected into every non-subagent turn as system context.
# These are lightweight shell CLIs (not MCP servers). Run them via the terminal tool.
# Target: ~200-300 tokens. Verified invocations only (from --help output).
_AXI_CHEATSHEET: str = (
    "[AXI TOOLS — run via terminal/shell, NOT MCP]\n"
    "These replace the heavy MCP servers. Use them for all web search and KB ops.\n"
    "ORIENT BEFORE ACTING: if unsure of a command's flags, run `<tool> --help` or "
    "`<tool> <subcommand> --help` FIRST. Never retry the same command with permuted "
    "flag syntax — read the help instead. A permission/authorization error (403) is "
    "NOT fixed by retrying; stop.\n\n"
    "WEB SEARCH (for current info, news, URLs — always use these, not training data):\n"
    '  tavily-axi search "<query>" [--limit N] [--depth basic|advanced] [--include-answer]\n'
    '  exa-axi search "<query>" [--limit N] [--type auto|text|url]\n'
    "  exa-axi similar <url>  # find pages similar to a URL\n\n"
    "KNOWLEDGE BASE (Lore — stored project/config knowledge):\n"
    '  lore-axi kb-search "<query>" [--hybrid] [--limit 20]\n'
    "  lore-axi kb-add <topic> <title> <content>\n"
    "  lore-axi kb-get <id>\n\n"
    "GITHUB (flag -R/--repo <owner/name> goes AFTER the command; space or = form):\n"
    "  gh-axi pr view 42 -R owner/name   # also: --repo=owner/name\n"
    "  gh-axi pr <list|view|create|edit|close|merge|comment|review|diff|reopen|ready> [n]\n"
    "  gh-axi issue list / repo ...\n"
    '  pr close has NO --comment flag: gh-axi pr comment <n> --body "..." then pr close <n>\n'
    "  Before a MUTATING action (close/merge/edit/delete) confirm write/triage on the repo "
    "(you own davidgut1982/* forks; NousResearch/* is read-only upstream). A 403 / "
    '"does not have the correct permissions" is non-retryable.\n\n'
    "CLUSTER OPS (read-only status):\n"
    "  cluster-ops-axi dashboard\n"
    "  cluster-ops-axi service <host> <unit>\n"
    "  cluster-ops-axi exec <host> <command>\n\n"
    "OTHER:\n"
    "  weather-axi current <lat> <lon> | forecast <lat> <lon> [--days N]  "
    "(two UNQUOTED args, e.g. `weather-axi current 42.3147 -88.4487`; never pass 'home')\n"
    "  ocr-axi image <path> | pdf-text <path>\n\n"
    "ROUTING: web/news/current events → tavily-axi or exa-axi; "
    "stored knowledge → lore-axi kb-search; ops → cluster-ops-axi."
)


def _make_decompose_hint_hook():
    """Build the pre_llm_call hook that injects parallel-decomposition guidance.

    Why: The skills toolset is disabled in default sessions so the pm_orchestrator
    SKILL.md never surfaces in the system prompt — the model therefore never learns
    to auto-decompose multi-part requests into parallel sub-agents. This hook
    injects a concise decomposition hint as user-message context on every turn
    (the only channel available to plugins without breaking the prompt-cache
    prefix). The hint tells the model: batch independent subtasks into one
    hermes_mpm_orchestrate call instead of serializing them.
    What: Returns a ``pre_llm_call`` callback that returns
    ``{"context": _DECOMPOSE_HINT}`` on parent/PM turns so the engine appends it
    to the current turn's user message. On subagent/leaf turns it does NOT leak
    the PM hint — instead it clears any captured agent and injects the compact
    ``_LEAF_BATCH_HINT`` (a leaf cannot orchestrate, so it only gets guidance to
    parallelize its own independent tool calls).
    Test: call hook(platform="cli", user_message="x") → dict with "context" key
    containing "hermes_mpm_orchestrate"; call hook(platform="subagent", ...) →
    dict with "context" containing the leaf batch guidance (no orchestration
    language).
    """

    def hint_hook(**kw) -> dict | None:
        platform = (kw.get("platform") or "").lower()
        # Subagent/leaf turns: a child cannot delegate or orchestrate, so the
        # PM-centric _DECOMPOSE_HINT is wrong here. Still clear any captured agent
        # so a child turn cannot read a stale parent agent. Then inject the
        # compact leaf-appropriate batching hint so the leaf parallelizes its own
        # independent tool calls (empirically leaves batch only ~67% of the time
        # without guidance).
        if platform in ("subagent", "leaf"):
            try:
                orchestrator.clear_agent()
            except Exception:
                pass
            return {"context": _LEAF_BATCH_HINT}
        # Suppress on async-completion re-entry turns. When the engine re-injects
        # a background delegation result as a user message, that message starts
        # with _ASYNC_MARKER_PREFIX. Injecting _DECOMPOSE_HINT here pushes the PM
        # to re-dispatch the same hermes_mpm_orchestrate call instead of simply
        # reporting the completed result — the root cause of duplicate delegations.
        msg = kw.get("user_message") or ""
        if msg.lstrip().startswith(_ASYNC_MARKER_PREFIX):
            try:
                orchestrator.clear_agent()
            except Exception:
                pass
            return None
        # Suppress on short / referential messages. These are almost always a
        # single action tied to prior conversation context ("lore it", "do it",
        # "yes", "go ahead", "continue"), NOT a multi-part request. Injecting
        # fan-out pressure here causes the model to invent subtasks the user
        # never asked for — a direct hallucination trigger.
        #
        # Finding 3(a): clear the captured agent on these short turns too — the
        # capture below is skipped here, so without an explicit clear a short
        # referential turn would inherit a STALE agent captured by a prior turn.
        if len(msg.strip().split()) <= 6:
            try:
                orchestrator.clear_agent()
            except Exception:
                pass
            return None
        # Capture the live agent (per-context contextvar) so orchestrator.handle()
        # can inject it as parent_agent when dispatching delegate_task. The plugin
        # tool dispatch path does not pass parent_agent; this pre_llm_call hook
        # fires before every LLM response (and therefore before any tool call in
        # the turn), so the captured agent is fresh when hermes_mpm_orchestrate
        # runs. If no agent is provided, clear so a prior turn's agent can't leak.
        _agent = kw.get("agent")
        try:
            if _agent is not None:
                orchestrator.capture_agent(_agent)
            else:
                orchestrator.clear_agent()
        except Exception:
            pass  # never break the turn
        return {"context": _DECOMPOSE_HINT}

    hint_hook.__name__ = "hermes_mpm_decompose_hint"
    return hint_hook


def _make_delegate_profile_injector():
    """Return a tool_request middleware callback that routes delegate_task by goal.

    Why: The LLM often omits ``option`` on direct delegate_task calls, so children
    run on the parent's model and tools instead of a specialist's.
    What: Returns cb(tool_name, args, **kwargs). When exactly one keyword profile
    matches the goal AND the host has a model_map option of that name that it
    can actually start, sets ``option`` on the task; a single-``goal`` call is
    rewritten to a one-entry
    ``tasks`` list, because stock reads ``option`` only there. Returns
    {"args": new_args} on a change, else None.
    Test: with option "engineer" configured, {"goal": "implement x"} ->
    {"tasks": [{"goal": "implement x", "option": "engineer"}]}; unconfigured,
    ambiguous, non-model_map and non-delegate_task calls -> None.
    """
    # High-precision keyword->profile map. Only very specific phrases per profile to
    # keep false-positive rate near zero. Conservative by design.
    KEYWORD_PROFILE: dict[str, list[str]] = {
        "engineer": [
            "implement",
            "refactor",
            "write the code",
            "code change",
            "add a function",
            "add a method",
            "write a function",
            # audit/review phrases (high precision — full phrases only)
            "audit the codebase",
            "audit the code",
            "review the code",
            "codebase",
            "the codebase",
        ],
        "debugger": [
            "debug",
            "traceback",
            "stack trace",
            "root cause",
            "why is it failing",
            "why does it fail",
        ],
        "search": [
            "latest news",
            "latest research",
            "search for the latest",
            "current news",
            "today's",
            "arxiv",
            "search the web",
            "look up online",
            "recent news",
            # web-fetch / article extraction phrases
            "fetch and extract",
            "extract the content of",
            "extract the full content",
            "fetch the url",
            "scrape the",
            "the article at",
            "content of this article",
        ],
        "kb": [
            "our kb",
            "knowledge base",
            "kb entry",
            "our notes",
            "lore search",
        ],
        "ops": [
            "systemctl",
            "restart the service",
            "service status",
            "cluster",
            "deploy to",
            "deploy the",
            "journalctl",
        ],
        "homelab": [
            "proxmox",
            "prometheus",
            "pct ",
            "qm ",
        ],
        "version-control": [
            "open a pr",
            "create a pr",
            "git rebase",
            "merge conflict",
            "cherry-pick",
        ],
        # calendar: scheduling / event creation phrases (high precision)
        "calendar": [
            "calendar event",
            "add an event",
            "add event",
            "create an event",
            "create event",
            "schedule a meeting",
            "on my calendar",
            "to my calendar",
            "multi-day event",
            "multi day event",
        ],
        # files: document / OCR / nextcloud phrases (NOT bare "file" — too broad)
        "files": [
            "ocr",
            "extract the text from",
            "read the document",
            "the pdf",
            "nextcloud",
            "a document",
        ],
        # mail: email ACTION phrases only — NOT bare "email" or service names
        # so "audit the fastmail-mcp codebase" does NOT collide here.
        "mail": [
            "send an email",
            "send email",
            "email to",
            "reply to the email",
            "check my email",
            "my inbox",
        ],
    }

    def _infer_profile(text: str) -> str | None:
        """Return the one unambiguously-matching profile name, or None.

        Why: Conservative -- 0 or >1 matches return None so we never guess.
        What: Lowercases text, counts keyword hits per profile, returns the
        profile name iff exactly one profile scored >=1.
        Test: "debug this traceback" -> "debugger"; "implement and proxmox" -> None.
        """
        lowered = text.lower()
        matched: list[str] = []
        for profile_name, keywords in KEYWORD_PROFILE.items():
            if any(kw in lowered for kw in keywords):
                matched.append(profile_name)
        if len(matched) == 1:
            return matched[0]
        return None

    def _route(task: dict, options: list[str]) -> str | None:
        """Return the configured option inferred from a task's goal and context."""
        # strip() so a bare goal never gains a trailing space that matches a phrase keyword.
        text = ((task.get("goal") or "") + " " + (task.get("context") or "")).strip()
        inferred = _infer_profile(text)
        logger.info("[MPM-INJECTOR] delegate_task seen: inferred=%r goal=%.80s", inferred, text)
        return inferred if inferred in options else None

    def _can_run(task: dict) -> bool:
        """Return whether stock can start ``task``; warn with the reason if not."""
        if reason := stock.route_error(task):
            logger.warning(
                "hermes-mpm: left delegate_task unrouted, option %r cannot run: %s",
                task["option"], reason,
            )
            return False
        return True

    def _route_list(args: dict, tasks: list, options: list[str]) -> dict | None:
        """Set ``option`` on each task that lacks one and has an unambiguous match."""
        routed = []
        changed = False
        for task in tasks:
            if isinstance(task, dict) and not str(task.get("option") or "").strip():
                if option := _route(task, options):
                    candidate = {**task, "option": option}
                    if _can_run(candidate):
                        task = candidate
                        changed = True
            routed.append(task)
        return {"args": {**args, "tasks": routed}} if changed else None

    def _route_single(args: dict, options: list[str]) -> dict | None:
        """Rewrite a ``goal`` call to the list form so that ``option`` takes effect."""
        goal = args.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            return None
        explicit = str(args.get("option") or "").strip()
        if explicit and explicit not in options:
            return None
        option = explicit or _route(args, options)
        if not option:
            return None
        task = {k: args[k] for k in ("goal", "context", "role") if args.get(k)}
        task["option"] = option
        if not stock.is_valid_task(task) or not _can_run(task):
            return None
        rest = {k: v for k, v in args.items() if k not in (*task, "goal", "context", "role")}
        return {"args": {**rest, "tasks": [task]}}

    def cb(tool_name: str, args: dict, **kwargs) -> dict | None:
        """Middleware callback: route a delegate_task spawn call.

        Why: Keeps children from running unrouted when the LLM omits ``option``.
        What: Ignores other tools and control actions (list/steer/stop/continue),
        then handles the list or single-goal form.
        Test: {"action": "list", "goal": "implement x"} -> None.
        """
        try:
            if tool_name != "delegate_task":
                return None
            if str(args.get("action") or "").strip().lower() not in ("", "spawn"):
                return None
            options = stock.configured_options()
            if not options:
                return None
            if args.get("profile"):  # the caller chose a specialist; do not second-guess
                return None
            tasks = args.get("tasks")
            if isinstance(tasks, list) and tasks:
                if args.get("option"):  # likewise, though stock ignores it here
                    return None
                return _route_list(args, tasks, options)
            if tasks:  # e.g. a JSON string; stock parses it, leave it alone
                return None
            return _route_single(args, options)
        except Exception as exc:  # middleware error must never break tool execution
            logger.debug("hermes-mpm: delegate_task injector error (ignored): %s", exc)
            return None

    return cb


def _make_axi_cheatsheet_hook():
    """Build the pre_llm_call hook that injects the AXI CLI cheatsheet.

    Why: Hermes agents fall back to KB or training data for web search because
    they don't know the AXI CLI tools exist. Skills are disabled in default
    sessions so no skill file surfaces this knowledge. This hook injects a
    compact, verified cheatsheet of all available AXI CLIs into the system
    prompt context on every non-subagent turn.
    What: Returns a pre_llm_call callback that returns {"context": _AXI_CHEATSHEET}
    for parent/PM turns. Suppressed on subagent/leaf turns (children receive a
    scoped subset via their task context instead).
    Test: call hook(platform="cli") -> dict with "context" key containing
    "tavily-axi" and the gh-axi guidance ("-R" placement, "pr comment", the 403
    non-retryable note); call hook(platform="subagent") -> None.
    """

    def axi_hook(**kw) -> dict | None:
        platform = (kw.get("platform") or "").lower()
        # Suppress on subagent turns — children get a scoped AXI hint via
        # their task context (passed by the orchestrator), not the full sheet.
        if platform in ("subagent", "leaf"):
            return None
        # Suppress on async-completion re-entry turns — the PM is reporting a
        # completed result, not starting new work; injecting the cheatsheet here
        # adds noise and can nudge re-dispatch of the just-completed delegation.
        msg = kw.get("user_message") or ""
        if msg.lstrip().startswith(_ASYNC_MARKER_PREFIX):
            return None
        return {"context": _AXI_CHEATSHEET}

    axi_hook.__name__ = "hermes_mpm_axi_cheatsheet"
    return axi_hook


def register(ctx) -> None:
    """Plugin entry point — wire MPM capabilities, each guarded.

    Why: One hub so the host's PluginManager has a single register() to call;
    per-capability try/except keeps a single bad hook from failing the whole
    plugin on older cores.
    What: Registers the ``mpm`` CLI command, the context-injecting pre_llm_call
    hooks, the four slash commands, the delegate_task injector, the orchestrate
    and pipeline tools, the review gate and the PM skill.
    Test: Run against a fake ctx and assert the CLI command, the
    pre_llm_call hook, the orchestrate tool, the skill, and the four
    intent commands were all registered.
    """
    cfg = _read_config(ctx)
    logger.debug("hermes-mpm: loaded config namespace '%s' (%d keys)", CONFIG_NAMESPACE, len(cfg))

    # Capture ctx so the orchestrate tool can dispatch_tool("delegate_task", …).
    try:
        orchestrator.set_ctx(ctx)
    except Exception as exc:
        logger.debug("hermes-mpm: ctx capture for orchestrator skipped: %s", exc)

    # 0) Run-tracking DB — init schema here (idempotent, additive ALTER) so EVERY
    #    process that loads the plugin (gateway, `hermes mpm runs` CLI, dashboard)
    #    sees the current schema. DDL runs ONLY here, never on a hot hook path.
    #
    #    The crash-sweep + retention purge are DEFERRED to a lazy once-per-process
    #    pass (_maybe_run_startup_maintenance) fired from the first gateway hook —
    #    NOT run here. CRITICAL: register() runs BEFORE the gateway sets
    #    _HERMES_GATEWAY=1 (gateway/run.py sets it after plugins load), so a
    #    register-time env guard would ALWAYS miss and the sweep would never fire
    #    (verified live: "non-gateway process — sweep/purge skipped" on startup).
    #    Running by hook instead means the env is set by then. CLI/dashboard never
    #    set the env, so they still never sweep — the cross-process data-corruption
    #    fix is preserved. We only capture retention_days here so the lazy path has
    #    it without re-reading config on a hook.
    global _RUNS_RETENTION_DAYS
    _RUNS_RETENTION_DAYS = _runs_retention_days(cfg)
    try:
        runs_db.init_db()
        logger.debug("mpm-runs: db ready (schema initialized; sweep deferred to first hook)")
    except Exception as exc:
        logger.warning("hermes-mpm: run-tracking DB init skipped: %s", exc)

    # 0b) Subagent lifecycle hooks → run DB. subagent_start opens a run;
    #     subagent_stop closes sync runs. Background/async children do NOT fire
    #     subagent_stop (verified in delegate_tool.py/async_delegation.py), so a
    #     pre_llm_call fallback closes them when the async-complete marker
    #     re-enters the turn. Each handler swallows its own errors.
    try:
        ctx.register_hook("subagent_start", _make_subagent_start_handler())
        ctx.register_hook("subagent_stop", _make_subagent_stop_handler())
        # post_tool_call stamps the async delegation_id onto the run rows created
        # by subagent_start (delegation_id NULL at start; one row per dispatched
        # goal), so the async-complete marker can close them by EXACT
        # delegation_id instead of goal text.
        ctx.register_hook("post_tool_call", _make_post_tool_call_handler())
        ctx.register_hook("pre_llm_call", _make_async_complete_handler())
        # post_api_request fires once per LLM response (main agent + subagents);
        # it records the per-turn tool-call batch count (the parallelism signal)
        # and folds it into the matching subagent run's batch columns.
        ctx.register_hook("post_api_request", _make_post_api_request_handler())
    except Exception as exc:
        logger.debug("hermes-mpm: run-tracking hooks skipped: %s", exc)

    # 1) `hermes mpm ...` CLI subcommand (REAL list-profiles).
    try:
        ctx.register_cli_command(
            name="mpm",
            help="Multi-agent profile management: list-profiles, routing.",
            setup_fn=cli.setup,
            handler_fn=cli.handle,
            description=(
                "Inspect and manage MPM. v0.1: `list-profiles` prints the shipped "
                "agent archetypes; `routing` is a stub."
            ),
        )
    except Exception as exc:
        logger.warning("hermes-mpm: CLI command registration failed: %s", exc)

    # 2) Model routing. hermes v1.1 ignores a model bundle returned by
    #    pre_llm_call, so no routing hook is registered; say so if it was asked for.
    #    routing.make_pre_llm_call_handler is kept for a future engine that
    #    honours bundles (covered by test_routing.py) and is not wired here.
    if not cfg.get("follow_default_model", True):
        logger.warning(
            "hermes-mpm: follow_default_model: false has no effect on hermes v1.1; the "
            "session keeps its own model. Route subagents with delegation.backend: model_map."
        )

    # 2c) Decomposition hint — inject parallel fan-out guidance as user-message
    #     context on every turn. Registered as a SEPARATE hook (not merged into
    #     the composed handler above) so the context injection path is independent
    #     of the routing model-bundle path. The hint is suppressed on subagent
    #     turns to avoid leaking PM instructions to child agents.
    try:
        ctx.register_hook("pre_llm_call", _make_decompose_hint_hook())
    except Exception as exc:
        logger.debug("hermes-mpm: decompose hint hook skipped: %s", exc)

    # 2d) AXI cheatsheet — inject always-on inventory of AXI shell CLIs into
    #     every non-subagent turn. Ensures the PM always knows to use
    #     tavily-axi/exa-axi for web search, lore-axi for KB ops, etc. even
    #     when skills are disabled. Suppressed on subagent/leaf turns — children
    #     receive a scoped subset via their orchestrate task context instead.
    try:
        ctx.register_hook("pre_llm_call", _make_axi_cheatsheet_hook())
    except Exception as exc:
        logger.debug("hermes-mpm: AXI cheatsheet hook skipped: %s", exc)

    # 2e) Lore Gate — automatic knowledge grounding. Before every LLM call,
    #     searches Lore for relevant entries and injects them as context.
    #     This makes knowledge grounding DETERMINISTIC (the system searches,
    #     not the model choosing to search). Fires on both parent and subagent
    #     turns — subagents are the biggest gap (they currently get zero Lore
    #     context). Zero extra LLM calls; the search is a subprocess.
    try:
        ctx.register_hook("pre_llm_call", lore_gate.make_lore_gate_handler(cfg))
    except Exception as exc:
        logger.debug("hermes-mpm: lore gate hook skipped: %s", exc)

    # 2b) Intent slash commands the rewrites resolve to (no LLM).
    for _name, _handler, _desc, _hint in (
        (
            "weather",
            intent.weather_command,
            "Deterministic weather (Open-Meteo, no LLM). /weather [location]",
            "<location>",
        ),
        (
            "time",
            intent.time_command,
            "Deterministic current time/date (America/Chicago, no LLM).",
            None,
        ),
        (
            "diskfree",
            intent.diskfree_command,
            "Deterministic disk free/used for host hermes (cluster-ops, no LLM).",
            None,
        ),
        (
            "svcstatus",
            intent.svcstatus_command,
            "Deterministic systemd service status on hermes (cluster-ops, no LLM).",
            "<unit>",
        ),
    ):
        try:
            _kwargs = {"args_hint": _hint} if _hint else {}
            ctx.register_command(name=_name, handler=_handler, description=_desc, **_kwargs)
        except Exception as exc:
            logger.debug("hermes-mpm: command /%s registration skipped: %s", _name, exc)

    # 3) hermes_mpm_orchestrate tool — real parallel fan-out via delegate_task.
    # Also register the profile-injector middleware so direct delegate_task calls
    # that omit a profile get a best-effort specialist assigned conservatively.
    try:
        ctx.register_middleware("tool_request", _make_delegate_profile_injector())
    except Exception as exc:  # noqa: BLE001
        logger.debug("hermes_mpm: profile injector registration failed: %s", exc)
    # E2 (profile= delegation) — construction-time application. The injector
    # above STAMPS a profile name onto the delegate_task call; this hook READS
    # that name at child-build time (via the generic core pre_child_build seam)
    # and applies the profile's toolsets/model/provider/max_iterations/system
    # prompt to the child. Together they replace the old core delegate_tool.py
    # edit so it can be dropped from deploy branches (hermes-prod#4). No-op on
    # a core without the pre_child_build seam (register_hook just stores it).
    try:
        from . import profile_apply  # noqa: PLC0415

        ctx.register_hook("pre_child_build", profile_apply.make_pre_child_build_hook())
    except Exception as exc:  # noqa: BLE001
        logger.debug("hermes_mpm: pre_child_build hook registration failed: %s", exc)
    try:
        ctx.register_tool(
            name=orchestrator.TOOL_NAME,
            toolset=orchestrator.TOOLSET_NAME,
            schema=orchestrator.schema_for(stock.settings_option_names()),
            handler=orchestrator.handle,
            description=(
                "Fan out caller-supplied subtasks to agent profiles IN PARALLEL "
                "via one batched delegate_task call."
            ),
            emoji="🧭",
        )
    except Exception as exc:
        logger.warning("hermes-mpm: orchestrate tool registration failed: %s", exc)

    # 3b) Pipeline tools — 6-stage quality gate for bug fixes.
    try:
        _PIPELINE_TOOLS = [
            (
                mpm_pipeline.INIT_SCHEMA,
                mpm_pipeline.handle_init,
                "Initialize a new pipeline run with state tracking.",
                "🚀",
            ),
            (
                mpm_pipeline.TRANSITION_SCHEMA,
                mpm_pipeline.handle_transition,
                "Transition pipeline to the next phase.",
                "⏩",
            ),
            (
                mpm_pipeline.RECORD_EVIDENCE_SCHEMA,
                mpm_pipeline.handle_record_evidence,
                "Record gate evidence for the current phase.",
                "📋",
            ),
            (
                mpm_pipeline.VERIFY_GATE_SCHEMA,
                mpm_pipeline.handle_verify_gate,
                "Verify that a phase gate has passed.",
                "✅",
            ),
            (
                mpm_pipeline.STATUS_SCHEMA,
                mpm_pipeline.handle_status,
                "Show current pipeline state.",
                "📊",
            ),
            (
                mpm_pipeline.RECOVER_SCHEMA,
                mpm_pipeline.handle_recover,
                "Handle pipeline failure (retry/skip/escalate).",
                "🔄",
            ),
        ]
        for _schema, _handler, _desc, _emoji in _PIPELINE_TOOLS:
            try:
                ctx.register_tool(
                    name=_schema["name"],
                    toolset=mpm_pipeline.TOOLSET_NAME,
                    schema=_schema,
                    handler=_handler,
                    description=_desc,
                    emoji=_emoji,
                )
            except Exception as exc:
                logger.debug("hermes-mpm: tool %s registration skipped: %s", _schema["name"], exc)
    except Exception as exc:
        logger.warning("hermes-mpm: pipeline tool registration failed: %s", exc)

    # 4) PM-orchestration skill (read-only, explicit-load).
    try:
        if _SKILL_PATH.exists():
            ctx.register_skill(
                name=SKILL_NAME,
                path=_SKILL_PATH,
                description="PM orchestration instructions for MPM.",
            )
        else:
            logger.debug("hermes-mpm: skill SKILL.md missing at %s", _SKILL_PATH)
    except Exception as exc:
        logger.debug("hermes-mpm: skill registration skipped: %s", exc)

    # 5) Review gate — fail-closed delegate_task reviewer.
    try:
        from .gate import register_gate

        # register_gate expects the full namespace (it reads hermes_mpm.review_gate
        # and hermes_mpm.tiers); _read_config returns the hermes_mpm inner dict.
        register_gate(ctx, raw_config={CONFIG_NAMESPACE: cfg})
    except Exception as exc:
        # A gate that failed to arm is a security event — ERROR, not WARNING,
        # so the operator sees it even with WARNING-filtered log configs.
        logger.error("hermes-mpm: review gate registration failed: %s", exc)

    logger.info(
        "hermes-mpm registered: mpm CLI + pre_llm_call (lore_gate) "
        "+ decompose_hint + axi_cheatsheet + orchestrate tool + skill"
    )
