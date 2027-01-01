"""Parallel fan-out orchestrate tool for hermes-mpm.

Why: A PM agent that delegates N subtasks one ``delegate_task`` call at a time
serializes work that could run concurrently. The native ``delegate_task`` batch
mode already fans tasks out across a ThreadPoolExecutor — so the win is to make
ONE batched call instead of N sequential ones. ``hermes_mpm_orchestrate`` is the
single tool that does this: validate caller-supplied subtasks, then issue one
batched ``delegate_task`` so all profiles run in parallel.

What: ``handle(args)`` validates ``goal`` + ``subtasks`` (each {profile, goal,
context?}); rejects empty subtasks and unknown profiles with a clean error; then
calls ``ctx.dispatch_tool("delegate_task", {"tasks": [...], "role": "leaf"})``
and returns the aggregated JSON result. ``ctx`` is captured in ``register()``
(set_ctx) — the tool has no other way to reach the registry.

Test: handle({"goal":"g","subtasks":[]}) -> error; unknown profile -> error;
valid subtasks -> builds the delegate_task tasks payload (mock ctx.dispatch_tool
and assert the payload shape). See test_orchestrator.py.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

from . import profiles, stock
from .gate import adapter as gate_adapter
from .gate.tighten import apply_constraints

logger = logging.getLogger("hermes_mpm.orchestrator")

TOOLSET_NAME = "hermes-mpm"
TOOL_NAME = "hermes_mpm_orchestrate"

# Captured at register() time so the tool handler can reach dispatch_tool.
_CTX = None

# Agent captured from the pre_llm_call hook each turn, stored in a CONTEXTVAR
# (Finding 3). A contextvar is per-execution-context, so concurrent gateway
# sessions/agents each see their own value with no shared-mutable-global race;
# clearing it (clear_agent) prevents a short/referential turn from reading a
# STALE agent captured by a prior turn. The engine's plugin tool dispatch path
# does not inject parent_agent, which is why we capture it from the hook at all.
_AGENT_CTX: contextvars.ContextVar = contextvars.ContextVar(
    "hermes_mpm_captured_agent", default=None
)

# Dedup guard for handle(): maps a stable goal+subtask hash → last-dispatch
# monotonic timestamp. Prevents identical fan-outs from firing twice in a row
# when an async-completion turn re-enters the conversation and the model
# (incorrectly) tries to re-dispatch the same hermes_mpm_orchestrate call.
# TTL is intentionally short — 90 s is enough to cover any realistic turn
# round-trip while avoiding cross-session false positives on long sessions.
_RECENT_DISPATCHES: dict[str, float] = {}
_DEDUP_TTL_SECONDS: float = 90.0


def capture_agent(agent) -> None:
    """Store the live AIAgent reference (per-context) for use in handle().

    Why: The plugin tool dispatch path does not inject parent_agent — only the
    built-in delegate_task path does. Capturing the agent from the pre_llm_call
    hook lets handle() inject it. A contextvar (not a bare global) keeps this
    safe under concurrent sessions and avoids stale cross-turn leakage.
    What: Sets the ``_AGENT_CTX`` contextvar to the provided agent.
    Test: capture_agent(x); assert current_agent() is x.
    """
    _AGENT_CTX.set(agent)


def current_agent():
    """Return the agent captured for the current context, or None.

    Why: handle() needs the per-call agent to inject as parent_agent; reading the
    contextvar (vs a shared global) is concurrency-safe.
    What: Returns the current ``_AGENT_CTX`` value.
    Test: after capture_agent(x), current_agent() is x; after clear_agent(), None.
    """
    return _AGENT_CTX.get()


def clear_agent() -> None:
    """Clear the captured agent so it cannot leak to a later turn.

    Why: Finding 3(a) — capture happens AFTER the short-message guard, so a short
    referential turn must not read a stale agent from a prior turn. Clearing
    resets the contextvar to its None default.
    What: Sets ``_AGENT_CTX`` back to None.
    Test: capture_agent(x); clear_agent(); current_agent() is None.
    """
    _AGENT_CTX.set(None)


def _dispatch_key(args: dict) -> str:
    """Build a stable dedup key from goal + sorted subtask (profile, goal) pairs.

    Why: Identical fan-outs triggered by async-completion re-entry must be
    suppressed; the key must be stable across equivalent calls regardless of
    dict-insertion order.
    What: Normalizes the overall goal string and each subtask's (profile, goal)
    pair, sorts the pair list, and returns a short SHA-256 hex digest.
    Test: two calls with the same goal+subtasks produce the same key; different
    goal or subtask set produces a different key.
    """
    goal = (args.get("goal") or "").strip().lower()
    subtasks = args.get("subtasks") or []
    pairs = sorted(
        (
            (str(s.get("profile") or "").strip().lower(), str(s.get("goal") or "").strip().lower())
            for s in subtasks
        )
    )
    raw = json.dumps({"goal": goal, "subtasks": pairs}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


DELEGATE_TOOL = "delegate_task"
LEAF_ROLE = "leaf"

ORCHESTRATE_SCHEMA: Dict[str, Any] = {
    # Top-level structure mirrors DELEGATE_TASK_SCHEMA: name + description +
    # parameters wrapping the JSON schema. registry.get_definitions() does
    # {**entry.schema, "name": name} → must have "parameters" at this level
    # or the model sees an empty schema and refuses to call the tool.
    "name": TOOL_NAME,
    "description": (
        "Delegate work to a specialist agent. Use this for ANY substantive task"
        " -- research, code, ops, KB lookups, web search, files, mail, calendar, debugging"
        " -- instead of doing it inline. Each subtask names a `profile`: a configured"
        " delegation option, which sets the model, instructions and toolsets that child"
        " runs with. Supply ONE subtask to delegate a single specialist task, or 2+"
        " INDEPENDENT subtasks to run them in parallel (total elapsed = about"
        " max(child_time)). Always pick the closest profile from the enum."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "The overall goal this batch of subtasks serves.",
            },
            "subtasks": {
                "type": "array",
                "description": (
                    "One or more subtasks. A single subtask delegates to one specialist;"
                    " 2+ INDEPENDENT subtasks fan out in parallel. Do not split one"
                    " coherent task into fake parallel pieces."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "profile": {
                            "type": "string",
                            "description": (
                                "The configured delegation option for this subtask."
                                " Pick the closest: engineer=code/implement/refactor;"
                                " debugger=diagnose failures; search=web/news/current;"
                                " kb=our knowledge base; ops=services/cluster/deploy;"
                                " files=file ops/OCR; mail=email; calendar=scheduling."
                                " Only names in the enum exist on this install."
                            ),
                        },
                        "goal": {
                            "type": "string",
                            "description": "What this subtask must accomplish.",
                        },
                        "context": {
                            "type": "string",
                            "description": "Optional extra context for the subtask.",
                        },
                    },
                    "required": ["profile", "goal"],
                    "additionalProperties": False,
                },
                "minItems": 1,
            },
        },
        "required": ["goal", "subtasks"],
        "additionalProperties": False,
    },
}


# Populate the profile enum from the live archetype list so the model only
# sees valid specialist names. Best-effort: a profiles-load failure must not
# break plugin import (fall back to a free-form string field).
try:
    _archetype_names = profiles.list_archetypes()
    if _archetype_names:
        ORCHESTRATE_SCHEMA["parameters"]["properties"]["subtasks"]["items"][
            "properties"
        ]["profile"]["enum"] = _archetype_names
        logger.debug(
            "hermes_mpm.orchestrator: populated profile enum with %d archetypes",
            len(_archetype_names),
        )
except Exception as exc:  # noqa: BLE001 - never let schema enrichment break import
    logger.debug("hermes_mpm.orchestrator: profile enum population failed: %s", exc)


def schema_for(options: List[str]) -> Dict[str, Any]:
    """Return ORCHESTRATE_SCHEMA with ``profile`` limited to this install's options.

    Why: the bundled archetype list offers names stock would refuse and omits
    names the user added.
    What: a copy whose profile enum is ``options``; the module constant is
    returned unchanged when there are none.
    Test: schema_for(["a"]) has enum ["a"] and leaves ORCHESTRATE_SCHEMA alone.
    """
    if not options:
        return ORCHESTRATE_SCHEMA
    schema = copy.deepcopy(ORCHESTRATE_SCHEMA)
    schema["parameters"]["properties"]["subtasks"]["items"]["properties"]["profile"]["enum"] = (
        list(options)
    )
    return schema


def set_ctx(ctx) -> None:
    """Capture the plugin context so the tool handler can dispatch_tool.

    Why: The orchestrate tool must call the native ``delegate_task`` through the
    registry; ``ctx.dispatch_tool`` is the supported bridge. The tool handler
    receives only its args, so ctx is stored module-side at register() time.
    What: Sets the module global ``_CTX``.
    Test: set_ctx(obj); assert orchestrator._CTX is obj.
    """
    global _CTX
    _CTX = ctx


def _validate(args: Dict[str, Any]) -> Optional[str]:
    """Validate orchestrate args; return an error string or None if valid.

    Why: Fail fast with a clear message before spending any delegation.
    What: Requires a non-empty ``goal`` and a non-empty ``subtasks`` list where
    every item has a ``profile`` (configured delegation option) and a ``goal``.
    Test: empty subtasks -> message; unknown profile -> message naming it; valid
    -> None.
    """
    goal = (args.get("goal") or "").strip()
    if not goal:
        return "Missing required parameter: goal"

    subtasks = args.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        return "subtasks must be a non-empty list"

    options = stock.configured_options()
    if not options:
        return (
            "hermes_mpm_orchestrate needs `delegation.backend: model_map` with options "
            "under delegation.backends.model_map.options (provided by the "
            "advanced-delegation plugin). Use delegate_task instead."
        )
    for i, st in enumerate(subtasks):
        if not isinstance(st, dict):
            return f"subtasks[{i}] must be an object"
        prof = (st.get("profile") or "").strip()
        sub_goal = (st.get("goal") or "").strip()
        if not prof:
            return f"subtasks[{i}] missing 'profile'"
        if not sub_goal:
            return f"subtasks[{i}] missing 'goal'"
        if prof not in options:
            return (
                f"subtasks[{i}] profile '{prof}' is not a configured delegation option. "
                f"Configured: {', '.join(options)}. Pick one, or add '{prof}' to "
                "delegation.backends.model_map.options."
            )
    return None


def _build_tasks(subtasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Shape validated subtasks into the delegate_task ``tasks`` payload.

    Why: delegate_task batch mode keys on a list of {profile, goal, context,
    role}; building it in one place keeps the handler readable and testable.
    What: Maps each subtask to a task dict, carrying context only when present,
    and stamping the leaf role so children can't recursively fan out.
    Test: two subtasks -> two task dicts with matching profile/goal and
    role="leaf".
    """
    tasks: List[Dict[str, Any]] = []
    for st in subtasks:
        task: Dict[str, Any] = {
            "option": st["profile"].strip(),  # model_map delegation backend
            "goal": st["goal"].strip(),
            "role": LEAF_ROLE,
        }
        context = (st.get("context") or "").strip()
        if context:
            task["context"] = context
        tasks.append(task)
    return tasks


def _gate_tasks(
    tasks: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply the review-gate verdict to each fan-out subtask before dispatch.

    Why: Finding 2 — handle() dispatches delegate_task via the internal registry,
    which does NOT pass through the engine's pre_tool_call hook. Without this,
    fanned-out subtasks reach delegate_task UNGATED. We reuse gate_adapter.evaluate
    — the SAME verdict logic the hook uses — so a subtask the gate would block is
    blocked here too.
    What: For each task, calls evaluate("delegate_task", {single-task batch}); a
    BLOCK verdict drops the task into ``blocked`` (with the reason); a TIGHTEN
    verdict with constraints rewrites the task (append-only, via
    ``tighten.apply_constraints``) so the reviewer's constraints travel inside
    the dispatched task's ``context``/``goal``; otherwise the task is kept as
    is. Returns (allowed, blocked). The gate degrades to allow when no gate
    is armed.
    Test: a task with a 'delete prod' goal under a blocking gate lands in blocked;
    a 'list status' task lands in allowed; a TIGHTEN verdict puts the constraint
    text into the dispatched task (test_tightened_subtask_carries_constraints).
    """
    allowed: List[Dict[str, Any]] = []
    blocked: List[Dict[str, Any]] = []
    for task in tasks:
        try:
            verdict = gate_adapter.evaluate(DELEGATE_TOOL, {"tasks": [task]})
        except Exception as exc:  # never let a gate error crash fan-out — fail closed
            logger.warning("hermes-mpm orchestrate: gate evaluate error (blocking): %s", exc)
            blocked.append({"goal": task.get("goal", ""), "reason": f"gate error: {exc}"})
            continue
        if verdict.decision == "block":
            blocked.append({"goal": task.get("goal", ""), "reason": verdict.reason})
        elif verdict.decision == "tighten" and verdict.added_constraints:
            # B1: constraints must reach the child. Stock delegate_task has no
            # side-channel, so they ride in the task's own context/goal.
            rewritten = apply_constraints({"tasks": [task]}, verdict.added_constraints)["tasks"][0]
            allowed.append(rewritten)
            logger.info(
                "hermes-mpm orchestrate: gate TIGHTEN applied %d constraint(s) to subtask %r",
                len(verdict.added_constraints), (task.get("goal") or "")[:60],
            )
        else:
            allowed.append(task)
    return allowed, blocked


def _refused(result: Any) -> bool:
    """Return whether delegate_task turned the whole call away.

    Why: a refused call started nothing, so it must not count as a duplicate.
    What: True for an ``error`` reply with no results and no delegation handle.
    Test: '{"error": "x"}' -> True; a dispatched or results reply -> False.
    """
    try:
        reply = json.loads(result) if isinstance(result, str) else result
    except ValueError:
        return False
    if not isinstance(reply, dict) or "error" not in reply:
        return False
    return not (reply.get("results") or reply.get("delegation_id"))


def handle(args: Dict[str, Any], **_kwargs) -> str:
    """Validate subtasks, gate each, then fan the survivors out via one delegate_task.

    Why: One batched call lets the native ThreadPoolExecutor run all subtasks in
    parallel instead of serializing N delegations. Finding 2: each subtask is
    gated BEFORE the internal dispatch (which bypasses the pre_tool_call hook), so
    blockable subtasks never reach delegate_task ungated.
    What: Validates args; gates each subtask via gate_adapter.evaluate; if every
    subtask is blocked returns a JSON {"blocked": [...]} with no dispatch; otherwise
    issues a single ``delegate_task`` for the survivors and attaches any blocked
    subtasks to the result. Uses the per-context captured agent (Finding 3) as
    parent_agent, falling back to ctx.dispatch_tool.
    Test: all blocked -> no dispatch + blocked list; mixed -> survivors dispatched
    + blocked reported; all allowed -> unchanged batched dispatch.
    """
    err = _validate(args)
    if err:
        return json.dumps({"error": err})

    if _CTX is None or not hasattr(_CTX, "dispatch_tool"):
        return json.dumps({"error": "orchestrate unavailable: plugin context not initialized"})

    tasks = _build_tasks(args["subtasks"])

    # Finding 2: gate each subtask before any internal dispatch.
    allowed, blocked = _gate_tasks(tasks)
    if not allowed:
        # Every subtask blocked — do not dispatch anything.
        logger.warning(
            "hermes-mpm orchestrate: all %d subtask(s) blocked by review gate", len(blocked)
        )
        return json.dumps(
            {
                "error": "all subtasks blocked by review gate",
                "blocked": blocked,
            }
        )

    # Dedup guard: suppress identical fan-outs triggered by async-completion
    # re-entry (the root cause of duplicate calendar events). Wrap the entire
    # check so any failure in the dedup logic falls through to normal dispatch.
    # The call is recorded before dispatch (to catch a concurrent twin) and
    # forgotten again if it is refused.
    _key = None
    try:
        _now = time.monotonic()
        # Prune expired entries first to keep the dict from growing unbounded.
        expired = [k for k, ts in _RECENT_DISPATCHES.items() if _now - ts > _DEDUP_TTL_SECONDS]
        for k in expired:
            _RECENT_DISPATCHES.pop(k, None)
        _key = _dispatch_key(args)
        if _key in _RECENT_DISPATCHES:
            logger.warning(
                "hermes-mpm orchestrate: duplicate suppressed — identical goal+subtasks "
                "dispatched %.1fs ago (TTL=%ss)",
                _now - _RECENT_DISPATCHES[_key],
                _DEDUP_TTL_SECONDS,
            )
            return json.dumps(
                {
                    "status": "duplicate_suppressed",
                    "note": (
                        "A delegation for this exact goal is already in-flight or completed "
                        "in the last 90s. Report the prior result to the user; do not re-dispatch."
                    ),
                }
            )
        _RECENT_DISPATCHES[_key] = _now
    except Exception as _dedup_exc:
        logger.debug("hermes-mpm orchestrate: dedup check failed (falling through): %s", _dedup_exc)

    payload = {"tasks": allowed, "role": LEAF_ROLE}

    logger.info(
        "hermes-mpm orchestrate: goal=%r fanning out %d subtask(s) in parallel "
        "(%d blocked by gate)",
        (args.get("goal") or "").strip()[:80],
        len(allowed),
        len(blocked),
    )

    # Finding 4: import the registry OUTSIDE the dispatch try so an import failure
    # does not get caught by the dispatch except and masked as a "dispatch failed"
    # error — it must fall back to the ctx.dispatch_tool path instead.
    _reg = None
    _parent_agent = current_agent()  # Finding 3: per-context agent, never stale
    if _parent_agent is None:  # stock v1.1.1 passes no agent= to pre_llm_call
        try:
            from agent.subagent_lifecycle import get_active_subagent_parent  # noqa: PLC0415
            _parent_agent = get_active_subagent_parent()
        except ImportError:
            pass
    if _parent_agent is not None:
        try:
            from tools.registry import registry as _reg  # noqa: PLC0415
        except Exception as exc:
            logger.debug(
                "hermes-mpm orchestrate: registry import unavailable, using ctx fallback: %s", exc
            )
            _reg = None

    try:
        if _parent_agent is not None and _reg is not None:
            result = _reg.dispatch(DELEGATE_TOOL, payload, parent_agent=_parent_agent)
        else:
            result = _CTX.dispatch_tool(DELEGATE_TOOL, payload)
    except Exception as exc:
        logger.warning("hermes-mpm orchestrate: delegate_task dispatch failed: %s", exc)
        _RECENT_DISPATCHES.pop(_key, None)
        return json.dumps({"error": f"delegate_task dispatch failed: {exc}", "blocked": blocked})

    if _refused(result):
        _RECENT_DISPATCHES.pop(_key, None)

    # No blocked subtasks: return the delegate result verbatim (back-compat).
    if not blocked:
        return result if isinstance(result, str) else json.dumps(result)

    # Some subtasks were blocked — surface them alongside the delegate result.
    parsed: Any
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            parsed = {"result": result}
    else:
        parsed = result
    if isinstance(parsed, dict):
        parsed["blocked"] = blocked
        return json.dumps(parsed)
    return json.dumps({"result": parsed, "blocked": blocked})
