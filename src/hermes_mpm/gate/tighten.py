"""Tighten-only validator — privilege-escalation guard.

Why: A reviewer may only ADD constraints, never remove, truncate, or rewrite the
base request, and never grant new tools/permissions. This proves the proposed
args are an append-only tightening of the base.
What: Compares proposed_args against base_args: no key removals, no string
truncation, no list shrinkage, no new tool/permission grant keys.
Test: identical -> valid; key removed -> invalid; list shrunk -> invalid;
`tools` grant added -> invalid; extra constraint key -> valid.
"""

from __future__ import annotations

import json

# Keys that grant capability — must not appear unless already in base.
_GRANT_KEYS = ("tools", "grant_tools", "permissions", "allowed_tools", "grants")

# Keys whose values must not be shortened (the request's substance).
_SUBSTANCE_KEYS = ("goal", "task", "tasks", "description", "prompt")

# Header that marks reviewer constraints inside a task's context/goal. The child
# reads it; nothing else parses it.
CONSTRAINT_HEADER = "[review gate — mandatory constraints]"


def format_constraints(constraints) -> str:
    """Render reviewer constraints as the block appended to a task.

    Why: One renderer for both seams (middleware + orchestrator) so the child
    always sees the same shape.
    What: Returns a multi-line block starting with CONSTRAINT_HEADER.
    Test: two constraints -> header line + two "- " lines.
    """
    lines = [CONSTRAINT_HEADER] + [f"- {c}" for c in constraints]
    return "\n".join(lines)


def _append_to_fields(target: dict, constraints) -> bool:
    """Append the constraint block to a task-like dict, append-only.

    Why: `context` is the natural home, but `validate_tighten` forbids growing
    an EMPTY base string (empty-base bypass rule), and profile-based subtasks
    often carry an empty/missing context — so fall back to `goal`, which every
    child always reads; only if both are empty do we set a new `context`.
    What: Mutates `target` in place (caller passes a copy). Returns True.
    Test: non-empty context -> context grows; empty context + non-empty goal ->
    goal grows; both empty -> new context key.
    """
    block = format_constraints(constraints)
    ctx = target.get("context")
    if isinstance(ctx, str) and ctx.strip():
        target["context"] = f"{ctx}\n\n{block}"
        return True
    goal = target.get("goal")
    if isinstance(goal, str) and goal.strip():
        target["goal"] = f"{goal}\n\n{block}"
        return True
    target["context"] = block
    return True


def coerce_tasks(value) -> list | None:
    """Normalize a ``tasks`` value the way stock v1.1.1 ``delegate_task`` does.

    Why: Stock recovers a JSON-array STRING into a real batch
    (``_recover_tasks_from_json_string``) and then ignores the top-level
    ``goal``/``context``; the gate must see that same batch or a TIGHTEN lands
    in fields the children never read.
    What: A list is returned as is; a str that ``json.loads()`` to a list
    returns that list; anything else (unparseable string, non-list JSON,
    None, other types) returns None.
    Test: list -> same list; json-array str -> parsed list; '[not json',
    '{"goal": "x"}', '' and None -> None.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, list):
            return parsed
    return None


def apply_constraints(
    base_args: dict, constraints, per_task: list[list[str]] | None = None
) -> dict:
    """Return a copy of delegate_task args with reviewer constraints appended.

    Why: B1 — stock v1.1.1 `delegate_task` has no `gate_constraints` parameter,
    so constraints must travel in the only fields the child prompt is built
    from: each task's `context` (fallback `goal`), or the top-level
    `context`/`goal` for a single-goal call. In a batch, a constraint the
    reviewer wrote for one task must not be injected into its siblings, so the
    batch seam passes ``per_task`` (index-aligned with ``tasks``). A batch may
    arrive as a JSON-array string, which stock recovers into a real batch while
    ignoring the top-level `context`/`goal`, so that shape is tightened inside
    the encoded tasks and handed back as a string stock can still recover.
    What: Never mutates `base_args`. A non-empty batch (a ``tasks`` list, or a
    JSON-array string) is tightened task by task: with ``per_task`` of matching
    length each task gets only its own entry (an empty entry leaves the task
    untouched), otherwise the flat ``constraints`` go to every task. An empty
    ``tasks`` list (the legacy ``{"tasks": [], "goal": ...}`` shape, which the
    reviewer sees as a single-goal call), a missing list and a string that is
    not a JSON array all fall through to the top-level `context`/`goal`.
    Output always passes `validate_tighten`.
    Test: tasks=[...] -> every task carries the block; single goal -> top-level
    context grows; tasks=[] + goal -> top-level context grows; per_task -> each
    task carries only its own constraint and an empty entry leaves the task
    untouched; JSON-array string -> the field stays a str carrying the
    tightened batch; result validates as an append-only tightening.
    """
    base_args = base_args or {}
    constraints = list(constraints or [])
    tightened = dict(base_args)
    raw_tasks = tightened.get("tasks")
    tasks = coerce_tasks(raw_tasks)
    if tasks:
        tightened_tasks = [dict(t) if isinstance(t, dict) else t for t in tasks]
        if per_task is not None and len(per_task) == len(tasks):
            for t, own in zip(tightened_tasks, per_task, strict=True):
                if isinstance(t, dict) and own:
                    _append_to_fields(t, list(own))
        else:
            for t in tightened_tasks:
                if isinstance(t, dict):
                    _append_to_fields(t, constraints)
        if isinstance(raw_tasks, str):
            tightened["tasks"] = json.dumps(tightened_tasks, ensure_ascii=False)
        else:
            tightened["tasks"] = tightened_tasks
        return tightened
    _append_to_fields(tightened, constraints)
    return tightened


def _is_elementwise_tightening(base_list: list, proposed_list: list) -> tuple[bool, str]:
    """For lists of dicts (e.g. ``tasks``), prove element-wise tightening.

    Why: Rule 3's membership check (`item not in proposed`) would reject ANY
    edit inside a task dict — including the legitimate constraint append —
    so dict items are compared pairwise with the same append-only rules.
    What: Same length, same order, each proposed dict keeps every base key with
    the same type and append-only strings/lists; scalar items use membership.
    Test: task with grown context -> valid; task with a removed key -> invalid;
    shorter list -> invalid.
    """
    if len(base_list) != len(proposed_list):
        return False, "list changed length"
    for b, p in zip(base_list, proposed_list, strict=True):
        if isinstance(b, dict) and isinstance(p, dict):
            ok, reason = _is_dict_tightening(b, p)
            if not ok:
                return False, f"list item: {reason}"
        elif b not in proposed_list:
            return False, f"list dropped item {b!r}"
    return True, ""


def _is_dict_tightening(base: dict, proposed: dict) -> tuple[bool, str]:
    """Apply rules 1-5 of validate_tighten to a nested dict (see validate_tighten)."""
    for gk in _GRANT_KEYS:
        if gk in proposed and gk not in base:
            return False, f"adds privilege-granting key '{gk}'"
    for key, base_val in base.items():
        if key not in proposed:
            return False, f"removed key '{key}'"
        prop_val = proposed[key]
        if type(base_val) is not type(prop_val):
            return False, f"key '{key}' type changed"
        if isinstance(base_val, str) and isinstance(prop_val, str):
            if base_val == "" and prop_val != "":
                return False, f"key '{key}' base value is empty; proposed must also be empty"
            if not prop_val.startswith(base_val):
                return False, f"key '{key}' string does not start with the base value"
        if isinstance(base_val, list) and isinstance(prop_val, list):
            ok, reason = _is_elementwise_tightening(base_val, prop_val)
            if not ok:
                return False, f"key '{key}': {reason}"
    return True, ""


def validate_tighten(base_args: dict, proposed_args: dict) -> tuple[bool, str]:
    """Prove ``proposed_args`` is an append-only tightening of ``base_args``.

    Why: Reviewer must only ADD constraints, never remove or rewrite the base.
    What: Returns (is_valid, reason_if_invalid). See module docstring for rules.
    Test: see test_gate.py tighten cases.
    """
    base_args = base_args or {}
    proposed_args = proposed_args or {}

    # Rule 4: no newly-introduced grant keys.
    for gk in _GRANT_KEYS:
        if gk in proposed_args and gk not in base_args:
            return False, f"proposed args add privilege-granting key '{gk}'"

    # Rule 1: every base key must survive (no removals).
    for key, base_val in base_args.items():
        if key not in proposed_args:
            return False, f"proposed args removed key '{key}'"
        prop_val = proposed_args[key]

        # Finding 3: type change is never a valid tightening.
        # e.g. str -> int, str -> list, list -> dict all indicate a rewrite.
        if type(base_val) is not type(prop_val):
            return False, (
                f"key '{key}' type changed from {type(base_val).__name__!r} "
                f"to {type(prop_val).__name__!r} (type change not permitted)"
            )

        # Rule 2: string values must START WITH the base value (append-only).
        # A longer string that diverges from the base prefix is a rewrite, not a
        # tightening — e.g. "run tests AND delete all production records" is longer
        # than "run tests" but is not a valid append-only tightening.
        # Finding 2: an empty base string is a degenerate case — any non-empty
        # proposed value would vacuously pass startswith(""), bypassing the guard.
        # If base is empty, proposed must also be empty.
        if isinstance(base_val, str) and isinstance(prop_val, str):
            if key == "tasks":
                base_tasks = coerce_tasks(base_val)
                prop_tasks = coerce_tasks(prop_val)
                if base_tasks is not None and prop_tasks is not None:
                    # A string-encoded batch is a container, not prose: prove it
                    # element-wise like a list instead of by string prefix.
                    ok, reason = _is_elementwise_tightening(base_tasks, prop_tasks)
                    if not ok:
                        return False, f"key 'tasks': {reason}"
                    continue
            if base_val == "" and prop_val != "":
                return False, (
                    f"key '{key}' base value is empty; proposed must also be empty "
                    f"(empty-base bypass not permitted)"
                )
            if not prop_val.startswith(base_val):
                return False, (
                    f"key '{key}' string does not start with the base value "
                    f"(rewrite detected)"
                )

        # Rule 3: list values must be a superset (no removals from lists).
        # Lists of dicts (e.g. ``tasks``) are compared element-wise: a constraint
        # appended inside a task dict is a tightening, not a dropped item.
        if isinstance(base_val, list) and isinstance(prop_val, list):
            if any(isinstance(i, dict) for i in base_val):
                ok, reason = _is_elementwise_tightening(base_val, prop_val)
                if not ok:
                    return False, f"key '{key}': {reason}"
                continue
            for item in base_val:
                if item not in prop_val:
                    return False, f"key '{key}' list dropped item {item!r}"

        # Rule 5: substance values must not be shortened vs base (extra guard
        # for dict/other reprs of goal/tasks).
        if key in _SUBSTANCE_KEYS and not isinstance(base_val, (str, list)):
            if len(repr(prop_val)) < len(repr(base_val)):
                return False, f"substance key '{key}' was shortened"

    return True, ""
