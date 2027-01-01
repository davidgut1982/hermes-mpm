"""What the host's delegate_task accepts, asked of hermes-agent v1.1 itself."""

from __future__ import annotations

import logging

logger = logging.getLogger("hermes_mpm")

BACKEND = "model_map"


def configured_options() -> list[str]:
    """Return the names stock accepts for a task's ``option`` right now.

    Why: stock refuses a task whose ``option`` it does not declare, so the plugin
    must never send a name of its own invention (such as a bundled archetype).
    What: the ``option`` enum of the backend the running session's
    ``delegate_task`` was built from; empty unless that backend is ``model_map``.
    Test: configure two model_map options and assert exactly those names; switch
    the backend off and assert an empty list.
    """
    try:
        from agent.delegation_backends import pinned_backend
        from agent.subagent_lifecycle import get_active_subagent_parent
        from agent.subagents.config import _load_config
        from agent.subagents.routes import schema_extension

        config = _load_config()
        backend = pinned_backend(get_active_subagent_parent()) or config.get("backend")
        if backend != BACKEND:
            return []
        params, _ = schema_extension({**config, "backend": backend})
        return list(params.get("option", {}).get("enum", []))
    except Exception as exc:  # no host, or its internals moved: offer nothing
        logger.debug("hermes-mpm: cannot read delegation options: %s", exc)
        return []


def settings_option_names() -> list[str]:
    """Return the option names written in config, for use at plugin load.

    Why: the tool schema is built while plugins load, when the model_map provider
    may not be registered yet, so ``configured_options`` cannot be relied on.
    What: ``delegation.backends.model_map.options[].name`` in config order, or
    empty when the backend is not model_map.
    Test: configure two options and assert the registered enum lists both.
    """
    try:
        from agent.subagents.config import _load_config

        config = _load_config()
        if config.get("backend") != BACKEND:
            return []
        options = config["backends"][BACKEND]["options"]
        names = (str(o.get("name") or "").strip() for o in options if isinstance(o, dict))
        return list(dict.fromkeys(filter(None, names)))
    except Exception as exc:
        logger.debug("hermes-mpm: cannot read delegation settings: %s", exc)
        return []


def route_error(task: dict) -> str | None:
    """Return why stock could not start this task on its ``option``, or None.

    Why: a configured option can still be unrunnable (a toolset cap the parent
    cannot meet, a provider without a key), and adding it would turn a working
    call into a refusal.
    What: asks stock's ``resolve_task_routes``, the call a spawn makes before it
    builds a child. It starts no child; resolving credentials may refresh a
    provider token, exactly as the spawn itself would.
    Test: cap an option to a toolset the parent lacks; assert a reason.
    """
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent
        from agent.subagents.config import _load_config
        from agent.subagents.routes import resolve_task_routes

        routes, error = resolve_task_routes([task], _load_config(), get_active_subagent_parent())
        return error or routes[0].error
    except Exception as exc:  # cannot tell: treat as unrunnable and leave the call alone
        return f"could not check the route: {exc}"


def is_valid_task(task: dict) -> bool:
    """Return whether stock's ``tasks=[...]`` form accepts this single task.

    Why: the list form rejects goals the single-``goal`` form allows (template
    markers, placeholders), so wrapping such a goal would break a working call.
    What: runs stock's own batch validation on a one-entry list.
    Test: a goal containing ``<feature name>`` returns False; plain prose True.
    """
    try:
        from tools.delegate_tool_tasks import _validate_batch_tasks

        return _validate_batch_tasks([task]) is None
    except Exception as exc:
        logger.debug("hermes-mpm: cannot validate a delegation task: %s", exc)
        return False
