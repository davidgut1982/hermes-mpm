"""E2 profile= delegation, implemented as a ``pre_child_build`` plugin hook.

Why: ``profile=`` on ``delegate_task`` used to be a core edit inside
hermes-agent's ``_build_child_agent`` (load named agent profiles, apply their
model/toolsets/system_prompt/max_iterations to each delegated child). Carrying
that edit on every deploy branch is the exact burden hermes-prod#4 removes.
Core now exposes a generic, profile-agnostic ``pre_child_build`` seam fired
immediately before the child AIAgent is constructed; this module is the plugin
side that reads a profile NAME off the opaque ``task_spec`` and returns the
corresponding construction overrides. All profile semantics live HERE, so the
core seam stays clean enough to upstream.

What: ``make_pre_child_build_hook()`` returns the callback a plugin registers
for ``pre_child_build``. The callback:
  1. Reads ``task_spec["profile"]`` (the injected/explicit profile name).
  2. Resolves it via this plugin's :mod:`hermes_mpm.profiles` (the shipped
     ``data/profiles.default.yaml``) — NOT the core config.
  3. Returns an override dict for the core hook's whitelist
     (``enabled_toolsets``, ``model``, ``provider``, ``max_iterations``,
     ``ephemeral_system_prompt``), or ``None`` to leave construction unchanged.

Load-bearing behaviour: a profile's non-empty ``toolsets`` list becomes the
child's ``enabled_toolsets`` verbatim, which the core hook applies WITHOUT the
parent-intersection — the MCP toolset bypass. A toolset-less profile does NOT
emit ``enabled_toolsets`` (the empty-profile bypass guard, #32668/#32727).

Test: ``tests/test_profile_apply.py``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from . import profiles

logger = logging.getLogger(__name__)

# Profile field -> core pre_child_build override key. Only these are honoured
# by the core hook's whitelist; anything else in a profile is ignored here.
_MODEL_FIELD = "model"
_PROVIDER_FIELD = "provider"
_MAX_ITER_FIELD = "max_iterations"
_TOOLSETS_FIELD = "toolsets"


def _resolve_system_prompt(prof: Dict[str, Any], name: str) -> Optional[str]:
    """Resolve a profile's system prompt to literal non-empty text, or None.

    Why: shipped profiles use ``system_prompt_file`` (a path); some use inline
    ``system_prompt``. The core override key is ``ephemeral_system_prompt``,
    which needs literal text. A bad/empty prompt source must degrade ONLY the
    prompt (fall back to the child's default), never discard the whole profile.
    What: returns inline ``system_prompt`` if non-empty, else reads
    ``system_prompt_file`` (expanding ~/$VARS). Returns None on: neither field,
    a read error (missing path OR non-UTF-8 bytes), or empty/whitespace-only
    content — each logged. Critically, it catches both OSError AND
    UnicodeDecodeError (a ValueError subclass ``read_text`` raises on non-UTF-8
    bytes) so a corrupt file degrades the prompt here instead of escaping to
    the caller's blanket handler and dropping every override.
    Test: inline -> text; valid file -> contents; empty/whitespace file ->
    None; missing/non-UTF-8 file -> None (no exception escapes).
    """
    inline = prof.get("system_prompt")
    if isinstance(inline, str) and inline.strip():
        return inline
    spf = prof.get("system_prompt_file")
    if not spf:
        return None
    try:
        path = Path(os.path.expanduser(os.path.expandvars(str(spf))))
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "hermes_mpm.pre_child_build: cannot read system_prompt_file %r for "
            "profile %r (%s); leaving child prompt unchanged",
            spf,
            name,
            exc,
        )
        return None
    if not text.strip():
        # Empty / whitespace-only file: match the inline-empty behaviour and
        # fall back to the child's default prompt rather than blanking it.
        logger.warning(
            "hermes_mpm.pre_child_build: system_prompt_file %r for profile %r "
            "is empty; leaving child prompt unchanged",
            spf,
            name,
        )
        return None
    return text


def _build_overrides(name: str) -> Optional[Dict[str, Any]]:
    """Resolve a profile name into a pre_child_build override dict.

    Why: single place that maps a profile's fields onto the core hook's
    whitelist, with the toolset-bypass guard.
    What: returns {override_key: value, ...} or None if the name is unknown.
    Only emits ``enabled_toolsets`` when the profile declares a NON-EMPTY
    toolsets list (empty-profile bypass guard). ``max_iterations`` is coerced
    to int (a YAML string budget must fail loud here, not corrupt the child).
    Test: known profile w/ toolsets -> enabled_toolsets set; model-only
    profile -> no enabled_toolsets; unknown -> None.
    """
    try:
        prof = profiles.get_profile(name)
    except KeyError:
        logger.info(
            "hermes_mpm.pre_child_build: unknown profile %r (have: %s); passthrough",
            name,
            ", ".join(profiles.list_archetypes()) or "(none)",
        )
        return None

    overrides: Dict[str, Any] = {}

    toolsets = prof.get(_TOOLSETS_FIELD)
    if isinstance(toolsets, list) and toolsets:
        # Load-bearing: verbatim profile toolsets become the child's
        # enabled_toolsets; the core hook applies them without parent
        # intersection (MCP bypass). Independent copy so nothing aliases the
        # cached profiles dict.
        overrides["enabled_toolsets"] = list(toolsets)

    model = prof.get(_MODEL_FIELD)
    if model:
        overrides["model"] = model

    provider = prof.get(_PROVIDER_FIELD)
    if provider:
        overrides["provider"] = provider

    max_iter = prof.get(_MAX_ITER_FIELD)
    if max_iter is not None:
        try:
            overrides["max_iterations"] = int(max_iter)
        except (TypeError, ValueError):
            logger.warning(
                "hermes_mpm.pre_child_build: profile %r has non-int "
                "max_iterations %r; ignoring it",
                name,
                max_iter,
            )

    prompt = _resolve_system_prompt(prof, name)
    if prompt is not None:
        overrides["ephemeral_system_prompt"] = prompt

    return overrides or None


def make_pre_child_build_hook():
    """Return the ``pre_child_build`` callback that applies profile= overrides.

    Why: the plugin registers this via ``ctx.register_hook('pre_child_build',
    …)``. It is the plugin half of the E2 migration — the core seam is generic;
    all profile knowledge is here.
    What: returns ``cb(**params)`` matching the hook contract. Reads
    ``params['task_spec']['profile']``; returns an override dict for a known
    profile, or None (passthrough) for no-profile / unknown-profile / resolver
    error. Wrapped so a resolver bug can never break delegation.
    Test: see ``tests/test_profile_apply.py`` — no-profile -> None, unknown ->
    None, known-with-toolsets -> enabled_toolsets override, etc.
    """

    def cb(**params: Any) -> Optional[Dict[str, Any]]:
        try:
            task_spec = params.get("task_spec") or {}
            if not isinstance(task_spec, dict):
                return None
            name = (task_spec.get("profile") or "").strip()
            if not name:
                return None  # profile-less delegation — leave construction as-is
            overrides = _build_overrides(name)
            if overrides:
                logger.info(
                    "[MPM-PROFILE] pre_child_build applying profile=%r overrides=%s",
                    name,
                    sorted(overrides),
                )
            return overrides
        except Exception:  # noqa: BLE001 - hook error must never break delegation
            logger.debug("hermes_mpm.pre_child_build hook failed", exc_info=True)
            return None

    cb.__name__ = "hermes_mpm_pre_child_build"
    return cb
