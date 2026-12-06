"""Tests for the pre_child_build profile-application hook (E2 migration).

Why: E2 (profile= delegation) was a core edit inside hermes-agent's
``_build_child_agent``. The generic ``pre_child_build`` core seam lets us move
that behaviour into this plugin: resolve the named profile from THIS plugin's
profiles module and return construction overrides (toolsets/model/provider/
max_iterations/system_prompt). The load-bearing behaviour is the toolset
override — a profile grants the child MCP toolsets the parent never loaded.
What: exercises ``profile_apply.make_pre_child_build_hook()`` — the callback a
plugin registers for the ``pre_child_build`` hook — with real profile
resolution (no mocks of the plugin logic; profiles module reads the shipped
YAML).
Test: see individual docstrings.
"""

from __future__ import annotations

import pytest

from hermes_mpm import profile_apply, profiles


@pytest.fixture()
def hook():
    """Return a fresh pre_child_build callback.

    Why: the factory closes over nothing stateful, but a fresh instance per
    test matches the injector-test convention and avoids surprises.
    What: returns the cb(**params) callable.
    Test: used by all tests below.
    """
    return profile_apply.make_pre_child_build_hook()


def _known_profile_with_toolsets() -> str:
    """Pick a real shipped profile that declares a non-empty toolsets list.

    Why: the toolset-bypass assertion needs a profile that actually has
    toolsets; hard-coding a name couples the test to YAML churn.
    What: returns the first archetype whose profile dict has a non-empty
    toolsets list.
    Test: used by the toolset-override test.
    """
    for name in profiles.list_archetypes():
        p = profiles.get_profile(name)
        ts = p.get("toolsets")
        if isinstance(ts, list) and ts:
            return name
    raise AssertionError("no shipped profile has a non-empty toolsets list")


def test_no_profile_in_task_spec_is_passthrough(hook):
    """No profile key in task_spec -> hook returns None (no override).

    Why: profile-less delegation must be untouched — the seam is a no-op.
    What: call with task_spec lacking 'profile'; assert None.
    Test: this assertion.
    """
    out = hook(goal="do x", task_spec={}, enabled_toolsets=["terminal"], model="m")
    assert out is None, f"expected passthrough, got {out!r}"


def test_unknown_profile_is_passthrough(hook):
    """An unknown profile name -> hook returns None and never raises.

    Why: a misrouted/typo'd profile must degrade gracefully, not break
    delegation (core wraps hook errors, but the plugin should be clean too).
    What: task_spec={'profile': 'does-not-exist'}; assert None.
    Test: this assertion.
    """
    out = hook(
        goal="do x", task_spec={"profile": "no-such-profile-xyz"}, enabled_toolsets=["terminal"]
    )
    assert out is None, f"unknown profile must be passthrough, got {out!r}"


def test_known_profile_overrides_toolsets_model(hook):
    """A known profile returns its toolsets as enabled_toolsets + its model.

    Why: THIS is the load-bearing migration — the profile's declared toolsets
    become the child's enabled_toolsets (bypassing parent intersection, which
    the core hook applies verbatim), and the profile's model is pinned.
    What: resolve a real profile with toolsets; assert the override dict maps
    toolsets->enabled_toolsets and model->model.
    Test: this assertion.
    """
    name = _known_profile_with_toolsets()
    prof = profiles.get_profile(name)

    out = hook(
        goal="do x",
        task_spec={"profile": name},
        enabled_toolsets=["terminal"],
        model="parent/model",
    )

    assert isinstance(out, dict), f"known profile must return an override dict, got {out!r}"
    assert out["enabled_toolsets"] == list(prof["toolsets"]), out.get("enabled_toolsets")
    if prof.get("model"):
        assert out["model"] == prof["model"], out.get("model")


def test_profile_max_iterations_mapped(hook):
    """A profile's max_iterations is returned as an override when present.

    Why: profiles pin a per-child iteration budget; core now honours it via the
    hook (unlike stock delegate_task, which ignores caller max_iterations).
    What: find a profile with max_iterations; assert it maps through.
    Test: this assertion.
    """
    name = None
    for n in profiles.list_archetypes():
        if profiles.get_profile(n).get("max_iterations"):
            name = n
            break
    if name is None:
        pytest.skip("no shipped profile declares max_iterations")
    prof = profiles.get_profile(name)

    out = hook(goal="do x", task_spec={"profile": name}, enabled_toolsets=["terminal"])
    assert out is not None
    assert out["max_iterations"] == int(prof["max_iterations"]), out.get("max_iterations")


def test_profile_system_prompt_inline_mapped(hook, tmp_path, monkeypatch):
    """An inline system_prompt in a profile maps to ephemeral_system_prompt.

    Why: a profile can replace the child's system prompt; the override key the
    core hook honours is ``ephemeral_system_prompt``.
    What: inject a synthetic profile with an inline system_prompt via the
    plugin's resolver, assert it maps through. Uses a stub profile dict so the
    test does not depend on a shipped profile having an inline prompt.
    Test: this assertion.
    """
    def fake_get_profile(nm):
        assert nm == "synthetic"
        return {"system_prompt": "You are a specialist.", "toolsets": ["terminal"]}

    monkeypatch.setattr(profile_apply.profiles, "get_profile", fake_get_profile)
    monkeypatch.setattr(profile_apply.profiles, "list_archetypes", lambda: ["synthetic"])

    out = hook(goal="do x", task_spec={"profile": "synthetic"}, enabled_toolsets=["terminal"])
    assert out is not None
    assert out["ephemeral_system_prompt"] == "You are a specialist.", out


def test_profile_system_prompt_file_read(hook, tmp_path, monkeypatch):
    """A profile's system_prompt_file is read into ephemeral_system_prompt.

    Why: shipped profiles use system_prompt_file (a path), not inline text; the
    plugin must read the file at resolution time.
    What: write a temp prompt file, stub a profile pointing at it, assert the
    file contents become ephemeral_system_prompt.
    Test: this assertion.
    """
    spf = tmp_path / "specialist.md"
    spf.write_text("FILE PROMPT BODY", encoding="utf-8")

    def fake_get_profile(nm):
        return {"system_prompt_file": str(spf), "toolsets": ["terminal"]}

    monkeypatch.setattr(profile_apply.profiles, "get_profile", fake_get_profile)
    monkeypatch.setattr(profile_apply.profiles, "list_archetypes", lambda: ["synthetic"])

    out = hook(goal="do x", task_spec={"profile": "synthetic"}, enabled_toolsets=["terminal"])
    assert out is not None
    assert out["ephemeral_system_prompt"] == "FILE PROMPT BODY", out.get("ephemeral_system_prompt")


def test_profile_without_toolsets_does_not_override_toolsets(hook, monkeypatch):
    """A toolset-less profile must NOT emit enabled_toolsets (bypass guard).

    Why: the original E2 security fix (#32668/#32727) — a profile with no
    toolsets list must not activate the MCP bypass, i.e. the child keeps the
    parent-intersected toolsets. The plugin must not return enabled_toolsets
    in that case.
    What: stub a profile with only a model; assert the override dict omits
    enabled_toolsets but still carries model.
    Test: this assertion.
    """
    def fake_get_profile(nm):
        return {"model": "some/model"}  # no toolsets

    monkeypatch.setattr(profile_apply.profiles, "get_profile", fake_get_profile)
    monkeypatch.setattr(profile_apply.profiles, "list_archetypes", lambda: ["modelonly"])

    out = hook(goal="do x", task_spec={"profile": "modelonly"}, enabled_toolsets=["terminal"])
    assert out is not None
    assert "enabled_toolsets" not in out, f"toolset-less profile overrode toolsets: {out!r}"
    assert out["model"] == "some/model"


def test_non_utf8_prompt_file_degrades_prompt_only(hook, tmp_path, monkeypatch):
    """A non-UTF-8 system_prompt_file degrades ONLY the prompt, not all overrides.

    Why: review F1 — read_text(encoding="utf-8") raises UnicodeDecodeError (a
    ValueError), which must be caught in _resolve_system_prompt so it does not
    escape and cause the blanket handler to drop model/toolsets too.
    What: write raw non-UTF-8 bytes to the prompt file, stub a profile with a
    model + that file; assert the override dict still has the model and simply
    omits ephemeral_system_prompt.
    Test: this assertion.
    """
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00bad bytes")  # invalid UTF-8

    def fake_get_profile(nm):
        return {"model": "safe/model", "system_prompt_file": str(bad)}

    monkeypatch.setattr(profile_apply.profiles, "get_profile", fake_get_profile)
    monkeypatch.setattr(profile_apply.profiles, "list_archetypes", lambda: ["bad"])

    out = hook(goal="do x", task_spec={"profile": "bad"}, enabled_toolsets=["terminal"])
    assert out is not None, "non-UTF-8 prompt must not wipe out the whole override"
    assert out["model"] == "safe/model", out
    assert "ephemeral_system_prompt" not in out, "unreadable prompt must be omitted, not empty"


def test_empty_prompt_file_omits_prompt(hook, tmp_path, monkeypatch):
    """An empty/whitespace-only prompt file omits ephemeral_system_prompt.

    Why: review F2 — a blank file must fall back to the child default prompt,
    not replace it with "" (which core would honour via `is not None`).
    What: write a whitespace-only file; assert model survives and prompt is
    omitted.
    Test: this assertion.
    """
    blank = tmp_path / "blank.md"
    blank.write_text("   \n\t\n", encoding="utf-8")

    def fake_get_profile(nm):
        return {"model": "safe/model", "system_prompt_file": str(blank)}

    monkeypatch.setattr(profile_apply.profiles, "get_profile", fake_get_profile)
    monkeypatch.setattr(profile_apply.profiles, "list_archetypes", lambda: ["blank"])

    out = hook(goal="do x", task_spec={"profile": "blank"}, enabled_toolsets=["terminal"])
    assert out is not None
    assert out["model"] == "safe/model"
    assert "ephemeral_system_prompt" not in out, "empty prompt file must be omitted"


def test_hook_name_set(hook):
    """The callback carries a stable __name__ for logging/debugging.

    Why: invoke_hook logs the callback name on error; an anonymous lambda is
    unhelpful.
    What: assert __name__ is the documented name.
    Test: this assertion.
    """
    assert hook.__name__ == "hermes_mpm_pre_child_build", hook.__name__
