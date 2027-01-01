"""Tests for EDIT 1-4: schema steering, profile enum, _DECOMPOSE_HINT, and profile injector.

Why: Four changes ship together (schema description, enum population, delegate-by-default
hint, conservative middleware injector) and each needs independent verification so a
regression in one is immediately localizable.
What: Covers ORCHESTRATE_SCHEMA structure, profile enum presence, _DECOMPOSE_HINT
content, list_archetypes() completeness, and the _make_delegate_profile_injector()
callback behavior (passthrough, single-goal inference, tasks-list form, ambiguous cases).
Test: pytest src/hermes_mpm/tests/test_delegation_profiles.py
"""

from __future__ import annotations

import pytest

import hermes_mpm
from hermes_mpm import orchestrator, profiles, stock


@pytest.fixture(autouse=True)
def every_archetype_configured(monkeypatch):
    """Stand in for the host: every bundled archetype is a configured option.

    The host-backed behavior is covered by test_contract_stock.py.
    """
    monkeypatch.setattr(stock, "configured_options", profiles.list_archetypes)
    monkeypatch.setattr(stock, "is_valid_task", lambda task: True)
    monkeypatch.setattr(stock, "route_error", lambda task: None)


# ── EDIT 1: ORCHESTRATE_SCHEMA steering ─────────────────────────────────────


def test_schema_description_contains_delegate():
    """ORCHESTRATE_SCHEMA description must steer the model to delegate substantive work.

    Why: The old description said 'Fan out 2+ INDEPENDENT subtasks' which implied you
    always needed multiple tasks. The new description makes single-task delegation
    the default and mentions the specialist routing purpose.
    What: Assert the description contains the word 'Delegate' (case-sensitive as
    specified) and references 'profile'.
    Test: this assertion.
    """
    desc = orchestrator.ORCHESTRATE_SCHEMA["description"]
    assert "Delegate" in desc, f"description must contain 'Delegate', got: {desc[:120]!r}"
    assert "profile" in desc, f"description must reference 'profile', got: {desc[:120]!r}"


def test_schema_subtasks_description_updated():
    """subtasks array description must explain single-subtask delegation is valid.

    Why: Old description said '2+ to get fan-out' implying a minimum of 2. New
    description clarifies a single subtask is the single-specialist path.
    What: Assert the subtasks description contains 'single subtask' and does not
    say 'Supply 2+'.
    Test: this assertion.
    """
    subtasks_desc = (
        orchestrator.ORCHESTRATE_SCHEMA["parameters"]["properties"]["subtasks"]["description"]
    )
    assert "single subtask" in subtasks_desc.lower() or "one subtask" in subtasks_desc.lower(), (
        f"subtasks description must describe single-subtask delegation, got: {subtasks_desc!r}"
    )
    # Old text that implied minimum 2 must be gone
    assert "Supply 2+" not in subtasks_desc, (
        "Old 'Supply 2+' phrasing must be removed from subtasks description"
    )


def test_schema_subtasks_min_items_is_1():
    """minItems must remain 1 — single-task delegation must be valid per schema.

    Why: Lowering to 1 is part of the spec to allow single-specialist dispatch.
    What: Assert minItems == 1.
    Test: this assertion.
    """
    min_items = (
        orchestrator.ORCHESTRATE_SCHEMA["parameters"]["properties"]["subtasks"].get("minItems")
    )
    assert min_items == 1, f"subtasks minItems must be 1, got {min_items!r}"


def test_schema_profile_field_has_enum():
    """profile field must have a non-empty enum listing valid archetype names.

    Why: EDIT 1d populates the enum from profiles.list_archetypes() at import time
    so the model only sees valid specialist names. Without the enum the model must
    guess profile names, leading to validation errors.
    What: Assert the profile field has an 'enum' key and it is non-empty.
    Test: this assertion.
    """
    profile_field = (
        orchestrator.ORCHESTRATE_SCHEMA["parameters"]["properties"]["subtasks"]["items"][
            "properties"
        ]["profile"]
    )
    assert "enum" in profile_field, (
        "profile field must have an 'enum' key populated from list_archetypes()"
    )
    enum_vals = profile_field["enum"]
    assert isinstance(enum_vals, list) and len(enum_vals) > 0, (
        f"profile enum must be a non-empty list, got {enum_vals!r}"
    )


def test_schema_profile_enum_contains_core_archetypes():
    """profile enum must include the four key archetypes referenced by the spec.

    Why: These four are the most commonly routed profiles; if they are missing the
    enum blocks valid delegation.
    What: Assert 'engineer', 'kb', 'ops', 'search' all appear in the enum.
    Test: this assertion.
    """
    enum_vals = (
        orchestrator.ORCHESTRATE_SCHEMA["parameters"]["properties"]["subtasks"]["items"][
            "properties"
        ]["profile"].get("enum", [])
    )
    for required in ("engineer", "kb", "ops", "search"):
        assert required in enum_vals, (
            f"profile enum must contain '{required}', got {enum_vals!r}"
        )


# ── EDIT 3: profiles.list_archetypes() includes the four new names ────────────


def test_list_archetypes_includes_new_profiles():
    """profiles.list_archetypes() must include the four profiles added in EDIT 3.

    Why: mcp-builder, version-control, calendar-complex, calendar-propose were
    present in the live engine config but missing (or already present) from the
    bundled YAML. EDIT 3 confirmed/added them so list_archetypes() matches the
    engine's resolvable set.
    What: Assert all four names appear in list_archetypes().
    Test: this assertion.
    """
    archetypes = profiles.list_archetypes()
    for name in ("mcp-builder", "version-control", "calendar-complex", "calendar-propose"):
        assert name in archetypes, (
            f"list_archetypes() must include '{name}', got {archetypes!r}"
        )


# ── EDIT 2: _DECOMPOSE_HINT delegate-by-default content ─────────────────────


def test_decompose_hint_contains_delegate():
    """_DECOMPOSE_HINT must open with a delegate-first directive.

    Why: The new hint changes the framing from 'batch parallel lookups' to
    'you are an orchestrator, delegate substantive work'. The word 'DELEGATE'
    (uppercase) must appear near the start to set the right mental model.
    What: Assert 'DELEGATE' appears in _DECOMPOSE_HINT.
    Test: this assertion.
    """
    assert "DELEGATE" in hermes_mpm._DECOMPOSE_HINT, (
        "_DECOMPOSE_HINT must contain 'DELEGATE' to establish delegate-first framing"
    )


def test_decompose_hint_references_orchestrate_tool():
    """_DECOMPOSE_HINT must name hermes_mpm_orchestrate as the delegation vehicle.

    Why: Without naming the tool the model cannot act on the instruction.
    What: Assert 'hermes_mpm_orchestrate' appears in _DECOMPOSE_HINT.
    Test: this assertion.
    """
    assert "hermes_mpm_orchestrate" in hermes_mpm._DECOMPOSE_HINT, (
        "_DECOMPOSE_HINT must reference 'hermes_mpm_orchestrate'"
    )


def test_decompose_hint_references_engineer_profile():
    """_DECOMPOSE_HINT must mention the engineer profile for code/implement routing.

    Why: engineer is the primary code-work archetype; the hint must guide the model
    to use it so code requests are not handled inline.
    What: Assert 'engineer' appears in _DECOMPOSE_HINT.
    Test: this assertion.
    """
    assert "engineer" in hermes_mpm._DECOMPOSE_HINT, (
        "_DECOMPOSE_HINT must reference the 'engineer' profile"
    )


def test_decompose_hint_does_not_contain_old_do_not_orchestrate_phrasing():
    """_DECOMPOSE_HINT must not contain the old 'do NOT orchestrate' phrasing.

    Why: The old hint had '(A) SAME-kind … → emit the calls in parallel yourself;
    do NOT orchestrate.' That framing suppressed orchestration on same-kind tasks.
    The new hint removes this restriction.
    What: Assert 'do NOT orchestrate' is absent from _DECOMPOSE_HINT.
    Test: this assertion.
    """
    assert "do NOT orchestrate" not in hermes_mpm._DECOMPOSE_HINT, (
        "_DECOMPOSE_HINT must not contain 'do NOT orchestrate' (old suppression framing)"
    )


# ── EDIT 4: _make_delegate_profile_injector middleware ───────────────────────


@pytest.fixture()
def injector():
    """Return a fresh injector callback for each test.

    Why: _make_delegate_profile_injector() closes over the KEYWORD_PROFILE map but
    reads list_archetypes() dynamically on each call, so a fresh instance per test
    is safe and avoids state leakage.
    What: Returns the cb(tool_name, args, **kwargs) callable.
    Test: used by all injector tests below.
    """
    return hermes_mpm._make_delegate_profile_injector()


def test_injector_passthrough_non_delegate_tool(injector):
    """Injector must return None for any tool_name other than 'delegate_task'.

    Why: The middleware is registered globally; it must be a no-op for all other tools.
    What: Call with tool_name='some_other_tool' and assert None is returned.
    Test: this assertion.
    """
    result = injector("some_other_tool", {"goal": "implement retry logic"})
    assert result is None, (
        f"injector must return None for non-delegate_task tools, got {result!r}"
    )


def test_injector_passthrough_when_profile_already_set(injector):
    """Injector must return None when a top-level profile is already present.

    Why: The injector must never overwrite an explicit profile choice.
    What: Call with a pre-set profile field and assert None is returned.
    Test: this assertion.
    """
    result = injector(
        "delegate_task",
        {"goal": "implement retry logic", "profile": "engineer"},
    )
    assert result is None, (
        f"injector must return None when profile is already set, got {result!r}"
    )


def test_injector_injects_debugger_for_traceback_goal(injector):
    """Single-goal form: a traceback/debug goal must get profile='debugger'.

    Why: 'debug' and 'traceback' are high-precision signals for the debugger profile.
    What: goal containing 'debug this traceback' -> inferred profile 'debugger'.
    Test: assert result is not None and result['args']['tasks'][0]['option'] == 'debugger'.
    """
    result = injector(
        "delegate_task",
        {"goal": "please debug this traceback and find the root cause"},
    )
    assert result is not None, (
        "injector must inject 'debugger' profile for traceback goal"
    )
    assert result["args"]["tasks"][0]["option"] == "debugger", (
        f"expected profile='debugger', got {result['args'].get('profile')!r}"
    )


def test_injector_returns_none_for_ambiguous_goal(injector):
    """Single-goal form: a goal matching multiple profiles must not be injected.

    Why: The injector is conservative — 0 or >1 profile matches means no injection.
    What: A goal mentioning both 'implement' (engineer) and 'proxmox' (homelab)
    must cause the injector to return None.
    Test: assert result is None.
    """
    result = injector(
        "delegate_task",
        {"goal": "implement a proxmox provisioning script"},
    )
    assert result is None, (
        f"injector must return None for ambiguous goals (multiple profile matches), got {result!r}"
    )


def test_injector_tasks_list_injects_ops_for_service_goal(injector):
    """Tasks-list form: a task goal matching 'ops' keywords gets profile='ops'.

    Why: delegate_task accepts {tasks: [{profile, goal}]} for batch dispatch.
    The injector must handle this form and set profile on tasks that lack one.
    What: A task with goal 'restart the service on the cluster' and no profile
    should get profile='ops' injected.
    Test: assert result is not None and mutated task has profile='ops'.
    """
    args = {
        "tasks": [
            {"goal": "restart the service on the cluster"},
        ]
    }
    result = injector("delegate_task", args)
    assert result is not None, (
        "injector must inject 'ops' profile for service/cluster task"
    )
    assert result["args"]["tasks"][0]["option"] == "ops", (
        f"expected task profile='ops', got {result['args']['tasks'][0].get('profile')!r}"
    )


def test_injector_tasks_list_leaves_existing_profile_unchanged(injector):
    """Tasks-list form: a task that already has a profile must not be mutated.

    Why: The injector must never overwrite explicit profile choices in the tasks list.
    What: Two tasks: first has profile='engineer' (must be preserved), second has
    no profile and a traceback goal (must get 'debugger').
    Test: first task profile unchanged; second task gets 'debugger'.
    """
    args = {
        "tasks": [
            {"goal": "implement the feature", "option": "engineer"},
            {"goal": "debug this traceback"},
        ]
    }
    result = injector("delegate_task", args)
    assert result is not None, (
        "injector must mutate the profileless task and return non-None"
    )
    tasks = result["args"]["tasks"]
    assert tasks[0]["option"] == "engineer", (
        f"pre-set profile 'engineer' must be preserved, got {tasks[0].get('option')!r}"
    )
    assert tasks[1]["option"] == "debugger", (
        f"profileless traceback task must get 'debugger', got {tasks[1].get('option')!r}"
    )


def test_injector_returns_none_when_no_match(injector):
    """Single-goal form: a goal with no keyword hits must not be injected.

    Why: Zero matches = no unambiguous specialist -> conservative no-op.
    What: A vague goal like 'help me with my task' matches no keywords.
    Test: assert result is None.
    """
    result = injector(
        "delegate_task",
        {"goal": "help me with my task please"},
    )
    assert result is None, (
        f"injector must return None when no keywords match, got {result!r}"
    )


# ── Regression tests for FIX 1 & FIX 2 (false-positive keywords) ─────────────


def test_injector_bare_deploy_returns_none(injector):
    """FIX 1: bare 'deploy' goal must NOT inject ops (false-positive fix).

    Why: The old 'deploy ' keyword (with trailing space) matched a bare goal
    because goal_text was built as goal + ' ' + context before stripping, making
    'deploy' become 'deploy ' internally. Stripping goal_text and tightening the
    keyword to 'deploy to'/'deploy the' removes the false positive.
    What: cb("delegate_task", {"goal": "deploy"}) must return None.
    Test: assert result is None.
    """
    result = injector("delegate_task", {"goal": "deploy"})
    assert result is None, (
        f"bare 'deploy' goal must not trigger ops injection (false positive), got {result!r}"
    )


def test_injector_real_deploy_injects_ops(injector):
    """FIX 1: a real deploy instruction must still inject ops profile.

    Why: Tightening 'deploy ' to 'deploy to'/'deploy the' must not break
    legitimate deploy delegation goals.
    What: A goal containing 'deploy the gateway to the cluster' matches 'deploy the'
    AND 'cluster' (both ops keywords) -- still a single profile (ops), so injection
    must occur.
    Test: assert result is not None and profile == 'ops'.
    """
    result = injector(
        "delegate_task",
        {"goal": "deploy the gateway to the cluster"},
    )
    assert result is not None, (
        "real deploy goal ('deploy the gateway to the cluster') must inject 'ops' profile"
    )
    assert result["args"]["tasks"][0]["option"] == "ops", (
        f"expected profile='ops', got {result['args'].get('profile')!r}"
    )


def test_injector_latest_commit_returns_none(injector):
    """FIX 2: 'get the latest commit' must NOT inject search (false-positive fix).

    Why: The standalone 'latest' keyword matched 'get the latest commit',
    'latest version of X', etc. -- all non-search goals. Replacing 'latest' with
    phrase forms ('latest news', 'latest research', 'search for the latest')
    removes this false positive.
    What: cb("delegate_task", {"goal": "get the latest commit"}) must return None.
    Test: assert result is None.
    """
    result = injector("delegate_task", {"goal": "get the latest commit"})
    assert result is None, (
        f"'get the latest commit' must not trigger search injection (false positive), "
        f"got {result!r}"
    )


def test_injector_latest_news_injects_search(injector):
    """FIX 2: a real 'latest news' search goal must still inject search profile.

    Why: Replacing 'latest' with 'latest news'/'latest research'/'search for the
    latest' must not break legitimate search delegation goals.
    What: A goal containing 'latest news on AI regulation' matches 'latest news'
    -> search. No other category matches -> single match -> inject 'search'.
    Test: assert result is not None and profile == 'search'.
    """
    result = injector(
        "delegate_task",
        {"goal": "latest news on AI regulation"},
    )
    assert result is not None, (
        "real search goal ('latest news on AI regulation') must inject 'search' profile"
    )
    assert result["args"]["tasks"][0]["option"] == "search", (
        f"expected profile='search', got {result['args'].get('profile')!r}"
    )
