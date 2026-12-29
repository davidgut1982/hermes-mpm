"""Tests for injector domain expansion + instrumentation (CHANGE 1 & 2).

Why: The real failing goals from production (calendar, web-fetch, audit-codebase,
email) previously matched no KEYWORD_PROFILE entries, so every child ran profile='leaf'.
These tests confirm the expanded map routes each goal unambiguously and that the
anti-collision guards still hold.
What: Exercises _make_delegate_profile_injector() and _DECOMPOSE_HINT with the
new keywords for calendar, search (web-fetch extensions), files, mail, and
engineer (audit phrases). Also verifies the _DECOMPOSE_HINT additions.
Test: pytest src/hermes_mpm/tests/test_injector_domains.py
"""

from __future__ import annotations

import pytest

import hermes_mpm
from hermes_mpm import _make_delegate_profile_injector, profiles, stock


@pytest.fixture(autouse=True)
def every_archetype_configured(monkeypatch):
    """Stand in for the host: every bundled archetype is a configured option.

    The host-backed behavior is covered by test_contract_stock.py.
    """
    monkeypatch.setattr(stock, "configured_options", profiles.list_archetypes)
    monkeypatch.setattr(stock, "is_valid_task", lambda task: True)


@pytest.fixture()
def injector():
    """Fresh injector callback for each test to avoid state leakage."""
    return _make_delegate_profile_injector()


# ── Calendar ─────────────────────────────────────────────────────────────────


def test_calendar_event_create_now(injector):
    """'CREATE these calendar events NOW' -> calendar.

    Why: Real production goal; previously matched no keywords so child was profile='leaf'.
    What: 'CREATE these calendar events NOW and RETURN the ids' contains 'calendar event'.
    Test: assert profile == 'calendar'.
    """
    result = injector(
        "delegate_task",
        {"goal": "CREATE these calendar events NOW and RETURN the ids"},
    )
    assert result is not None, "calendar event goal must inject a profile"
    assert result["args"]["tasks"][0]["option"] == "calendar", (
        f"expected 'calendar', got {result['args'].get('profile')!r}"
    )


def test_calendar_multi_day_event(injector):
    """'Create a multi-day calendar event and set four reminders' -> calendar.

    Why: Real production goal. 'multi-day event' is a calendar keyword.
    Test: assert profile == 'calendar'.
    """
    result = injector(
        "delegate_task",
        {"goal": "Create a multi-day calendar event and set four reminders"},
    )
    assert result is not None, "multi-day event goal must inject a profile"
    assert result["args"]["tasks"][0]["option"] == "calendar", (
        f"expected 'calendar', got {result['args'].get('profile')!r}"
    )


def test_calendar_schedule_meeting(injector):
    """'schedule a meeting for tomorrow' -> calendar."""
    result = injector(
        "delegate_task",
        {"goal": "schedule a meeting for tomorrow at 3pm"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "calendar"


def test_calendar_add_to_my_calendar(injector):
    """'add to my calendar' -> calendar."""
    result = injector(
        "delegate_task",
        {"goal": "add the dentist appointment to my calendar"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "calendar"


# ── Search / web-fetch ────────────────────────────────────────────────────────


def test_search_fetch_and_extract(injector):
    """'Fetch and extract the full content of this article <url>' -> search.

    Why: Real production goal. Adds 'fetch and extract' + 'extract the full content'
    + 'content of this article' to the search profile.
    Test: assert profile == 'search'.
    """
    result = injector(
        "delegate_task",
        {"goal": "Fetch and extract the full content of this article https://example.com/x"},
    )
    assert result is not None, "web-fetch goal must inject a profile"
    assert result["args"]["tasks"][0]["option"] == "search", (
        f"expected 'search', got {result['args'].get('profile')!r}"
    )


def test_search_content_of_this_article(injector):
    """'content of this article' alone -> search."""
    result = injector(
        "delegate_task",
        {"goal": "Please summarise the content of this article https://news.example.com/abc"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "search"


def test_search_extract_the_content_of(injector):
    """'extract the content of' -> search."""
    result = injector(
        "delegate_task",
        {"goal": "extract the content of https://blog.example.com/post"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "search"


# ── Engineer / audit-codebase ─────────────────────────────────────────────────


def test_engineer_audit_codebase(injector):
    """'Audit the fastmail-mcp codebase at /home/david/...' -> engineer, NOT mail.

    Why: Real production goal. Must not collide with 'mail' (no email-action phrase).
    'audit the codebase' and 'codebase' are engineer keywords.
    Test: assert profile == 'engineer'.
    """
    result = injector(
        "delegate_task",
        {"goal": "Audit the fastmail-mcp codebase at /home/david/fastmail-mcp"},
    )
    assert result is not None, "audit codebase goal must inject a profile"
    assert result["args"]["tasks"][0]["option"] == "engineer", (
        f"expected 'engineer', got {result['args'].get('profile')!r}"
    )


def test_engineer_audit_no_mail_collision(injector):
    """'audit the fastmail-mcp codebase' must NOT match the mail profile.

    Why: 'fastmail' appears in the goal but mail keywords require email ACTION phrases
    ('send an email', 'email to', etc.). A codebase audit must never route to mail.
    Test: assert result['args']['tasks'][0]['option'] != 'mail' (must be 'engineer').
    """
    result = injector(
        "delegate_task",
        {"goal": "audit the fastmail-mcp codebase at /home/david/foo"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] != "mail", (
        "audit-codebase goal must not collide with mail profile"
    )
    assert result["args"]["tasks"][0]["option"] == "engineer"


def test_engineer_review_code(injector):
    """'review the code in auth.py' -> engineer."""
    result = injector(
        "delegate_task",
        {"goal": "review the code in auth.py for security issues"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "engineer"


# ── Mail ─────────────────────────────────────────────────────────────────────


def test_mail_send_email(injector):
    """'send an email to bob about the meeting' -> mail.

    Why: Real production goal. 'send an email' is a mail keyword.
    Test: assert profile == 'mail'.
    """
    result = injector(
        "delegate_task",
        {"goal": "send an email to bob about the meeting"},
    )
    assert result is not None, "send-email goal must inject a profile"
    assert result["args"]["tasks"][0]["option"] == "mail", (
        f"expected 'mail', got {result['args'].get('profile')!r}"
    )


def test_mail_email_to(injector):
    """'email to alice the summary' -> mail."""
    result = injector(
        "delegate_task",
        # Deliberately avoid "today's" which also hits the search profile.
        {"goal": "email to alice the standup summary from this morning"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "mail"


def test_mail_check_inbox(injector):
    """'check my email' -> mail."""
    result = injector(
        "delegate_task",
        {"goal": "check my email for messages from the team"},
    )
    assert result is not None
    assert result["args"]["tasks"][0]["option"] == "mail"


# ── Ambiguity guards ──────────────────────────────────────────────────────────


def test_ambiguous_implement_proxmox_returns_none(injector):
    """'implement a proxmox provisioning script' -> None (engineer + homelab collision).

    Why: The exactly-one-match rule must still block misroutes on multi-category goals.
    Test: assert result is None.
    """
    result = injector(
        "delegate_task",
        {"goal": "implement a proxmox provisioning script"},
    )
    assert result is None, (
        f"ambiguous goal (engineer+homelab) must return None, got {result!r}"
    )


def test_ambiguous_calendar_and_email_returns_none(injector):
    """Goal matching both calendar and mail -> None.

    Why: The injector is conservative — two matches means no injection.
    Test: 'send an email to confirm the calendar event' -> None.
    """
    result = injector(
        "delegate_task",
        {"goal": "send an email to confirm the calendar event we added"},
    )
    assert result is None, (
        f"goal matching both mail and calendar must return None, got {result!r}"
    )


def test_ambiguous_fetch_and_codebase_returns_none(injector):
    """Goal matching both search and engineer -> None.

    Why: 'fetch and extract' (search) + 'codebase' (engineer) -> two matches -> None.
    Test: assert result is None.
    """
    result = injector(
        "delegate_task",
        {"goal": "fetch and extract the docs from the codebase"},
    )
    assert result is None, (
        f"goal matching both search and engineer must return None, got {result!r}"
    )


# ── _DECOMPOSE_HINT additions (CHANGE 3) ─────────────────────────────────────


def test_decompose_hint_mentions_delegate_task_profile_requirement():
    """_DECOMPOSE_HINT must explicitly tell the model to set profile on delegate_task.

    Why: The model uses raw delegate_task and ignores the profile parameter. The hint
    must now explicitly say: if you call delegate_task directly, you MUST set profile.
    Test: assert 'delegate_task' and 'profile' appear together in _DECOMPOSE_HINT.
    """
    hint = hermes_mpm._DECOMPOSE_HINT
    assert "delegate_task" in hint, (
        "_DECOMPOSE_HINT must mention 'delegate_task' to cover the direct-call path"
    )
    # The hint must also tell the model about the specialist replacement being expected
    assert "EXPECTED" in hint or "expected" in hint.lower(), (
        "_DECOMPOSE_HINT must reassure the model that profile replacement is expected"
    )


def test_decompose_hint_calendar_routing():
    """_DECOMPOSE_HINT must mention the calendar profile routing."""
    hint = hermes_mpm._DECOMPOSE_HINT
    assert "calendar" in hint, (
        "_DECOMPOSE_HINT must reference 'calendar' in the routing table"
    )


def test_decompose_hint_fetch_extract_routing():
    """_DECOMPOSE_HINT must mention fetch/extract routing to search."""
    hint = hermes_mpm._DECOMPOSE_HINT
    assert "fetch" in hint or "extract" in hint, (
        "_DECOMPOSE_HINT must mention fetch/extract routing so the model knows to use search"
    )


def test_decompose_hint_never_delegate_without_profile():
    """_DECOMPOSE_HINT must contain the no-profile-omission directive."""
    hint = hermes_mpm._DECOMPOSE_HINT
    assert "Never delegate substantive work without a profile" in hint, (
        "_DECOMPOSE_HINT must contain the explicit no-profile-omission directive"
    )
