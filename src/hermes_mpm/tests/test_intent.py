"""Slash-command helper tests for hermes-mpm.

Why: /time and /svcstatus parse free text; these pin that parsing.
What: drives the command cores directly.
Test: this file, with pytest.
"""

from __future__ import annotations

from hermes_mpm import intent


def test_service_known_unit_resolves():
    assert intent.parse_unit("is the gateway up") == "hermes-gateway"


def test_service_unknown_unit_is_refused():
    assert intent.parse_unit("is foobar running") is None


def test_answer_time_is_self_contained():
    out = intent.answer_time("what time is it")
    assert ":" in out  # clock time present
    out_day = intent.answer_time("what day is it")
    # weekday name present
    assert any(
        d in out_day
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    )
