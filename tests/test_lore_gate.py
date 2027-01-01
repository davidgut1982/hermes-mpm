"""Tests for lore_gate — automatic knowledge grounding pre_llm_call hook."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, call, patch

import pytest

from hermes_mpm import lore_gate


class _Clock:
    """Stateful stand-in for time.monotonic() — advance ``now`` between calls."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


# ── _should_search tests ────────────────────────────────────────────────────


class TestShouldSearch:
    def test_substantive_message_searches(self):
        assert lore_gate._should_search(
            "implement retry backoff for the API client",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_short_trivial_message_skipped(self):
        assert not lore_gate._should_search(
            "hi",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_referential_phrase_skipped(self):
        assert not lore_gate._should_search(
            "yes",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )
        assert not lore_gate._should_search(
            "do it",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )
        assert not lore_gate._should_search(
            "go ahead",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_slash_command_skipped(self):
        assert not lore_gate._should_search(
            "/new",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_async_marker_skipped(self):
        assert not lore_gate._should_search(
            "[ASYNC DELEGATION COMPLETE — deleg_abc123]\nStatus: completed",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_empty_message_skipped(self):
        assert not lore_gate._should_search("", "telegram", 12, frozenset())
        assert not lore_gate._should_search("   ", "telegram", 12, frozenset())

    def test_substance_keyword_overrides_length(self):
        # "config.yaml" is < 12 chars but contains "config"
        assert lore_gate._should_search(
            "config.yaml",
            "telegram",
            min_length=12,
            skip_platforms=frozenset(),
        )

    def test_cli_platform_skipped_by_default(self):
        assert not lore_gate._should_search(
            "check the pipeline status",
            "cli",
            min_length=12,
            skip_platforms=frozenset({"cli"}),
        )

    def test_subagent_platform_always_fires(self):
        # Even with cli in skip_platforms, subagent should still fire
        assert lore_gate._should_search(
            "debug the routing hook in hermes-mpm",
            "subagent",
            min_length=12,
            skip_platforms=frozenset({"cli"}),
        )


class TestExtractQuery:
    def test_async_marker_on_subagent_is_not_stripped(self):
        # The engine's async-completion notice arrives as a user turn on a
        # subagent platform. The leading-[...] strip must not remove the
        # marker, otherwise the remaining notice text would trigger a search.
        raw = (
            "[ASYNC DELEGATION COMPLETE — deleg_abc123]\n"
            "Status: completed\nResult: rotated the auth keys on the staging host"
        )
        for platform in ("subagent", "leaf"):
            query = lore_gate._extract_query(user_message=raw, platform=platform)
            assert query.startswith(lore_gate._ASYNC_MARKER_PREFIX), (
                "the async marker must survive the subagent prefix strip"
            )
            assert not lore_gate._should_search(
                query, platform, min_length=12, skip_platforms=frozenset()
            )

    def test_ordinary_prefix_still_stripped_for_subagent(self):
        assert lore_gate._extract_query(
            user_message="[SYSTEM] investigate the failing routing hook",
            platform="subagent",
        ) == "investigate the failing routing hook"
        assert lore_gate._extract_query(
            user_message="[MPM] compare the retry policies", platform="leaf"
        ) == "compare the retry policies"

    def test_parent_platform_text_left_as_is(self):
        assert lore_gate._extract_query(
            user_message="[SYSTEM] investigate the failing routing hook", platform="cli"
        ) == "[SYSTEM] investigate the failing routing hook"

    def test_non_string_message_is_empty(self):
        assert lore_gate._extract_query(user_message=None, platform="subagent") == ""
        assert lore_gate._extract_query(user_message=[{"type": "text"}], platform="subagent") == ""


# ── Parser tests ────────────────────────────────────────────────────────────


class TestParseSearchOutput:
    def test_parses_multiple_results(self):
        output = """ok: true
error: null
message: Found 3 KB entries (mode=hybrid)
data:
  results[3]:
    - kb_id: kb_abc123
      title: Lore Gate Design
      topic: hermes-decisions
      score: 0.95
    - kb_id: kb_def456
      title: Pipeline State
      topic: pipeline-state
      score: 0.80
    - kb_id: kb_ghi789
      title: Config Corruption
      topic: hermes-gotchas
      score: 0.75
  count: 3
"""
        results = lore_gate._parse_search_output(output)
        assert len(results) == 3
        assert results[0]["kb_id"] == "kb_abc123"
        assert results[0]["title"] == "Lore Gate Design"
        assert results[1]["kb_id"] == "kb_def456"

    def test_completed_output_without_entries_is_empty_list(self):
        assert lore_gate._parse_search_output("ok: true\nerror: null\n") == []
        assert lore_gate._parse_search_output("ok: true\ndata:\n  results[0]:\n  count: 0\n") == []

    def test_error_or_unrecognised_output_is_none(self):
        # [] is reserved for "completed with no hits"; anything else must not be
        # remembered as a genuine miss.
        assert lore_gate._parse_search_output("") is None
        assert lore_gate._parse_search_output('ok: false\nerror: "backend down"\n') is None
        assert lore_gate._parse_search_output("some totally changed format\n") is None


# Real-shaped lore-axi output captured from the live CLI (ids abbreviated).
_REAL_KB_GET = (
    "ok: true\n"
    "error: null\n"
    'message: "KB entry: Session 20260620_131227_f7d854 — 2026-06-20 (Summarized)"\n'
    "env: production\n"
    "data:\n"
    "  kb_id: kb_da407edb6a3f\n"
    "  topic: hermes-conversations\n"
    "  title: Session 20260620_131227_f7d854 — 2026-06-20 (Summarized)\n"
    '  content: "The session focused on verifying the hermes-mpm plugin functionality, '
    "which was confirmed to be working properly.\\n"
    "Two issues were identified and resolved: a stale gateway process (PID 1462) "
    "that was killed, and a kanban permission error fixed by changing ownership "
    'from root to david:david.\\n'
    "The assistant demonstrated preference for maintaining clean system processes "
    'and proper file permissions to ensure smooth operation of the Hermes gateway."\n'
    '  tags[3]: hermes-session,20260620_131227_f7d854,"summarized: true"\n'
    '  created_at: "2026-06-25T18:02:54.223856+00:00"\n'
    '  updated_at: "2026-06-25T18:02:54.223856+00:00"\n'
    "  source_doc: null\n"
    "  source_section: null\n"
    "  line_range: null\n"
    "  author: hermes\n"
    "  source_type: knowledge-base\n"
    "  verified: null\n"
    "  trust_score: 1\n"
)

_REAL_KB_SEARCH = """ok: true
error: null
message: Found 1 KB entries (mode=hybrid)
env: production
data:
  results[1]:
    - kb_id: kb_b46b99ae3957
      title: Lore Gate — automatic knowledge grounding for hermes-mpm (2026-07-15)
      topic: hermes-decisions
      tags[6]: hermes,lore-gate,hermes-mpm,knowledge-grounding,pre-llm-call,hook
      author: hermes
      source_type: null
      verified: null
      trust_score: 1
      score: 0.0015151516
      rrf_score: 0.15384615384615385
  count: 1
  search_mode: hybrid
  backend: postgres
"""


class TestParseGetContent:
    def test_quoted_content(self):
        output = """ok: true
data:
  kb_id: kb_abc123
  title: Test Entry
  content: "This is the content.\\nWith multiple lines.\\nAnd more."
  tags[2]: a, b
  created_at: "2026-07-15"
"""
        content = lore_gate._parse_get_content(output)
        assert content is not None
        assert content == "This is the content.\nWith multiple lines.\nAnd more."
        assert "tags" not in content

    def test_real_kb_get_output_stops_at_tags_line(self):
        content = lore_gate._parse_get_content(_REAL_KB_GET)
        assert content is not None
        assert content.startswith("The session focused on verifying the hermes-mpm plugin")
        assert content.endswith("smooth operation of the Hermes gateway.")
        assert content.count("\n") == 2
        assert "tags" not in content
        assert "summarized" not in content
        assert '"' not in content
        assert "created_at" not in content

    def test_multiline_content(self):
        output = """ok: true
data:
  kb_id: kb_abc123
  content: First line
Second line
Third line
  tags[1]: test
"""
        content = lore_gate._parse_get_content(output)
        assert content is not None
        assert content == "First line\nSecond line\nThird line"
        assert "tags" not in content

    def test_content_is_last_key(self):
        output = 'ok: true\ndata:\n  kb_id: kb_x\n  content: "Tail content."\n'
        assert lore_gate._parse_get_content(output) == "Tail content."

    def test_no_content_field(self):
        output = "ok: true\ndata:\n  kb_id: kb_x\n  title: No content\n"
        assert lore_gate._parse_get_content(output) is None


# ── Subprocess wrapper tests ─────────────────────────────────────────────────


def _completed(rc, stdout, stderr=""):
    return MagicMock(returncode=rc, stdout=stdout, stderr=stderr)


class TestRunLoreSearch:
    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_real_search_output_parses(self, mock_run):
        mock_run.return_value = _completed(0, _REAL_KB_SEARCH)
        results = lore_gate._run_lore_search("q", 5, 10.0)
        assert results is not None and len(results) == 1
        assert results[0]["kb_id"] == "kb_b46b99ae3957"
        assert results[0]["rrf_score"] == "0.15384615384615385"

    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_rc_zero_error_payload_is_not_a_completed_search(self, mock_run):
        mock_run.return_value = _completed(0, 'ok: false\nerror: "backend down"\n')
        assert lore_gate._run_lore_search("q", 5, 10.0) is None

    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_nonzero_exit_is_not_a_completed_search(self, mock_run):
        mock_run.return_value = _completed(2, "", "error: query is required")
        assert lore_gate._run_lore_search("q", 5, 10.0) is None

    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_timeout_is_not_a_completed_search(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired("lore-axi", 10.0)
        assert lore_gate._run_lore_search("q", 5, 10.0) is None


class TestRunLoreGet:
    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_real_get_content_excludes_metadata(self, mock_run):
        mock_run.return_value = _completed(0, _REAL_KB_GET)
        content = lore_gate._run_lore_get("kb_da407edb6a3f", 5.0)
        assert content is not None
        assert content.endswith("smooth operation of the Hermes gateway.")
        assert "tags" not in content

    @patch("hermes_mpm.lore_gate.subprocess.run")
    def test_missing_entry_is_none(self, mock_run):
        mock_run.return_value = _completed(1, "", 'error: "KB entry not found: kb_x"')
        assert lore_gate._run_lore_get("kb_x", 5.0) is None


# ── _format_context tests ───────────────────────────────────────────────────


class TestFormatContext:
    def test_formats_entries(self):
        results = [
            {
                "kb_id": "kb_1",
                "title": "Test Entry",
                "topic": "hermes-test",
                "_content": "Important context here.",
            }
        ]
        ctx = lore_gate._format_context(results, max_total_chars=2000, max_entry_chars=800)
        assert ctx is not None
        assert "[LORE CONTEXT" in ctx
        assert "Test Entry" in ctx
        assert "Important context here." in ctx

    def test_truncates_long_content(self):
        results = [
            {
                "kb_id": "kb_1",
                "title": "Big Entry",
                "topic": "test",
                "_content": "x" * 2000,
            }
        ]
        ctx = lore_gate._format_context(results, max_total_chars=2000, max_entry_chars=100)
        assert ctx is not None
        assert "…" in ctx

    def test_skips_entries_without_content(self):
        results = [
            {"kb_id": "kb_1", "title": "No Content", "topic": "test"},
            {"kb_id": "kb_2", "title": "Has Content", "topic": "test", "_content": "yes"},
        ]
        ctx = lore_gate._format_context(results, 2000, 800)
        assert ctx is not None
        assert "Has Content" in ctx
        assert "No Content" not in ctx

    def test_returns_none_for_empty(self):
        assert lore_gate._format_context([], 2000, 800) is None


# ── Handler integration tests ──────────────────────────────────────────────


class TestLoreGateHandler:
    @pytest.fixture(autouse=True)
    def _clear_query_cache(self):
        # The LRU cache is module-level; a None stored by one test would make
        # the next test's handler return at the cache check before its mock runs.
        lore_gate._cache._store.clear()
        yield
        lore_gate._cache._store.clear()

    def test_disabled_returns_none(self):
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"enabled": False}})
        assert handler(user_message="anything substantive here", platform="telegram") is None

    def test_trivial_message_returns_none(self):
        handler = lore_gate.make_lore_gate_handler({})
        assert handler(user_message="yes", platform="telegram") is None
        assert handler(user_message="/new", platform="telegram") is None

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_async_marker_on_subagent_never_searches(self, mock_search):
        raw = (
            "[ASYNC DELEGATION COMPLETE — deleg_abc123]\n"
            "Status: completed\nResult: rotated the auth keys on the staging host"
        )
        handler = lore_gate.make_lore_gate_handler({})
        assert handler(user_message=raw, platform="subagent") is None
        assert handler(user_message=raw, platform="leaf") is None
        mock_search.assert_not_called()

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_empty_skip_platforms_fires_on_cli(self, mock_search):
        mock_search.return_value = []
        opt_in = lore_gate.make_lore_gate_handler({"lore_gate": {"skip_platforms": []}})

        assert opt_in(user_message="a substantive cli question", platform="cli") is None
        mock_search.assert_called_once()

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_non_list_skip_platforms_falls_back_to_default(self, mock_search):
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"skip_platforms": "cli"}})

        assert handler(user_message="a substantive cli question", platform="cli") is None
        mock_search.assert_not_called()

    @patch("hermes_mpm.lore_gate._run_lore_search")
    @patch("hermes_mpm.lore_gate._run_lore_get")
    def test_substantive_message_injects_context(self, mock_get, mock_search):
        mock_search.return_value = [
            {"kb_id": "kb_1", "title": "Relevant", "topic": "hermes-test"}
        ]
        mock_get.return_value = "This is important context."

        handler = lore_gate.make_lore_gate_handler({})
        result = handler(user_message="how does the routing hook work", platform="telegram")

        assert result is not None
        assert "context" in result
        assert "Relevant" in result["context"]
        assert "important context" in result["context"]
        mock_search.assert_called_once()
        mock_get.assert_called_once_with("kb_1", 5.0)

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_no_results_returns_none(self, mock_search):
        mock_search.return_value = []
        handler = lore_gate.make_lore_gate_handler({})
        result = handler(user_message="some substantive question here", platform="telegram")
        assert result is None

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_search_error_returns_none(self, mock_search):
        mock_search.side_effect = Exception("boom")
        handler = lore_gate.make_lore_gate_handler({})
        result = handler(user_message="some substantive question here", platform="telegram")
        # Error is swallowed — returns None, doesn't raise
        assert result is None
        mock_search.assert_called_once()

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_unexpected_exception_is_swallowed_and_not_cached(self, mock_search, mock_get):
        # An exception escaping the search helper is a plugin bug, not a Lore
        # miss: it is swallowed, never remembered, and the next turn retries.
        mock_search.side_effect = [
            Exception("boom"),
            [{"kb_id": "kb_1", "title": "Recovered", "topic": "test"}],
        ]
        mock_get.return_value = "recovered content"
        handler = lore_gate.make_lore_gate_handler({})
        query = "a substantive question whose first search raised"

        assert handler(user_message=query, platform="telegram") is None
        result = handler(user_message=query, platform="telegram")

        assert mock_search.call_count == 2
        assert result is not None
        assert "recovered content" in result["context"]

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_incomplete_search_is_held_for_negative_ttl_then_retried(self, mock_search, mock_get):
        # None = the search did not complete (non-zero exit / timeout / error
        # payload), which is remembered only until negative_ttl elapses.
        mock_search.side_effect = [
            None,
            [{"kb_id": "kb_1", "title": "Recovered", "topic": "test"}],
        ]
        mock_get.return_value = "recovered content"
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"negative_ttl": 60.0}})
        query = "a substantive question whose first search timed out"
        clock = _Clock()

        with patch("hermes_mpm.lore_gate.time.monotonic", clock):
            assert handler(user_message=query, platform="telegram") is None
            clock.now += 59.0
            assert handler(user_message=query, platform="telegram") is None
            assert mock_search.call_count == 1
            clock.now += 1.0
            result = handler(user_message=query, platform="telegram")

        assert mock_search.call_count == 2
        assert result is not None
        assert "recovered content" in result["context"]

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_negative_ttl_zero_retries_every_turn(self, mock_search, mock_get):
        mock_search.side_effect = [
            None,
            [{"kb_id": "kb_1", "title": "Recovered", "topic": "test"}],
        ]
        mock_get.return_value = "recovered content"
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"negative_ttl": 0}})
        query = "a substantive question with negative caching disabled"

        assert handler(user_message=query, platform="telegram") is None
        result = handler(user_message=query, platform="telegram")

        assert mock_search.call_count == 2
        assert result is not None
        assert "recovered content" in result["context"]

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_no_content_fetched_is_held_for_negative_ttl(self, mock_search, mock_get):
        mock_search.return_value = [{"kb_id": "kb_1", "title": "Empty", "topic": "test"}]
        mock_get.side_effect = [None, "late content"]
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"negative_ttl": 60.0}})
        query = "a substantive question whose hits carry no content"
        clock = _Clock()

        with patch("hermes_mpm.lore_gate.time.monotonic", clock):
            assert handler(user_message=query, platform="telegram") is None
            clock.now += 30.0
            assert handler(user_message=query, platform="telegram") is None
            assert mock_search.call_count == 1
            assert mock_get.call_count == 1
            clock.now += 31.0
            result = handler(user_message=query, platform="telegram")

        assert mock_search.call_count == 2
        assert result is not None
        assert "late content" in result["context"]

    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_completed_empty_search_is_cached_as_miss(self, mock_search):
        mock_search.return_value = []
        handler = lore_gate.make_lore_gate_handler({})
        query = "a substantive question with no knowledge hits"

        assert handler(user_message=query, platform="telegram") is None
        assert handler(user_message=query, platform="telegram") is None

        assert mock_search.call_count == 1

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_exhausted_budget_skips_gets_and_is_held_for_negative_ttl(
        self, mock_search, mock_get
    ):
        mock_search.return_value = [{"kb_id": "kb_1", "title": "Too Late", "topic": "test"}]
        handler = lore_gate.make_lore_gate_handler(
            {"lore_gate": {"total_timeout": 0.0, "negative_ttl": 60.0}}
        )
        query = "a substantive question with no time budget left"
        clock = _Clock()

        with patch("hermes_mpm.lore_gate.time.monotonic", clock):
            assert handler(user_message=query, platform="telegram") is None
            mock_get.assert_not_called()
            # Inside the window nothing is re-searched; once it elapses, the
            # turn is retried (still with no budget, so still no kb-get).
            assert handler(user_message=query, platform="telegram") is None
            assert mock_search.call_count == 1
            clock.now += 61.0
            assert handler(user_message=query, platform="telegram") is None

        assert mock_search.call_count == 2
        mock_get.assert_not_called()

    @patch("hermes_mpm.lore_gate._run_lore_get")
    @patch("hermes_mpm.lore_gate._run_lore_search")
    def test_get_timeout_is_capped_by_remaining_budget(self, mock_search, mock_get):
        mock_search.return_value = [
            {"kb_id": "kb_1", "title": "First", "topic": "test"},
            {"kb_id": "kb_2", "title": "Second", "topic": "test"},
        ]
        mock_get.return_value = "fetched content"
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"total_timeout": 15.0}})

        # t0=100 sets the deadline at 115; the search "returns" at 114.5, so the
        # first kb-get only gets the 0.5s that remain; the clock then passes the
        # deadline and the second entry is never fetched.
        clock = patch("hermes_mpm.lore_gate.time.monotonic", side_effect=[100.0, 114.5, 115.2])
        with clock:
            result = handler(
                user_message="how is the lore time budget enforced here", platform="telegram"
            )

        assert mock_get.call_args_list == [call("kb_1", 0.5)]
        assert result is not None
        assert "First" in result["context"]
        assert "Second" not in result["context"]

    @patch("hermes_mpm.lore_gate._run_lore_search")
    @patch("hermes_mpm.lore_gate._run_lore_get")
    def test_dedup_caches_result(self, mock_get, mock_search):
        mock_search.return_value = [
            {"kb_id": "kb_1", "title": "Cached", "topic": "test"}
        ]
        mock_get.return_value = "cached content"

        # Clear the cache before test
        lore_gate._cache._store.clear()

        handler = lore_gate.make_lore_gate_handler({})
        r1 = handler(user_message="how does routing work", platform="telegram")
        r2 = handler(user_message="how does routing work", platform="telegram")

        assert r1 is not None
        assert r2 is not None
        assert r1["context"] == r2["context"]
        # Search should only be called ONCE (second hit is from cache)
        mock_search.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
