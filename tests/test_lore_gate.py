"""Tests for lore_gate — automatic knowledge grounding pre_llm_call hook."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, call, patch

import pytest

from hermes_mpm import lore_gate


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

    def test_empty_output(self):
        assert lore_gate._parse_search_output("") == []
        assert lore_gate._parse_search_output("ok: true\nerror: null\n") == []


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
        assert "This is the content." in content
        assert "With multiple lines." in content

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
        assert "First line" in content

    def test_no_content_field(self):
        output = "ok: true\ndata:\n  kb_id: kb_x\n  title: No content\n"
        assert lore_gate._parse_get_content(output) is None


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
    def test_search_exception_is_not_cached_as_miss(self, mock_search, mock_get):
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
    def test_incomplete_search_is_not_cached_as_miss(self, mock_search, mock_get):
        # None = the search did not complete (non-zero exit / timeout), which
        # must be retried rather than remembered like a genuine empty result.
        mock_search.side_effect = [
            None,
            [{"kb_id": "kb_1", "title": "Recovered", "topic": "test"}],
        ]
        mock_get.return_value = "recovered content"
        handler = lore_gate.make_lore_gate_handler({})
        query = "a substantive question whose first search timed out"

        assert handler(user_message=query, platform="telegram") is None
        result = handler(user_message=query, platform="telegram")

        assert mock_search.call_count == 2
        assert result is not None
        assert "recovered content" in result["context"]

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
    def test_exhausted_budget_skips_gets_and_is_not_cached(self, mock_search, mock_get):
        mock_search.return_value = [{"kb_id": "kb_1", "title": "Too Late", "topic": "test"}]
        handler = lore_gate.make_lore_gate_handler({"lore_gate": {"total_timeout": 0.0}})
        query = "a substantive question with no time budget left"

        assert handler(user_message=query, platform="telegram") is None
        mock_get.assert_not_called()

        # No content was fetched, so nothing may be cached — the next turn retries.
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
