"""Tests for lore_gate — automatic knowledge grounding pre_llm_call hook."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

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
