"""Lore Gate — automatic knowledge grounding via pre_llm_call.

Why: Agents (main + subagents) repeatedly ignore Lore context because checking
it is advisory — the model can skip the knowledge step entirely.  This hook
makes grounding automatic: before every LLM call, it searches Lore for
relevant entries and injects them as ``{"context": ...}``.  Zero extra LLM
calls, zero model discretion — the system grounds itself deterministically,
the same way ``intent.py`` answers weather/time without asking the model.

What: ``make_lore_gate_handler(config)`` builds a ``pre_llm_call`` callback.
On each turn it:

1. Extracts the user message (or subagent goal / delegate_task goal text).
2. Filters trivial messages (slash commands, < min chars, async markers,
   short referential phrases like "yes" / "do it").
3. Runs ``lore-axi kb-search "<query>" --hybrid --limit N`` via subprocess.
4. For each result, fetches the entry via ``lore-axi kb-get <id>`` to get
   full content (search returns metadata only).
5. Injects a compact ``[LORE CONTEXT]`` block as ``{"context": ...}``.

Safety: every step is wrapped in try/except — a Lore search failure degrades
to ``None`` (no injection), never breaks the turn.  The search has its own
timeout (default 10s), each kb-get 5s, and the whole grounding pass — search
plus every kb-get — is bounded by ``total_timeout`` (default 15s) so a slow
Lore server can't stall the turn.

Throttling: skips messages shorter than ``min_query_length`` (default 12),
slash commands, async-completion markers, and referential phrases (<=6 words
without substance keywords).  A per-process LRU cache (default 64 entries,
keyed by query hash) remembers rendered context for the life of the process.
A miss — a completed search with no hits, a search that did not complete, or
no content fetched — is remembered only for ``negative_ttl`` (default 60s), so
a sustained Lore outage costs at most one search per window per query and
recovery needs no restart.

Test: ``test_lore_gate.py`` — mock subprocess, assert injection on a
substantive message; assert None on trivial/short/slash; assert dedup;
assert timeout safety; assert error swallow.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("hermes_mpm.lore_gate")

# ── Config defaults ──────────────────────────────────────────────────────────

DEFAULT_ENABLED = True
DEFAULT_MIN_QUERY_LENGTH = 12  # chars — shorter messages are too vague
DEFAULT_MAX_RESULTS = 5  # max KB entries to inject
DEFAULT_MAX_CONTENT_CHARS = 2400  # total injection budget (all entries combined)
DEFAULT_MAX_ENTRY_CHARS = 800  # per-entry content excerpt
DEFAULT_SEARCH_TIMEOUT = 10.0  # seconds — lore service is on CT 121 (network round-trip)
DEFAULT_GET_TIMEOUT = 5.0  # seconds — per-entry kb-get timeout
DEFAULT_TOTAL_TIMEOUT = 15.0  # seconds — search + all kb-gets combined
DEFAULT_NEGATIVE_TTL = 60.0  # seconds — how long a miss or failed search is remembered
DEFAULT_CACHE_SIZE = 64  # LRU entries per process
DEFAULT_SKIP_PLATFORMS: frozenset[str] = frozenset({"cli", "local"})
# Platforms where the lore gate ALWAYS fires (subagents are the biggest gap).
ALWAYS_FIRE_PLATFORMS: frozenset[str] = frozenset({"subagent", "leaf"})

# Substantive keywords that override the min-length filter — even a short
# message containing one of these is worth searching (e.g. "config.yaml
# corruption" is only 24 chars but high-value).
_SUBSTANCE_KEYWORDS = (
    "config",
    "corrupt",
    "pipeline",
    "delegate",
    "profile",
    "lore",
    "plugin",
    "hook",
    "routing",
    "model",
    "provider",
    "error",
    "fail",
    "broken",
    "crash",
    "timeout",
    "permission",
    "upgrade",
    "migrate",
    "cluster",
    "hermes",
    "mpm",
    "gate",
    "skill",
    "prompt",
    "calendar",
    "cub scout",
    "weather",
    "scanner",
    "ocr",
    "fastmail",
    "nextcloud",
    "proxmox",
    "kanban",
    "telegram",
)

# Messages that are purely referential / conversational — skip.
_REFERENTIAL_RE = re.compile(
    r"^\s*(?:yes|no|ok|okay|sure|go ahead|do it|lore it|continue|proceed"
    r"|repeat that|again|thanks|thank you|nice|great|cool|awesome"
    r"|exactly|right|correct|yep|nope|yeah|nah"
    r"|what\?|huh\?|why\?|how\?|really\?)\s*\.?\s*$",
    re.IGNORECASE,
)

# Async-completion marker prefix (mirrors __init__.py _ASYNC_MARKER_PREFIX).
_ASYNC_MARKER_PREFIX = "[ASYNC DELEGATION COMPLETE"

# lore-axi binary — resolve once.


def _find_lore_axi() -> str:
    """Locate the lore-axi binary on PATH."""
    for candidate in (
        "/home/david/.local/bin/lore-axi",
        "/usr/local/bin/lore-axi",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    # Fallback: just "lore-axi" and hope PATH resolves it.
    return "lore-axi"


_LORE_AXI = os.environ.get("LORE_AXI_PATH") or _find_lore_axi()


# ── LRU cache for dedup ──────────────────────────────────────────────────────


class _NegativeEntry:
    """A remembered miss; valid until ``expires_at`` on the monotonic clock."""

    __slots__ = ("expires_at",)

    def __init__(self, expires_at: float) -> None:
        self.expires_at = expires_at


class _QueryCache:
    """Per-process LRU cache keyed by query hash.

    A hit maps to the rendered context string.  A miss (completed search with
    no hits, a search that did not complete, or no content fetched) maps to a
    ``_NegativeEntry`` that suppresses re-searching only until its TTL has
    elapsed, after which the query is searched again.
    """

    _SENTINEL_MISS = object()

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._store: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str) -> Any:
        if key in self._store:
            entry = self._store[key]
            if isinstance(entry, _NegativeEntry) and entry.expires_at <= time.monotonic():
                del self._store[key]
                return self._SENTINEL_MISS
            self._store.move_to_end(key)
            return entry
        return self._SENTINEL_MISS

    def put(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        self._evict()

    def put_negative(self, key: str, ttl: float) -> None:
        self._store[key] = _NegativeEntry(time.monotonic() + ttl)
        self._store.move_to_end(key)
        self._evict()

    def _evict(self) -> None:
        while len(self._store) > self._capacity:
            self._store.popitem(last=False)


_cache = _QueryCache(DEFAULT_CACHE_SIZE)


# ── Subprocess helpers ───────────────────────────────────────────────────────


def _run_lore_search(
    query: str, limit: int, timeout: float
) -> Optional[list[dict[str, Any]]]:
    """Run ``lore-axi kb-search`` and parse the YAML-ish output into a list.

    Returns a list of dicts with at least ``kb_id``, ``title``, ``topic``,
    ``score``.  Returns ``[]`` only when the search completed with no hits;
    returns None when it did not complete (non-zero exit, timeout, exception,
    or an error / unrecognised payload) so the caller does not remember a
    genuine miss.
    """
    try:
        proc = subprocess.run(
            [_LORE_AXI, "kb-search", query, "--hybrid", "--limit", str(limit)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ},
        )
        if proc.returncode != 0:
            logger.debug("lore_gate: kb-search rc=%d: %s", proc.returncode, proc.stderr[:200])
            return None
        return _parse_search_output(proc.stdout)
    except subprocess.TimeoutExpired:
        logger.debug("lore_gate: kb-search timed out (%.1fs)", timeout)
        return None
    except Exception as exc:
        logger.debug("lore_gate: kb-search error: %s", exc)
        return None


def _run_lore_get(kb_id: str, timeout: float) -> Optional[str]:
    """Run ``lore-axi kb-get <id>`` and extract the content field.

    Returns the content string, or None on any error.
    """
    try:
        proc = subprocess.run(
            [_LORE_AXI, "kb-get", kb_id],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ},
        )
        if proc.returncode != 0:
            return None
        return _parse_get_content(proc.stdout)
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None


# ── Output parsers ───────────────────────────────────────────────────────────

# Match lines like "  kb_id: kb_abc123" or "  title: Some Title"
_KV_LINE_RE = re.compile(r"^\s{2,}(\w[\w_]*)\s*:\s*(.*)$")
_RESULT_ITEM_RE = re.compile(r"^\s*-\s+kb_id:\s*(\S+)", re.MULTILINE)
# A sibling of ``content`` in kb-get output: two-space indent, a key, an
# optional ``[N]`` count suffix, a colon — e.g. ``  tags[3]:`` or ``  author:``.
_SIBLING_KEY_RE = re.compile(r"^\s{2}\w+(\[\d+\])?:")
_OK_LINE_RE = re.compile(r"^ok:\s*(\S+)")


def _parse_search_output(output: str) -> Optional[list[dict[str, Any]]]:
    """Parse lore-axi kb-search YAML-ish output into a list of result dicts.

    The output format (from lore-axi) is a flat YAML-like structure::

        ok: true
        data:
          results[N]:
            - kb_id: kb_xxx
              title: ...
              topic: ...
              score: ...
            - kb_id: ...

    We extract each ``- kb_id:`` entry and its following key-value lines.
    Returns ``[]`` when the search completed with no hits (``ok: true`` and/or
    a ``results`` section); returns None for an ``ok: false`` error payload or
    an output that shows neither, so that it is not remembered as a miss.
    """
    results: list[dict[str, Any]] = []
    in_results = False
    completed = False
    failed = False
    current: dict[str, Any] | None = None

    for line in output.splitlines():
        stripped = line.strip()

        # Detect results section.
        if stripped.startswith("results[") or stripped == "results:":
            in_results = True
            completed = True
            continue

        if not in_results:
            m_ok = _OK_LINE_RE.match(stripped)
            if m_ok:
                if m_ok.group(1).lower() == "true":
                    completed = True
                else:
                    failed = True
            continue

        # New entry starts with "- kb_id:"
        m_new = re.match(r"^-\s+kb_id:\s*(\S+)", stripped)
        if m_new:
            if current is not None:
                results.append(current)
            current = {"kb_id": m_new.group(1)}
            continue

        # Key-value line within an entry.
        if current is not None:
            m_kv = _KV_LINE_RE.match(line)
            if m_kv:
                key = m_kv.group(1)
                val = m_kv.group(2).strip().strip('"').strip("'")
                # Skip nested arrays/objects — just capture scalar fields.
                if key in ("kb_id", "title", "topic", "score", "rrf_score"):
                    current[key] = val

    if current is not None:
        results.append(current)

    if failed or not completed:
        return None
    return results


def _parse_get_content(output: str) -> Optional[str]:
    """Extract the ``content:`` field from lore-axi kb-get output.

    lore-axi prints ``content:`` as one quoted line with ``\\\\n`` escapes,
    followed by sibling keys (``tags[3]:``, ``created_at:``, ...).  The quoted
    value is taken from its own line only, so a following metadata line can
    never be mistaken for content.  An unquoted block runs until the next
    sibling key or the end of output.
    """
    m = re.search(r"^  content:([^\n]*)\n?", output, re.MULTILINE)
    if not m:
        return None

    raw = m.group(1).strip()

    if raw.startswith('"'):
        full = raw[1:]
        if full.endswith('"'):
            full = full[:-1]
        return full.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")

    if raw:
        lines = [raw]
        for line in output[m.end():].splitlines():
            if _SIBLING_KEY_RE.match(line):
                break
            lines.append(line)
        return "\n".join(lines)

    return None


# ── Message filtering ────────────────────────────────────────────────────────


def _should_search(
    text: str,
    platform: str,
    min_length: int,
    skip_platforms: frozenset[str],
) -> bool:
    """Return True if this message is worth a Lore search.

    Why: Searching Lore for "yes" or "/new" wastes a subprocess call and
    injects irrelevant context.  We filter aggressively — only substantive
    messages (or subagent goals containing real content) get searched.
    """
    if not text or not text.strip():
        return False

    stripped = text.strip()

    # Slash commands — never search.
    if stripped.startswith("/"):
        return False

    # Async-completion markers — internal engine messages, never search.
    if stripped.startswith(_ASYNC_MARKER_PREFIX):
        return False

    # Skip platforms that opted out.
    plat = (platform or "").lower()
    if plat in skip_platforms and plat not in ALWAYS_FIRE_PLATFORMS:
        return False

    # Referential one-liners — "yes", "do it", "go ahead", etc.
    if _REFERENTIAL_RE.match(stripped):
        return False

    # Length filter with substance-keyword override.
    if len(stripped) < min_length:
        lower = stripped.lower()
        if not any(kw in lower for kw in _SUBSTANCE_KEYWORDS):
            return False

    return True


def _extract_query(**kw) -> str:
    """Extract the best search query from pre_llm_call kwargs.

    For subagent turns, the goal text is richer than the raw user_message
    (which may be the goal).  For parent turns, user_message is the query.

    Why: A subagent that itself delegated receives the engine's
    ``[ASYNC DELEGATION COMPLETE ...]`` notice as a user turn. The subagent
    prefix strip would remove that marker and leave searchable notice text
    behind, triggering a spurious Lore search.
    What: Tests the async marker against the RAW text before any leading-[...]
    stripping; a marked message is returned unstripped so ``_should_search``
    rejects it. Ordinary ``[SYSTEM]`` / ``[MPM]`` prefixes are still stripped.
    Test: async marker on platform 'subagent' -> ``_should_search`` is False;
    '[SYSTEM] do x' on 'subagent' -> 'do x'.
    """
    raw = kw.get("user_message") or ""
    text = raw if isinstance(raw, str) else ""
    platform = (kw.get("platform") or "").lower()

    # For subagent/leaf turns, also check if the agent field carries a goal.
    if platform in ("subagent", "leaf") and not text.strip().startswith(_ASYNC_MARKER_PREFIX):
        # The user_message IS the goal for subagent turns.
        # Clean up any prefix markers.
        text = re.sub(r"^\[.+?\]\s*", "", text)  # strip [SYSTEM] / [MPM] prefixes

    return text.strip()


# ── Context formatting ───────────────────────────────────────────────────────


def _format_context(
    results: list[dict[str, Any]],
    max_total_chars: int,
    max_entry_chars: int,
) -> Optional[str]:
    """Format search results into a compact context injection block.

    Returns the formatted string, or None if no results / empty content.
    """
    if not results:
        return None

    blocks: list[str] = []
    total = 0

    for entry in results:
        title = entry.get("title", "(untitled)")
        topic = entry.get("topic", "")
        content = entry.get("_content") or ""  # fetched via kb-get

        # If we couldn't fetch content, use the metadata we have.
        if not content:
            # Skip entries with no content — metadata-only is not useful context.
            continue

        # Truncate per-entry.
        if len(content) > max_entry_chars:
            content = content[:max_entry_chars] + " […]"

        header = f"[{title}]" if not topic else f"[{title}] (topic: {topic})"
        block = f"{header}\n{content}"

        if total + len(block) > max_total_chars:
            # Budget exceeded — add what fits and stop.
            remaining = max_total_chars - total
            if remaining > 100:  # only add if there's room for something useful
                blocks.append(block[:remaining] + " […]")
            break

        blocks.append(block)
        total += len(block) + 2  # +2 for separator

    if not blocks:
        return None

    return "[LORE CONTEXT — relevant knowledge from previous sessions]\n" + \
           "\n\n".join(blocks)


# ── Main hook factory ────────────────────────────────────────────────────────


def make_lore_gate_handler(
    config: Optional[Dict[str, Any]] = None,
) -> Callable[..., Optional[Dict[str, Any]]]:
    """Build the ``pre_llm_call`` lore-grounding handler bound to *config*.

    Why: The handler needs the resolved config (limits, timeouts, platform
    opt-outs) at registration time; a closure keeps that state without globals
    and stays unit-testable.

    What: Returns ``handler(**kw)`` that:
    1. Extracts the query from the turn's user_message / goal.
    2. Filters trivial messages.
    3. Checks the LRU cache for a prior search of this query.
    4. Runs ``lore-axi kb-search`` then ``lore-axi kb-get`` for top results,
       all within one wall-clock budget (``total_timeout``).
    5. Returns ``{"context": ...}`` with the grounded knowledge, or None.

    Any error is logged and swallowed (returns None → no injection, turn
    proceeds normally).  A miss — a failed or empty search, or no content
    fetched — is remembered for ``negative_ttl`` seconds (default 60) and then
    searched again; a rendered context is cached for the life of the process.

    Test: build with enabled=False → always returns None; with a fake config
    + mocked subprocess → asserts injection format and dedup behavior.
    """
    cfg = config or {}
    gate_cfg = cfg.get("lore_gate") if isinstance(cfg, dict) else None
    if not isinstance(gate_cfg, dict):
        gate_cfg = {}

    enabled: bool = gate_cfg.get("enabled", DEFAULT_ENABLED)
    min_query_length: int = int(gate_cfg.get("min_query_length", DEFAULT_MIN_QUERY_LENGTH))
    max_results: int = int(gate_cfg.get("max_results", DEFAULT_MAX_RESULTS))
    max_content_chars: int = int(gate_cfg.get("max_content_chars", DEFAULT_MAX_CONTENT_CHARS))
    max_entry_chars: int = int(gate_cfg.get("max_entry_chars", DEFAULT_MAX_ENTRY_CHARS))
    search_timeout: float = float(gate_cfg.get("search_timeout", DEFAULT_SEARCH_TIMEOUT))
    get_timeout: float = float(gate_cfg.get("get_timeout", DEFAULT_GET_TIMEOUT))
    total_timeout: float = float(gate_cfg.get("total_timeout", DEFAULT_TOTAL_TIMEOUT))
    negative_ttl: float = max(0.0, float(gate_cfg.get("negative_ttl", DEFAULT_NEGATIVE_TTL)))
    skip_cfg = gate_cfg.get("skip_platforms")
    skip_platforms: frozenset[str] = frozenset(
        skip_cfg if isinstance(skip_cfg, (list, tuple)) else DEFAULT_SKIP_PLATFORMS
    )

    def handler(**kw) -> Optional[Dict[str, Any]]:
        if not enabled:
            return None

        try:
            platform = (kw.get("platform") or "").lower()
            query = _extract_query(**kw)

            if not _should_search(query, platform, min_query_length, skip_platforms):
                return None

            # Dedup: check LRU cache.
            query_hash = hashlib.sha256(query.lower().encode()).hexdigest()[:16]
            cached = _cache.get(query_hash)
            if cached is not _QueryCache._SENTINEL_MISS:
                if isinstance(cached, _NegativeEntry):
                    return None  # recent miss — re-searched once negative_ttl elapses
                return {"context": cached}

            # Search Lore.
            deadline = time.monotonic() + total_timeout
            results = _run_lore_search(query, max_results, min(search_timeout, total_timeout))
            if results is None or not results:
                _cache.put_negative(query_hash, negative_ttl)
                return None

            # Fetch full content for each result (search returns metadata only).
            # Fetch in order (highest score first) and stop when we hit max_results
            # or the total wall-clock budget.
            for entry in results[:max_results]:
                kb_id = entry.get("kb_id")
                if not kb_id:
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.debug(
                        "lore_gate: total timeout (%.1fs) exhausted before kb-get", total_timeout
                    )
                    break
                content = _run_lore_get(kb_id, min(get_timeout, remaining))
                if content:
                    entry["_content"] = content

            # Format and inject.
            context = _format_context(results, max_content_chars, max_entry_chars)
            if not context:
                _cache.put_negative(query_hash, negative_ttl)
                return None
            _cache.put(query_hash, context)

            logger.info(
                "lore_gate: injected %d entries for query '%.60s'",
                len([r for r in results if r.get("_content")]),
                query,
            )
            return {"context": context}
        except Exception as exc:  # never break the turn
            logger.debug("lore_gate: error (ignored): %s", exc)
            return None

    handler.__name__ = "hermes_mpm_lore_gate"
    return handler
