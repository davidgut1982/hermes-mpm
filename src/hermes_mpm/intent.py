"""Deterministic slash commands for hermes-mpm: /weather, /time, /diskfree, /svcstatus.

Why: these are fully answerable without a model, so the user can ask for them
with a command that costs no tokens.
What: each handler is ``fn(raw_args) -> str | None``. Weather (Open-Meteo, stdlib
HTTP) and time (stdlib clock) always answer; disk and service status call
cluster-ops only when ``CLUSTER_OPS_URL``/``CLUSTER_OPS_TOKEN`` are set, else
return None.

Test: time_command("") returns a clock line; parse_unit("is the gateway up") is
"hermes-gateway". See test_intent.py.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Optional

logger = logging.getLogger("hermes_mpm.intent")

try:  # py3.9+: always present in this build
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

TIMEZONE = "America/Chicago"
_HOST = "hermes"

# ── Time/date wording ───────────────────────────────────────────────────────

_DATE_RE = re.compile(
    r"^\s*(?:"
    r"what(?:'|’)?s?(?:\s+is)?\s+(?:the\s+|today(?:'|’)?s?\s+|current\s+)?date(?:\s+is\s+it)?"
    r"|what\s+date\s+is\s+it|what(?:'|’)?s?\s+today(?:'|’)?s?\s+date"
    r"|current\s+date|today(?:'|’)?s?\s+date|the\s+date)"
    r"(?:\s+(?:now|right\s+now|today|currently|please))?\s*\??\s*$",
    re.IGNORECASE,
)
_DAY_RE = re.compile(
    r"^\s*(?:"
    r"what\s+day\s+is\s+it(?:\s+today)?"
    r"|what(?:'|’)?s?(?:\s+is)?\s+(?:the\s+)?day(?:\s+today)?"
    r"|what\s+day\s+of\s+the\s+week\s+is\s+it)"
    r"(?:\s+(?:now|right\s+now|today|currently|please))?\s*\??\s*$",
    re.IGNORECASE,
)


def _time_kind(text: str) -> str:
    s = (text or "").strip()
    if _DAY_RE.match(s):
        return "day"
    if _DATE_RE.match(s):
        return "date"
    return "time"


def answer_time(text: Optional[str] = None) -> str:
    """Render the current local time/date as a terse reply (ported, no LLM)."""
    now = datetime.now(ZoneInfo(TIMEZONE)) if ZoneInfo else datetime.now()
    weekday = now.strftime("%A")
    iso_date = now.strftime("%Y-%m-%d")
    pretty_date = now.strftime("%B %-d, %Y")
    clock = now.strftime("%-I:%M %p").lstrip("0")
    tzname = now.strftime("%Z") or TIMEZONE
    kind = _time_kind(text or "")
    if kind == "day":
        return f"Today is {weekday} ({iso_date})."
    if kind == "date":
        return f"Today is {weekday}, {pretty_date} ({iso_date})."
    return f"It is {clock} {tzname} on {weekday}, {pretty_date}."


# ── Service matcher (ported from service_core) ──────────────────────────────

_UNIT_ALIASES = {
    "hermes-gateway": "hermes-gateway",
    "hermesgateway": "hermes-gateway",
    "hermes gateway": "hermes-gateway",
    "gateway": "hermes-gateway",
    "hermes": "hermes-gateway",
    "the gateway": "hermes-gateway",
    "hermes-agent": "hermes-gateway",
}
_NON_SERVICE_WORDS = {
    "it",
    "this",
    "that",
    "everything",
    "anything",
    "something",
    "raining",
    "snowing",
    "sunny",
    "cold",
    "hot",
    "warm",
    "cool",
    "ok",
    "okay",
    "good",
    "fine",
    "alright",
    "ready",
    "done",
    "there",
    "he",
    "she",
    "they",
    "the",
    "a",
    "an",
    "my",
    "your",
}
_RUNNING_RE = re.compile(
    r"^\s*is\s+(?:the\s+)?(?P<svc>[\w][\w .\-]{0,40}?)"
    r"(?:\s+(?:service|daemon|unit))?\s+"
    r"(?:running|up|active|alive|online|down|stopped|dead|ok)\s*\??\s*$",
    re.IGNORECASE,
)
_STATUS_OF_RE = re.compile(
    r"^\s*(?:what(?:'|’)?s?\s+the\s+|check\s+the\s+|show\s+(?:me\s+)?the\s+)?"
    r"status\s+of\s+(?:the\s+)?(?P<svc>[\w][\w .\-]{0,40}?)"
    r"(?:\s+(?:service|daemon|unit))?\s*\??\s*$",
    re.IGNORECASE,
)
_IS_X_RUNNING_RE = re.compile(
    r"^\s*is\s+(?:the\s+)?(?P<svc>[\w][\w .\-]{0,40}?)\s+(?:service|daemon|unit)\s+"
    r"(?:running|up|active|alive|online|down|stopped|dead|ok)?\s*\??\s*$",
    re.IGNORECASE,
)


def _svc_capture(text: str) -> Optional[str]:
    s = (text or "").strip()
    for rx in (_RUNNING_RE, _IS_X_RUNNING_RE, _STATUS_OF_RE):
        m = rx.match(s)
        if m:
            cand = (m.group("svc") or "").strip()
            if cand:
                return cand
    return None


def _svc_normalize(candidate: str) -> str:
    cand = candidate.strip().lower()
    cand = re.sub(r"\b(service|daemon|unit)\b", " ", cand)
    return re.sub(r"\s+", " ", cand).strip()


def parse_unit(text: str) -> Optional[str]:
    """Resolve a service question to a canonical allow-listed unit, or None."""
    cand = _svc_capture(text)
    if not cand:
        return None
    norm = _svc_normalize(cand)
    if not norm or norm in _NON_SERVICE_WORDS:
        return None
    for key in (norm, norm.replace(" ", "-"), norm.replace(" ", "")):
        if key in _UNIT_ALIASES:
            return _UNIT_ALIASES[key]
    return None


def is_service_intent(text: str) -> bool:
    """True iff *text* is a service-status question for a KNOWN unit (ported)."""
    return bool(text and text.strip() and parse_unit(text) is not None)


# ── Slash-command handlers (sync: fn(raw_args) -> str | None) ───────────────


def weather_command(raw_args: str):
    """/weather [<location>] — deterministic Open-Meteo answer (no LLM)."""
    from . import weather_core

    explicit = (raw_args or "").strip()
    return weather_core.answer_weather(text=explicit, explicit_location=explicit)


def time_command(raw_args: str):
    """/time — current local time/date (America/Chicago). Always answers."""
    return answer_time(text=raw_args or "what time is it")


def diskfree_command(raw_args: str):
    """/diskfree — disk free/used for host hermes. None -> fall back to agent."""
    from . import cluster_ops_client

    data = cluster_ops_client.call_tool("disk_usage", {"host": _HOST})
    return _format_disk(data)


def svcstatus_command(raw_args: str):
    """/svcstatus <unit> — systemd status on hermes. None -> fall back."""
    from . import cluster_ops_client

    args = (raw_args or "").strip()
    if not args:
        return None
    probe = args if is_service_intent(args) else f"is the {args} service running"
    unit = parse_unit(probe)
    if not unit:
        return None
    data = cluster_ops_client.call_tool("service_status", {"host": _HOST, "unit": unit})
    return _format_service(unit, data)


# ── cluster-ops response formatting (kept here; cores are stdlib only) ───────


def _fmt_gb(value):
    try:
        return round(float(value), 1)
    except (TypeError, ValueError):
        return None


def _format_disk(data) -> Optional[str]:
    """Render a cluster-ops disk_usage payload, or None on any doubt."""
    if not isinstance(data, dict):
        return None
    filesystems = data.get("filesystems")
    if not isinstance(filesystems, list) or not filesystems:
        return None
    lines = [f"*Disk usage — {data.get('host', _HOST)}*"]
    rendered = 0
    for fs in filesystems:
        if not isinstance(fs, dict):
            continue
        mount = fs.get("mount") or "?"
        total = _fmt_gb(fs.get("total_gb"))
        used = _fmt_gb(fs.get("used_gb"))
        if total is None or used is None:
            continue
        free = round(total - used, 1)
        pct = fs.get("use_pct")
        try:
            pct_str = f" ({round(float(pct))}% used)" if pct is not None else ""
        except (TypeError, ValueError):
            pct_str = ""
        lines.append(f"{mount}: {free} GB free of {total} GB{pct_str}")
        rendered += 1
    return "\n".join(lines) if rendered else None


def _humanize_state(active: str, sub: str) -> str:
    active = (active or "").lower()
    sub = (sub or "").lower()
    if active == "active" and sub == "running":
        return "running"
    if active == "active":
        return f"active ({sub})" if sub else "active"
    if active == "inactive":
        return "stopped"
    if active == "failed":
        return "FAILED"
    return f"{active or 'unknown'}" + (f" ({sub})" if sub else "")


def _format_service(unit: str, data) -> Optional[str]:
    """Render a cluster-ops service_status payload, or None on any doubt."""
    if not isinstance(data, dict):
        return None
    active = data.get("active")
    sub = data.get("sub_state")
    if active is None and sub is None and data.get("loaded") is None:
        return None
    state = _humanize_state(active or "", sub or "")
    lines = [f"*{unit}* on hermes: {state}"]
    since = data.get("since")
    if isinstance(since, str) and since.strip():
        lines.append(f"since {since.strip()}")
    pid = data.get("pid")
    if isinstance(pid, int) and pid > 0:
        lines.append(f"pid {pid}")
    restarts = data.get("restarts")
    if isinstance(restarts, int):
        lines.append(f"{restarts} restart(s)")
    return lines[0] if len(lines) == 1 else lines[0] + " — " + ", ".join(lines[1:])
