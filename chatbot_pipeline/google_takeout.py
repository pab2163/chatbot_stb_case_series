"""
Google Takeout Gemini + AI Mode History Parser
===============================================
Parses Gemini conversation history and Google Search's "AI Mode" activity
from a Google Takeout ZIP. (Google Search / Image Search / YouTube search
history are deliberately NOT parsed -- this module only covers the
chatbot-style products.)

GEMINI HISTORY
--------------
  Takeout/Gemini Apps/MyActivity.json              -- full conversations (entries/turns)
  Takeout/My Activity/Gemini/MyActivity.json       -- lightweight activity log
  Takeout/My Activity/Gemini/MyActivity.html
  Takeout/My Activity/Gemini Apps/MyActivity.html  -- per-exchange HTML with prompt+response
  Takeout/My Activity/Gemini Apps/MyActivity.json  -- lightweight activity log (JSON)

  Spanish-language exports:
  Takeout/Gemini Apps/MiActividad.json                        (brand name observed unchanged)
  Takeout/Mi actividad/Gemini/MiActividad.json
  Takeout/Mi actividad/Gemini/MiActividad.html
  Takeout/Mi actividad/Aplicaciones Gemini/MiActividad.html
  Takeout/Mi actividad/Aplicaciones Gemini/MiActividad.json

AI MODE HISTORY
----------------
  Google Search's conversational "AI Mode" feature. The activity log is
  exposed via ParseResult.ai_mode_activity / SearchEntry.source == "ai_mode";
  full query + response exchanges are parsed from the HTML file into
  ParseResult.ai_mode (see _parse_ai_mode_html_conversations()).

  Takeout/My Activity/AI Mode/MyActivity.json
  Takeout/My Activity/AI Mode/MyActivity.html

  Spanish-language exports:
  Takeout/Mi actividad/Modo IA/MiActividad.json
  Takeout/Mi actividad/Modo IA/MiActividad.html

  All classifier regexes below accept either language via shared fragments
  (_MY_ACTIVITY_ROOT, _ACTIVITY_FILE_STEM, etc.) so a mixed batch of English
  and Spanish exports is handled without per-file configuration. Extend
  those fragments -- not individual regexes -- to support another language.

USAGE
-----
  from chatbot_pipeline.google_takeout import parse_all, parse_gemini_zip, parse_ai_mode_zip

  # Everything at once
  result = parse_all("takeout.zip")
  result.searches         # list[SearchEntry]  (Gemini + AI Mode activity-log entries)
  result.gemini_activity  # list[SearchEntry]  (gemini activity log entries only)
  result.ai_mode_activity # list[SearchEntry]  (AI Mode / "Modo IA" activity log entries only)
  result.gemini           # list[GeminiConversation]
  result.ai_mode          # list[GeminiConversation]  (AI Mode query+response exchanges)

  # With verbose logging to diagnose empty results
  result = parse_all("takeout.zip", verbose=True)

BATCH USAGE
-----------
  Normally run via scripts/01d_parse_google_takeout.py, which reads paths
  and options from the pipeline YAML config. Equivalent to:

  from chatbot_pipeline.config import load_config
  from chatbot_pipeline.google_takeout import run_google_takeout_pipeline

  cfg = load_config("config.yaml")
  run_google_takeout_pipeline(
      root_dir="/path/to/google_takeout_input",   # <root>/<participant folder>/**/*google*.zip
      output_base="/path/to/google_output",       # dedicated Gemini/AI Mode output folder
      cfg=cfg,                                    # timepoints + participant folder naming
      overwrite_output=False,
      verbose=False,
      deidentify=True,
  )

INPUT LAYOUT (batch pipeline)
------------------------------
  Takeout ZIPs are found recursively under root_dir. The participant id is
  taken from the FIRST folder below root_dir (via participants.folder_regex
  in the config, if set), and the timepoint label from matching the
  config's timepoint patterns against the ZIP's path relative to root_dir
  (folder names AND file name), e.g.:
      <root_dir>/P001/baseline/takeout-google.zip       -> (P001, baseline)
      <root_dir>/P001_followup/takeout-google-2.zip     -> (P001, followup)  [with folder_regex '^([^_]+)']

OUTPUT LAYOUT (batch pipeline)
-------------------------------
  Outputs are organized as <output_base>/<participant_id>/<timepoint>/...,
  e.g.:
      P001/baseline/P001_baseline_gemini-activity.csv
      P001/baseline/P001_baseline_ai-mode.csv
      P001/baseline/P001_baseline_gemini_conversations.csv   -- same columns as the other chatbot parsers' messages CSV
      P001/baseline/P001_baseline_gemini_metadata.csv        -- same columns as the other chatbot parsers' metadata CSV
      P001/baseline/P001_baseline_gemini-turns.json          -- full turn structure, archival
      P001/baseline/P001_baseline_ai_mode_conversations.csv
      P001/baseline/P001_baseline_ai_mode_metadata.csv
      P001/baseline/P001_baseline_ai-mode-turns.json

  If multiple input ZIPs are found for the same participant_id + timepoint
  (e.g. the participant exported Takeout more than once), all of them are
  parsed and merged into a single chronologically-sorted output for that
  participant/timepoint, rather than one overwriting another.

  scripts/02_merge_participant_logs.py reads the *_gemini_conversations.csv
  (and optionally *_ai_mode_conversations.csv) files directly from here to
  merge Gemini/AI Mode alongside ChatGPT/Claude/Copilot for the same
  participant.

DE-IDENTIFICATION
-----------------
  The deidentify=True option uses chatbot_pipeline.deidentify via
  deidentify_dataframe(). See that module's docstring for setup
  requirements (spaCy model download, etc.) and for how its score
  threshold(s) / protected terms behave; they are set from the
  'deidentification' section of the YAML config.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import NamedTuple
import sys
import csv
import os
import fnmatch
import glob
import traceback
import uuid
import shutil
import tempfile
import time
import errno

import pandas as pd

try:
    from bs4 import BeautifulSoup
    _BS4_AVAILABLE = True
except ImportError:
    _BS4_AVAILABLE = False

log = logging.getLogger(__name__)



os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class SearchEntry:
    query: str
    timestamp: datetime | None
    source: str          # "gemini_activity", "gemini_apps_activity", or "ai_mode"
    url: str | None = field(default=None)
    tz_label: str | None = field(default=None)          # e.g. "EDT", "PST" — as printed in the export
    timestamp_utc: datetime | None = field(default=None)  # normalized UTC (aware), when tz_label is resolvable

    def to_dict(self) -> dict:
        return {
            "query":         self.query,
            "timestamp":     self.timestamp.isoformat() if self.timestamp else None,
            "source":        self.source,
            "url":           self.url,
            "tz_label":      self.tz_label,
            "timestamp_utc": self.timestamp_utc.isoformat() if self.timestamp_utc else None,
        }


@dataclass
class GeminiTurn:
    role: str            # "user" or "model"
    text: str
    timestamp: datetime | None = field(default=None)
    tz_label: str | None = field(default=None)          # e.g. "EDT", "PST" — as printed in the export
    timestamp_utc: datetime | None = field(default=None)  # normalized UTC (aware), when tz_label is resolvable

    def to_dict(self) -> dict:
        return {
            "role":          self.role,
            "text":          self.text,
            "timestamp":     self.timestamp.isoformat() if self.timestamp else None,
            "tz_label":      self.tz_label,
            "timestamp_utc": self.timestamp_utc.isoformat() if self.timestamp_utc else None,
        }


@dataclass
class GeminiConversation:
    id: str | None
    title: str | None
    created_at: datetime | None
    turns: list[GeminiTurn] = field(default_factory=list)
    created_at_tz_label: str | None = field(default=None)
    created_at_utc: datetime | None = field(default=None)

    @property
    def user_turns(self) -> list[GeminiTurn]:
        return [t for t in self.turns if t.role == "user"]

    @property
    def first_user_message(self) -> str | None:
        t = next((t for t in self.turns if t.role == "user"), None)
        return t.text if t else None

    def to_dict(self) -> dict:
        return {
            "id":                  self.id,
            "title":               self.title,
            "created_at":          self.created_at.isoformat() if self.created_at else None,
            "created_at_tz_label": self.created_at_tz_label,
            "created_at_utc":      self.created_at_utc.isoformat() if self.created_at_utc else None,
            "turns":               [t.to_dict() for t in self.turns],
        }


class ParseResult(NamedTuple):
    # Activity-log entries (Gemini + AI Mode). Named "searches" for
    # historical reasons -- this module no longer parses Google/YouTube
    # search history.
    searches: list[SearchEntry]
    gemini: list[GeminiConversation]
    ai_mode: list[GeminiConversation]

    @property
    def gemini_activity(self) -> list[SearchEntry]:
        """SearchEntry records from Gemini activity logs (not full conversations)."""
        return [e for e in self.searches
                if e.source in GEMINI_ACTIVITY_SOURCES]

    @property
    def ai_mode_activity(self) -> list[SearchEntry]:
        """SearchEntry records from Google Search's AI Mode ('AI Mode' / 'Modo IA')."""
        return [e for e in self.searches if e.source == "ai_mode"]


# ---------------------------------------------------------------------------
# Path classifiers
# ---------------------------------------------------------------------------
#
# Google Takeout renames every folder and file according to the account's
# export-time language setting. These fragments capture the language
# variants seen so far (English + Spanish) and are combined into the
# classifier regexes below, so a mixed batch of English and Spanish exports
# is handled without per-file configuration. To support another language,
# extend these fragments -- not the individual regexes.
#
#   English                          Spanish
#   --------------------------------------------------------------------
#   My Activity/                     Mi actividad/
#   MyActivity.json|html             MiActividad.json|html
#   Gemini/                          Gemini/            (brand name, unchanged)
#   Gemini Apps/                     Aplicaciones Gemini/ (also seen unchanged as "Gemini Apps")
#   AI Mode/                         Modo IA/           (Google Search's AI Mode feature)

_MY_ACTIVITY_ROOT   = r"(?:my activity|mi actividad)"
_ACTIVITY_FILE_STEM = r"(?:myactivity|miactividad)"  # "MyActivity"/"MiActividad" -- one word, no space, in either language
_GEMINI_FOLDER       = r"gemini"                                            # brand name -- observed unchanged in Spanish exports
_GEMINI_APPS_FOLDER  = r"(?:gemini apps|aplicaciones gemini|apps de gemini)"
_GEMINI_CONV_FOLDER  = r"(?:gemini apps?|aplicaciones? gemini|apps? de gemini)"  # top-level full-conversation folder
# "AI Mode" -- a new (2025+) Google Search feature for conversational
# search, distinct from Gemini the standalone app. Spanish exports use
# "Modo IA" (IA = Inteligencia Artificial, the standard Spanish
# abbreviation for AI) -- "Modo AI" is kept too as a fallback in case some
# exports leave the English acronym unchanged, but "Modo IA" is expected to
# be the common case.
_AI_MODE_FOLDER = r"(?:ai mode|modo ia|modo ai)"

# "AI Mode" / "Modo AI" -- kept as its own source (not folded into "google")
# since it's a distinct, conversational activity log, similar in spirit to
# the Gemini activity log rather than a plain search query log.
_AI_MODE_JSON = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_AI_MODE_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.json$", re.IGNORECASE)
_AI_MODE_HTML = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_AI_MODE_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.html$", re.IGNORECASE)
# "My Activity/Gemini/" — lightweight activity log (no conversation content)
_GEMINI_ACTIVITY_JSON = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_GEMINI_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.json$", re.IGNORECASE)
_GEMINI_ACTIVITY_HTML = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_GEMINI_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.html$", re.IGNORECASE)
# "My Activity/Gemini Apps/" — richer activity log that includes prompt previews
_GEMINI_APPS_ACT_JSON = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_GEMINI_APPS_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.json$", re.IGNORECASE)
_GEMINI_APPS_ACT_HTML = re.compile(
    rf"{_MY_ACTIVITY_ROOT}[/\\]{_GEMINI_APPS_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.html$", re.IGNORECASE)
# "Gemini Apps/MyActivity.json" at top level — full conversation data
# Must NOT match "My Activity/Gemini Apps/..." (or its Spanish equivalent)
# — see _is_gemini_conv() below.
_GEMINI_CONV_JSON = re.compile(
    rf"(?:^|[/\\]){_GEMINI_CONV_FOLDER}[/\\]{_ACTIVITY_FILE_STEM}\.json$", re.IGNORECASE)

_ALL_CLASSIFIERS = [
    (_AI_MODE_JSON,             "ai_mode",              "json"),
    (_AI_MODE_HTML,             "ai_mode",              "html"),
    (_GEMINI_ACTIVITY_JSON,     "gemini_activity",      "json"),
    (_GEMINI_ACTIVITY_HTML,     "gemini_activity",      "html"),
    (_GEMINI_APPS_ACT_JSON,     "gemini_apps_activity", "json"),
    (_GEMINI_APPS_ACT_HTML,     "gemini_apps_activity", "html"),
]

# Sources that come from the Gemini activity logs
GEMINI_ACTIVITY_SOURCES = {"gemini_activity", "gemini_apps_activity"}


def _classify_search(name: str) -> tuple[str, str] | None:
    for pat, source, fmt in _ALL_CLASSIFIERS:
        if pat.search(name):
            return (source, fmt)
    return None


def _is_gemini_apps_html(name: str) -> bool:
    """
    True for My Activity/Gemini Apps/MyActivity.html (or its Spanish
    equivalent, Mi actividad/Aplicaciones Gemini/MiActividad.html).
    This file contains per-exchange records with both prompt and model response text,
    so it is parsed separately as GeminiConversation objects in addition to being
    parsed as SearchEntry activity records.
    """
    return bool(_GEMINI_APPS_ACT_HTML.search(name))


def _is_ai_mode_html(name: str) -> bool:
    """
    True for My Activity/AI Mode/MyActivity.html (or its Spanish
    equivalent, Mi actividad/Modo IA/MiActividad.html). Like Gemini Apps
    HTML, this file contains per-exchange records with both the query and
    the AI-generated response, so it's parsed separately as
    GeminiConversation objects (see _parse_ai_mode_html_conversations())
    in addition to being parsed as SearchEntry activity records.
    """
    return bool(_AI_MODE_HTML.search(name))


def _is_gemini_conv(name: str) -> bool:
    """
    True only for Takeout/Gemini Apps/MyActivity.json (full conversation data),
    in either language. Explicitly excludes My Activity/Gemini Apps/MyActivity.json
    (activity log) and its Spanish equivalent, Mi actividad/Aplicaciones Gemini/MiActividad.json.
    """
    if re.search(rf"{_MY_ACTIVITY_ROOT}[/\\]", name, re.IGNORECASE):
        return False
    return bool(_GEMINI_CONV_JSON.search(name))



# ---------------------------------------------------------------------------
# Timestamp parser
# ---------------------------------------------------------------------------

def _parse_timestamp(raw: str) -> datetime | None:
    """Parse Google's ISO-8601 strings like '2024-03-15T10:22:05.123Z'."""
    if not raw:
        return None
    raw = raw.strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    log.debug("Could not parse timestamp: %r", raw)
    return None


# ---------------------------------------------------------------------------
# JSON activity parser  (Gemini / AI Mode activity logs)
# ---------------------------------------------------------------------------

_SEARCH_PREFIX = "Searched for "


def _parse_json_activity(data: bytes, source: str) -> list[SearchEntry]:
    """
    Parse a My Activity JSON file (array of activity records).

    Schema:
      [ { "header": "Search", "title": "Searched for X",
          "titleUrl": "...", "time": "2024-03-15T10:22:05.123Z" }, ... ]

    All records with a non-empty title are kept, since for gemini and
    ai_mode sources titles are conversational prompts rather than
    "Searched for X" queries.
    """
    try:
        records = json.loads(data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"JSON decode failed: {exc}") from exc

    if not isinstance(records, list):
        raise ValueError(
            f"Expected a JSON array at top level, got {type(records).__name__}. "
            "This may be the Gemini full-conversation file; use parse_gemini_zip() for that."
        )

    kept = 0
    skipped = 0
    entries: list[SearchEntry] = []
    for rec in records:
        if not isinstance(rec, dict):
            skipped += 1
            continue
        title: str = rec.get("title", "") or ""
        if not title:
            skipped += 1
            continue
        query = title

        # JSON timestamps are already true UTC (Google's "...Z" ISO-8601 strings),
        # unlike the HTML export's local time + abbreviation, so utc == timestamp here.
        json_ts = _parse_timestamp(rec.get("time", ""))
        entries.append(SearchEntry(
            query=query,
            timestamp=json_ts,
            source=source,
            url=rec.get("titleUrl"),
            tz_label="UTC" if json_ts else None,
            timestamp_utc=json_ts,
        ))
        kept += 1

    log.debug(
        "[%s/json] %d records total: %d kept, %d skipped",
        source, len(records), kept, skipped
    )
    return entries


# ---------------------------------------------------------------------------
# HTML activity parser
# ---------------------------------------------------------------------------

# BUG NOTE: the TZ capture group must be {3,5}, NOT {2,5}.
# {2,5} also matches "AM"/"PM" and would swallow them before strptime sees %p.
# The previous version of this pattern didn't capture the TZ abbreviation at
# all (it was discarded/stripped), which is why timestamps across DST
# boundaries silently drifted by an hour with no way to tell.
#
# English format example: "Jul 30, 2026, 10:56:34 PM EDT"
# The trailing marker can be a short abbreviation (EDT, GMT, ...) or a
# literal numeric offset (GMT-05:00 / UTC+02:00), seen in some locales.
_TZ_MARKER = r"(?:(?:GMT|UTC)[+-]\d{1,2}:?\d{2}|[A-Za-z]{2,5})"
_HTML_TS_PATTERN = re.compile(
    r"(\w{3,9}\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}:\d{2}\s+[AP]M)"
    rf"(?:\s+({_TZ_MARKER}))?"
)

# Spanish-language export example: "30 jul 2026, 22:56:34" -- day-month-year,
# 24-hour clock, no AM/PM. Month can be abbreviated ("jul", "jul.") or spelled
# out ("julio"). NOTE: not verified against a real Spanish Takeout HTML
# sample as of writing -- if real exports print the date differently (e.g.
# a different separator or an "h" marker), extend this pattern and
# _parse_spanish_datetime() rather than guessing further downstream.
_HTML_TS_PATTERN_ES = re.compile(
    r"(\d{1,2}\s+[a-záéíóúñ]{3,12}\.?\s+\d{4},\s+\d{1,2}:\d{2}:\d{2})"
    rf"(?:\s+({_TZ_MARKER}))?",
    re.IGNORECASE,
)

_SPANISH_MONTHS: dict[str, int] = {
    "ene": 1, "enero": 1,
    "feb": 2, "febrero": 2,
    "mar": 3, "marzo": 3,
    "abr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "junio": 6,
    "jul": 7, "julio": 7,
    "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "septiembre": 9, "setiembre": 9,
    "oct": 10, "octubre": 10,
    "nov": 11, "noviembre": 11,
    "dic": 12, "diciembre": 12,
}

_SPANISH_DATE_RE = re.compile(
    r"(\d{1,2})\s+([a-záéíóúñ]{3,12})\.?\s+(\d{4}),\s+(\d{1,2}):(\d{2}):(\d{2})",
    re.IGNORECASE,
)


def _parse_spanish_datetime(raw: str) -> datetime | None:
    """Parse a Spanish-format 'D month YYYY, HH:MM:SS' (24-hour) string."""
    m = _SPANISH_DATE_RE.match(raw.strip())
    if not m:
        return None
    day, month_name, year, hour, minute, second = m.groups()
    month = _SPANISH_MONTHS.get(month_name.lower().rstrip("."))
    if month is None:
        log.debug("Unrecognized Spanish month name %r in %r", month_name, raw)
        return None
    try:
        return datetime(int(year), month, int(day), int(hour), int(minute), int(second))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Timezone abbreviation -> fixed UTC offset, in hours (may be fractional).
# ---------------------------------------------------------------------------
# Google Takeout HTML exports render each timestamp in whatever local
# timezone was active for the account/browser at export time, and print the
# abbreviation (EST/EDT/etc.) next to it instead of a numeric UTC offset.
# These abbreviations are inherently ambiguous in general (e.g. "IST" means
# three different things depending on the country, "CST" is used both in
# the US and China) — this map covers North America plus a handful of other
# common zones. If a participant's export uses a locale/timezone not listed
# here, timestamp_utc will simply come back as None for those rows; extend
# this map as needed rather than guessing.
_TZ_ABBREV_TO_UTC_OFFSET_HOURS: dict[str, float] = {
    # US / Canada
    "EST": -5, "EDT": -4,
    "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6,
    "PST": -8, "PDT": -7,
    "AKST": -9, "AKDT": -8,
    "HST": -10, "HAST": -10, "HADT": -9,
    "AST": -4, "ADT": -3,      # Atlantic
    # UTC / GMT
    "UTC": 0, "GMT": 0,
    # UK / Europe
    "BST": 1, "WET": 0, "WEST": 1,
    "CET": 1, "CEST": 2,
    "EET": 2, "EEST": 3,
    # Australia
    "AEST": 10, "AEDT": 11,
    "ACST": 9.5, "ACDT": 10.5,
    "AWST": 8,
}

_NUMERIC_OFFSET_RE = re.compile(r"(?:GMT|UTC)([+-])(\d{1,2}):?(\d{2})", re.IGNORECASE)


def _resolve_tz_offset_hours(tz_label: str | None) -> float | None:
    """
    Resolve a timezone marker to a fixed UTC offset in hours. Accepts either
    a known abbreviation (see _TZ_ABBREV_TO_UTC_OFFSET_HOURS) or a literal
    numeric offset like "GMT-05:00" / "UTC+02:00" -- seen in some locales,
    including some Spanish-language exports -- which is parsed directly and
    doesn't need a lookup-table entry. Returns None if unresolvable.
    """
    if not tz_label:
        return None
    m = _NUMERIC_OFFSET_RE.fullmatch(tz_label.strip())
    if m:
        sign, hours, minutes = m.group(1), int(m.group(2)), int(m.group(3))
        offset = hours + minutes / 60
        return -offset if sign == "-" else offset
    return _TZ_ABBREV_TO_UTC_OFFSET_HOURS.get(tz_label.upper())


class _HtmlTimestamp(NamedTuple):
    """Result of parsing a Takeout HTML timestamp cell."""
    local: datetime | None      # naive wall-clock time as printed, no tzinfo
    tz_label: str | None        # marker as printed, e.g. "EDT" or "GMT-05:00" (None if absent/unmatched)
    utc: datetime | None        # normalized, tz-aware UTC datetime (None if tz_label unknown/absent)


_NO_HTML_TIMESTAMP = _HtmlTimestamp(local=None, tz_label=None, utc=None)


def _parse_html_timestamp(content_cell) -> _HtmlTimestamp:
    """
    Parse a Takeout HTML timestamp cell. Tries the English '%b %d, %Y,
    %I:%M:%S %p' format first, then falls back to the Spanish 'D month
    YYYY, HH:MM:SS' (24-hour) format, so a single call handles either
    language without the caller needing to know which one it is.
    """
    text = content_cell.get_text(separator="\n")

    match = _HTML_TS_PATTERN.search(text)
    if match:
        raw, tz_label = match.group(1).strip(), match.group(2)
        for fmt in ("%b %d, %Y, %I:%M:%S %p", "%B %d, %Y, %I:%M:%S %p"):
            try:
                local_dt = datetime.strptime(raw, fmt)
                return _finish_html_timestamp(local_dt, tz_label, text)
            except ValueError:
                continue
        log.debug("English-format strptime failed on: %r", raw)

    match_es = _HTML_TS_PATTERN_ES.search(text)
    if match_es:
        raw, tz_label = match_es.group(1).strip(), match_es.group(2)
        local_dt = _parse_spanish_datetime(raw)
        if local_dt is not None:
            return _finish_html_timestamp(local_dt, tz_label, text)
        log.debug("Spanish-format strptime failed on: %r", raw)

    log.debug("No timestamp found in cell text: %r", text[:120])
    return _NO_HTML_TIMESTAMP


def _finish_html_timestamp(local_dt: datetime, tz_label: str | None, text: str) -> _HtmlTimestamp:
    utc_dt: datetime | None = None
    if tz_label:
        offset_hours = _resolve_tz_offset_hours(tz_label)
        if offset_hours is not None:
            utc_dt = (local_dt - timedelta(hours=offset_hours)).replace(tzinfo=timezone.utc)
        else:
            log.debug("Unrecognized timezone marker %r in %r; timestamp_utc left as None",
                      tz_label, text[:120])

    return _HtmlTimestamp(local=local_dt, tz_label=tz_label, utc=utc_dt)


def _parse_html_activity(data: bytes, source: str) -> list[SearchEntry]:
    """
    Parse a My Activity HTML file.

    Google wraps each item in:
      <div class="outer-cell ...">
        <div class="content-cell ...">
          <a href="...">Searched for X</a><br>
          Mar 15, 2024, 10:22:05 AM EDT
        </div>
      </div>

    For gemini_apps_activity the anchor text is the prompt title directly
    (no "Searched for " prefix).

    Fragile — Google tweaks this structure occasionally.
    """
    if not _BS4_AVAILABLE:
        raise ImportError(
            "beautifulsoup4 is required for HTML parsing. "
            "Install with: pip install beautifulsoup4"
        )

    soup = BeautifulSoup(data, "html.parser")

    outer_cells = soup.find_all("div", class_=re.compile(r"\bouter-cell\b"))
    log.debug("[%s/html] found %d outer-cell divs in HTML", source, len(outer_cells))

    if not outer_cells:
        body_preview = soup.get_text()[:400].replace("\n", " ").strip()
        log.warning(
            "[%s/html] No 'outer-cell' divs found. "
            "HTML structure may have changed. First 400 chars of text: %r",
            source, body_preview
        )
        all_classes: set[str] = set()
        for tag in soup.find_all("div", class_=True):
            for c in tag.get("class", []):
                all_classes.add(c)
        log.warning("[%s/html] All div class names seen: %s", source, sorted(all_classes))

    kept = 0
    skipped_no_anchor = 0
    skipped_empty = 0

    entries: list[SearchEntry] = []
    for cell in outer_cells:
        content = cell.find("div", class_=re.compile(r"\bcontent-cell\b"))
        if not content:
            log.debug("[%s/html] outer-cell has no content-cell child", source)
            continue
        anchor = content.find("a")
        if not anchor:
            skipped_no_anchor += 1
            continue
        title = anchor.get_text(strip=True)

        if not title:
            skipped_empty += 1
            continue

        # Strip "Searched for " prefix if present, but don't require it.
        # For gemini_apps_activity the anchor text is the prompt/title directly.
        query = title[len(_SEARCH_PREFIX):] if title.startswith(_SEARCH_PREFIX) else title

        ts = _parse_html_timestamp(content)
        entries.append(SearchEntry(
            query=query,
            timestamp=ts.local,
            source=source,
            url=anchor.get("href"),
            tz_label=ts.tz_label,
            timestamp_utc=ts.utc,
        ))
        kept += 1

    log.debug(
        "[%s/html] %d outer-cells: %d kept, %d no anchor, %d empty title",
        source, len(outer_cells), kept, skipped_no_anchor, skipped_empty
    )
    return entries


# ---------------------------------------------------------------------------
# Gemini full-conversation parser
# ---------------------------------------------------------------------------

def _parse_gemini_conversations(data: bytes) -> list[GeminiConversation]:
    """
    Parse Takeout/Gemini Apps/MyActivity.json.

    Observed schema (undocumented, varies):
      { "conversations": [ {
          "id": "...", "title": "...", "create_time": "...",
          "entries": [  -- or "turns" or "messages"
            { "role": "user"|"model", "text": "...", "create_time": "..." }
          ]
      } ] }

    Top-level may also be a bare list instead of {"conversations": [...]}.
    Turn text field may be "text", "content", or nested "parts[0].text".
    """
    try:
        root = json.loads(data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"JSON decode failed: {exc}") from exc

    if isinstance(root, dict):
        raw_convos = root.get("conversations", [])
        log.debug("[gemini_conv] top-level dict, conversations key has %d items", len(raw_convos))
    elif isinstance(root, list):
        raw_convos = root
        log.debug("[gemini_conv] top-level list with %d items", len(raw_convos))
    else:
        raise ValueError(f"Unexpected top-level type: {type(root).__name__}")

    result: list[GeminiConversation] = []
    for raw in raw_convos:
        if not isinstance(raw, dict):
            continue

        conv_id    = raw.get("id")
        title      = raw.get("title")
        created_at = _parse_timestamp(raw.get("create_time", ""))

        # Accept "entries", "turns", or "messages" as the turn-list key
        raw_turns = raw.get("entries") or raw.get("turns") or raw.get("messages") or []

        turns: list[GeminiTurn] = []
        for t in raw_turns:
            if not isinstance(t, dict):
                continue
            role = (t.get("role") or "unknown").lower()
            text = (
                t.get("text")
                or t.get("content")
                or (t.get("parts") or [{}])[0].get("text", "")
            )
            if not isinstance(text, str):
                text = str(text)
            turn_ts = _parse_timestamp(t.get("create_time", ""))
            # JSON timestamps are already true UTC, unlike the HTML export's
            # local time + abbreviation, so utc == timestamp here.
            turns.append(GeminiTurn(
                role=role,
                text=text,
                timestamp=turn_ts,
                tz_label="UTC" if turn_ts else None,
                timestamp_utc=turn_ts,
            ))

        log.debug(
            "[gemini_conv] conversation %r: %d turns (%d user)",
            title or conv_id, len(turns),
            sum(1 for t in turns if t.role == "user")
        )
        result.append(GeminiConversation(
            id=conv_id,
            title=title,
            created_at=created_at,
            turns=turns,
            created_at_tz_label="UTC" if created_at else None,
            created_at_utc=created_at,
        ))

    return result


# ---------------------------------------------------------------------------
# Gemini Apps HTML conversation parser
# ---------------------------------------------------------------------------

def _node_to_text(node) -> str:
    """
    Recursively convert a BS4 tag to clean plain text, preserving structure
    for the response element types observed in Gemini Apps HTML exports:

      <p>          paragraph   -> text + double newline after
      <h3>/<h2>    heading     -> "## text" prefix + double newline after
      <ul>/<ol>    list        -> each <li> becomes "- text" line
      <li>         list item   -> "- text\n"
      <hr>         separator   -> "---\n"
      <br>         line break  -> "\n"
      <strong>/<b> bold        -> **text** (markdown-style bold preserved,
                                 not dropped -- see _strip_outer_bold_markers()
                                 for when a WHOLE field ends up wrapped this
                                 way as a uniform styling artifact rather
                                 than genuine content-level emphasis)
      <code>       inline code -> `text` (backtick-wrapped)
      <pre>        code block  -> text preserved with newlines
      NavigableString          -> text as-is
    """
    name = getattr(node, 'name', None)

    if name is None:
        # NavigableString
        return str(node).replace("\u202f", " ").replace("\xa0", " ")

    if name == "br":
        return "\n"

    if name == "hr":
        return "\n---\n"

    if name in ("h1", "h2", "h3", "h4"):
        inner = "".join(_node_to_text(c) for c in node.children).strip()
        return f"\n## {inner}\n\n"

    if name == "p":
        inner = "".join(_node_to_text(c) for c in node.children).strip()
        return f"{inner}\n\n"

    if name in ("ul", "ol"):
        lines = []
        for child in node.children:
            if getattr(child, 'name', None) == "li":
                item = "".join(_node_to_text(c) for c in child.children).strip()
                lines.append(f"- {item}")
        return "\n".join(lines) + "\n\n"

    if name == "li":
        inner = "".join(_node_to_text(c) for c in node.children).strip()
        return f"- {inner}\n"

    if name == "code":
        inner = "".join(_node_to_text(c) for c in node.children)
        return f"`{inner.strip()}`"

    if name == "pre":
        inner = node.get_text()
        return f"\n```\n{inner.strip()}\n```\n\n"

    if name in ("strong", "b"):
        inner = "".join(_node_to_text(c) for c in node.children).strip()
        return f"**{inner}**" if inner else ""

    # em, i, span, a, and anything else: just recurse into children
    return "".join(_node_to_text(c) for c in node.children)


def _parse_prompt_response_html_conversations(data: bytes) -> list[GeminiConversation]:
    """
    Parse a Takeout "MyActivity.html" per-exchange activity file into
    GeminiConversation objects. Used for both:
      - My Activity/Gemini Apps/MyActivity.html (or Spanish equivalent)
      - My Activity/AI Mode/MyActivity.html (or Spanish "Modo IA" equivalent)
    since both use the same underlying Google Takeout HTML template --
    nothing here is Gemini- or AI-Mode-specific, it's driven entirely by the
    outer-cell/content-cell DOM structure.

    Confirmed cell structure (from DOM inspection):

      <div class="outer-cell ...">
        <div class="mdl-grid">
          <div class="header-cell ...">
          <div class="content-cell mdl-cell--6-col mdl-typography--body-1">

            --- PROMPT AREA (before the timestamp NavigableString) ---
            [NavigableString]  prompt text  e.g. "Prompted <title>" or plain prompt
            <br>
            [NavigableString]  "Attached N file."   -- only on image/file prompts
            <br>
            [text] "-"
            <a>filename.jpg</a>                     -- only on image/file prompts
            <br>
            [NavigableString]  timestamp  "May 27, 2026, 10:36:22 AM EDT"
            <br>

            --- RESPONSE AREA (after the timestamp, before trailing <br>) ---
            <p>...</p>                 paragraph(s)
            <hr>                       section separator
            <h3>...</h3>               heading
            <ul><li>...</li></ul>      list
            <code>...</code>           inline code
            <pre>...</pre>             code block
            (absent on opaque prompts like "Prompted a Communications query.")

          <div class="content-cell ... mdl-typography--text-right">  -- always empty
          <div class="content-cell mdl-cell--12-col mdl-typography--caption">  -- metadata

    Each outer-cell becomes one GeminiConversation with up to two turns:
      - role="user"  text = prompt text + attachment note if present
      - role="model" text = full response serialized to plain text (absent on opaque cells)

    Thread grouping: no conversation IDs in this file. Each cell is its own object.
    Consecutive cells belonging to the same thread cannot be grouped without heuristics.
    """
    if not _BS4_AVAILABLE:
        raise ImportError(
            "beautifulsoup4 is required for HTML parsing. "
            "Install with: pip install beautifulsoup4"
        )

    soup = BeautifulSoup(data, "html.parser")
    outer_cells = soup.find_all("div", class_=re.compile(r"\bouter-cell\b"))
    log.debug("[gemini_apps_html] found %d outer-cell divs", len(outer_cells))

    result: list[GeminiConversation] = []
    skipped_no_prompt = 0
    # Random per-file token so positional ids ("html_<token>_<idx>") are
    # unique across files, exports and timepoints, not just within one file.
    file_token = uuid.uuid4().hex[:8]

    for idx, cell in enumerate(outer_cells):
        # Find the left content-cell (body-1, NOT text-right).
        # BS4 calls the class_ lambda once per individual class token AND once
        # with the full space-joined class string; only act on the full string.
        left = cell.find(
            "div",
            class_=lambda c: (
                isinstance(c, str) and " " in c and
                "content-cell" in c and
                "mdl-cell--6-col" in c and
                "mdl-typography--text-right" not in c
            )
        )
        if not left:
            skipped_no_prompt += 1
            continue

        # Split children into prompt-area nodes and response-area nodes.
        # The timestamp NavigableString is the dividing line: it matches the
        # HTML timestamp pattern (English or Spanish). Everything before it
        # is the prompt area; everything after is the response area.
        all_children = list(left.children)
        timestamp_idx = None
        for i, child in enumerate(all_children):
            if getattr(child, 'name', None) is None:
                t = str(child).strip().replace("\u202f", " ")
                if _HTML_TS_PATTERN.search(t) or _HTML_TS_PATTERN_ES.search(t):
                    timestamp_idx = i
                    break

        if timestamp_idx is None:
            # No timestamp found — can't split; skip
            skipped_no_prompt += 1
            continue

        prompt_nodes   = all_children[:timestamp_idx]
        timestamp_node = all_children[timestamp_idx]
        response_nodes = all_children[timestamp_idx + 1:]  # includes trailing <br>

        # --- Extract prompt text ---
        # Collect non-empty NavigableStrings and anchor text from prompt_nodes.
        # Ignore <br> tags. Include attachment filenames from <a> tags.
        prompt_parts: list[str] = []
        attachment_names: list[str] = []
        for node in prompt_nodes:
            name = getattr(node, 'name', None)
            if name is None:
                t = str(node).replace("\u202f", " ").replace("\xa0", " ").strip()
                if t and t != "-":
                    prompt_parts.append(t)
            elif name == "a":
                fn = node.get_text(strip=True)
                if fn:
                    attachment_names.append(fn)
            # <br> and other tags ignored in prompt area

        if not prompt_parts:
            skipped_no_prompt += 1
            continue

        prompt_text = " ".join(prompt_parts)
        if attachment_names:
            prompt_text += f"\n[Attached: {', '.join(attachment_names)}]"

        # --- Extract timestamp ---
        ts = _parse_html_timestamp(left)  # searches whole cell, always finds it
        timestamp = ts.local

        # --- Extract response text ---
        # Walk response_nodes, convert each to text, skip bare <br> at start/end.
        response_parts: list[str] = []
        for node in response_nodes:
            node_name = getattr(node, 'name', None)
            # Skip bare <br> tags that are just structural padding
            if node_name == "br":
                continue
            text = _node_to_text(node)
            if text.strip():
                response_parts.append(text)

        response_text = "".join(response_parts).strip() or None

        # --- Build turns ---
        turns: list[GeminiTurn] = [
            GeminiTurn(role="user", text=prompt_text, timestamp=timestamp,
                       tz_label=ts.tz_label, timestamp_utc=ts.utc)
        ]
        if response_text:
            turns.append(GeminiTurn(role="model", text=response_text, timestamp=None))

        result.append(GeminiConversation(
            id=f"html_{file_token}_{idx}",
            title=prompt_text[:80],
            created_at=timestamp,
            turns=turns,
            created_at_tz_label=ts.tz_label,
            created_at_utc=ts.utc,
        ))

    log.debug(
        "[gemini_apps_html] %d cells -> %d conversations, %d skipped (no timestamp/prompt)",
        len(outer_cells), len(result), skipped_no_prompt
    )
    return result


# ---------------------------------------------------------------------------
# AI Mode HTML conversation parser
# ---------------------------------------------------------------------------
#
# AI Mode's per-exchange HTML cell uses the same outer-cell/content-cell/
# timestamp layout as Gemini Apps (see _parse_prompt_response_html_conversations
# above), but the area AFTER the timestamp is not just the raw response --
# it's a labeled block that also echoes the prompt back and trails off into
# product/settings boilerplate that isn't part of the response at all:
#
#   Your prompt:                        <- English; NOT observed in Spanish exports
#   <prompt text, repeated>
#   Search's response:  /  Respuesta de la Búsqueda:
#   <the actual response, can have lots of formatting>
#   Products:  /  Productos:
#    AI Mode  /  Modo IA
#    Why is this here?  /  ¿Por qué se grabó esta actividad?
#    This activity was saved to your Google Account because ...
#
# Reusing _parse_prompt_response_html_conversations() as-is on this
# structure causes exactly the two bugs this section was written to fix:
#   - the "Search's response:" label is present but the prompt-echo +
#     response + trailer all get concatenated together, so depending on
#     export/locale quirks the useful response text can get buried or
#     dropped entirely (English participants: response missing)
#   - the repeated prompt text before the response label was never
#     stripped, so it show up duplicated inside the response column
#     (Spanish participants: response contains the prompt)
#
# The "Your prompt:" label itself is NOT relied upon (it hasn't been
# observed in Spanish exports), so isolation is done using the two labels
# that HAVE been observed in both languages: split on the response label to
# find where the real response starts, then cut it off at the products
# label to drop the trailing metadata/boilerplate.

_AI_MODE_RESPONSE_LABEL_RE = re.compile(
    r"(?:search'?s response|respuesta de la b[uú]squeda)\s*:",
    re.IGNORECASE,
)
## Primary: anchor on what FOLLOWS "Products:"/"Productos:" (the actual
# product name, e.g. "Products:\n AI Mode") rather than on what precedes it.
# An earlier version anchored on a preceding line-start/newline instead
# (`(?:^|\n)\s*(?:products|productos)\s*:`), which missed the boundary on a
# very high fraction (~90%) of real cells for at least one participant --
# the flattened text evidently doesn't always have a literal "\n"
# immediately before "Products:" the way that anchor assumed, regardless of
# the <br>-to-"\n" conversion in _extract_ai_mode_turns(). Matching on the
# product name instead sidesteps that assumption entirely, and is
# distinctive enough on its own (a response would need to say "products:
# AI Mode" verbatim to false-match, which is not a real sentence) that no
# preceding-boundary check is needed at all.
_AI_MODE_PRODUCTS_LABEL_RE = re.compile(
    r"(?:products?|productos?)\s*:\s*\n?\s*(?:AI Mode|Modo IA|Modo AI)\b",
    re.IGNORECASE,
)
# Fallback for an export where "Products:"/"Productos:" is followed by some
# other product name not covered above -- less precise (just requires a
# line-start/string-start immediately before the label, no longer assumed
# to always hold, but still a reasonable second attempt) rather than giving
# up on the boundary entirely.
_AI_MODE_PRODUCTS_LABEL_FALLBACK_RE = re.compile(
    r"(?:^|\n)\s*(?:products?|productos?)\s*:",
    re.IGNORECASE,
)
# Marks a SUBSEQUENT prompt in a multi-turn cell -- some AI Mode cells
# contain more than one exchange: "Search's response:" <resp1>,
# "Your prompt:" <prompt2>, "Search's response:" <resp2>, ... rather than
# just one. NOTE: no confirmed Spanish wording for this label as of
# writing (unlike the response/products labels above, which HAVE been
# confirmed in Spanish exports) -- if a Spanish multi-turn cell turns up,
# check what precedes its second+ prompt and extend this pattern. A
# missing label here doesn't lose data (see _extract_ai_mode_turns), it
# just means that turn's prompt/response boundary couldn't be split
# precisely and gets flagged instead.
_AI_MODE_PROMPT_LABEL_RE = re.compile(r"your prompt\s*:", re.IGNORECASE)
# Recognized title-line prefixes ("Searched for X" / "Buscaste X"). Used both
# to flag unrecognized formats for troubleshooting (see the title-prefix
# check in _parse_ai_mode_html_conversations) AND to isolate the actual
# query text -- see _strip_ai_mode_title_prefix() below. Unlike the Gemini
# Apps parser this one otherwise mirrors, AI Mode's "prompt" text is really
# a Google-generated activity-log label ("Searched for X" describes what
# the user did, in Google's UI voice), not the literal thing the user
# typed -- the user typed X. Isolating X keeps this turn's text in the same
# voice as every other platform's user turns (the raw message), rather than
# leaving Google's label wrapped around it.
_AI_MODE_TITLE_PREFIX_RE = re.compile(r"^\s*(?:searched for|buscaste)\b[:\s]*", re.IGNORECASE)


def _strip_ai_mode_title_prefix(text: str) -> str:
    """
    Isolate the actual query from an AI Mode title line, using the same
    label-based extraction approach as _extract_ai_mode_response(): match
    a known label, keep only what comes after it. Falls back to the
    original text UNCHANGED if the prefix isn't recognized -- that case is
    already flagged separately (see the title-prefix check in
    _parse_ai_mode_html_conversations()), and guessing at an unfamiliar
    format's boundary here would risk silently corrupting it rather than
    leaving it inspectable in the output.
    """
    match = _AI_MODE_TITLE_PREFIX_RE.match(text)
    if not match:
        return text
    return text[match.end():].strip()


def _cell_ref(source_name: str | None, idx: int) -> str:
    """Short ' [<file> cell <idx>]' tag prefixed onto anomaly log lines so a
    warning can be traced back to the specific file and cell that produced
    it, without needing verbose/DEBUG output just to locate the problem."""
    return f" [{source_name} cell {idx}]" if source_name else f" [cell {idx}]"


class _AiModeTurnsExtraction(NamedTuple):
    """Result of _extract_ai_mode_turns(), including which expected markers
    were (or weren't) found -- the caller uses these flags to build a
    per-file anomaly summary, in addition to the WARNING already logged for
    specific cells/turns."""
    turns: list[tuple[str, str]]  # [(role, text), ...] -- see _extract_ai_mode_turns docstring
    n_response_labels_found: int
    found_products_boundary: bool | None  # None if no response label found at all (nothing to check)
    n_ambiguous_splits: int  # multi-turn cells where a prompt/response boundary couldn't be split precisely


def _strip_outer_bold_markers(text: str) -> str:
    """
    Strips a "**...**" wrapper spanning a WHOLE string, if present. Google's
    AI Mode activity-log HTML appears to wrap an entire prompt/response/
    title segment's text in a single <b>/<strong> tag purely for styling --
    uniformly, with no informational content (every segment gets it, not
    just an emphasized phrase within one) -- which _node_to_text() renders
    as literal "**" markers (see that function's docstring).

    Only strips a wrapper spanning the FULL text (immediately at the start
    AND the end); genuine content-level bold emphasis on just part of a
    longer string (e.g. the model's own markdown-formatted response
    emphasizing one phrase) is left completely alone, including a
    legitimately NESTED case where the whole field happens to also contain
    its own inner "**" -- only the outermost 2 characters on each end are
    ever removed, nothing in the middle is touched.
    """
    if text and len(text) >= 4 and text.startswith("**") and text.endswith("**"):
        return text[2:-2].strip()
    return text


def _extract_ai_mode_turns(
    response_nodes, *, cell_tag: str = "", logger: logging.Logger | None = None
) -> _AiModeTurnsExtraction:
    """
    Isolate ALL (response, next-prompt) pairs from an AI Mode cell's
    post-timestamp content -- a cell can contain MORE THAN ONE exchange:
    "Search's response:" <resp1>, "Your prompt:" <prompt2>,
    "Search's response:" <resp2>, ... rather than just one, so this walks
    through EVERY "Search's response:" label found (not just the first) to
    build the full sequence, rather than treating everything after the
    first response label as one (wrong) giant response.

    Each response segment runs from its own "Search's response:" label to
    the next one (or, for the last response, to the trailing
    "Products:"/"Productos:" boundary). If a "Your prompt:" label is found
    within that segment, the response ends there instead, and whatever
    follows (up to the next response label) is the NEXT prompt. A missing
    "Your prompt:" label (unconfirmed in Spanish exports -- see
    _AI_MODE_PROMPT_LABEL_RE) doesn't lose that segment's text: it's kept
    as part of the response rather than guessed at, and flagged via
    n_ambiguous_splits so it's visible rather than silently imprecise.

    Logs a WARNING (not just DEBUG) whenever an expected marker isn't found,
    since that's the actionable signal that a file uses a different
    format/locale than the ones this parser was built against and needs a
    look -- see _parse_ai_mode_html_conversations()'s per-file summary for
    the aggregated counts.

    Returns an _AiModeTurnsExtraction. `.turns` is [] if no response-label
    marker was found at all (nothing to reliably isolate) -- the caller's
    own no-response-label handling applies in that case, same as before
    this function supported multiple turns.
    """
    logger = logger or log

    response_parts: list[str] = []
    for node in response_nodes:
        node_name = getattr(node, 'name', None)
        if node_name == "br":
            # Preserve the line break as an actual "\n" (rather than just
            # skipping it) so the "(?:^|\n)" line-start anchors in
            # _AI_MODE_PRODUCTS_LABEL_RE can still match correctly once
            # everything is joined back into one string below.
            response_parts.append("\n")
            continue
        text = _node_to_text(node)
        if text.strip():
            response_parts.append(text)

    full_text = "".join(response_parts).strip()
    if not full_text:
        return _AiModeTurnsExtraction(turns=[], n_response_labels_found=0,
                                       found_products_boundary=None, n_ambiguous_splits=0)

    response_matches = list(_AI_MODE_RESPONSE_LABEL_RE.finditer(full_text))
    if not response_matches:
        # NOTE: deliberately DEBUG, not WARNING, here. Whether a missing
        # response label is a genuine per-cell anomaly or just this file's
        # normal format (some accounts'/exports' AI Mode activity never
        # includes response text at all) can only be judged in aggregate,
        # across the whole file -- see _parse_ai_mode_html_conversations(),
        # which escalates to WARNING itself when appropriate.
        logger.debug(
            "[ai_mode_html]%s No response-label marker ('Search's response:' / "
            "'Respuesta de la Búsqueda:') found -- this cell's response could not "
            "be isolated and will be OMITTED. Post-timestamp text began with: %r",
            cell_tag, full_text[:150],
        )
        return _AiModeTurnsExtraction(turns=[], n_response_labels_found=0,
                                       found_products_boundary=None, n_ambiguous_splits=0)

    turns: list[tuple[str, str]] = []
    found_products_boundary = False
    n_ambiguous_splits = 0

    for i, resp_match in enumerate(response_matches):
        is_last = (i == len(response_matches) - 1)
        segment_start = resp_match.end()
        segment_end = response_matches[i + 1].start() if not is_last else len(full_text)
        segment = full_text[segment_start:segment_end]

        if is_last:
            products_match = (_AI_MODE_PRODUCTS_LABEL_RE.search(segment)
                               or _AI_MODE_PRODUCTS_LABEL_FALLBACK_RE.search(segment))
            if products_match:
                found_products_boundary = True
                response_text = segment[:products_match.start()].strip()
            else:
                response_text = segment.strip()
                logger.warning(
                    "[ai_mode_html]%s No 'Products:'/'Productos:' boundary found after the "
                    "final response label -- the response for this cell may include trailing "
                    "product/settings boilerplate text. Response text ended with: %r",
                    cell_tag, response_text[-150:],
                )
            next_prompt_text = None
        else:
            prompt_label_match = _AI_MODE_PROMPT_LABEL_RE.search(segment)
            if prompt_label_match:
                response_text = segment[:prompt_label_match.start()].strip()
                next_prompt_text = segment[prompt_label_match.end():].strip()
            else:
                # No "Your prompt:" label found before the next response
                # label -- not confirmed to happen in any language seen so
                # far, but handled defensively: the whole segment is kept
                # as this response's text (nothing silently dropped), and
                # no next-prompt turn is produced for it, rather than
                # guessing where the response ends and the next prompt
                # begins.
                response_text = segment.strip()
                next_prompt_text = None
                n_ambiguous_splits += 1
                logger.warning(
                    "[ai_mode_html]%s Multi-turn cell: no 'Your prompt:' label found between "
                    "response #%d and the next response label -- could not separate this "
                    "response from the next prompt, so they're kept together as one response "
                    "turn rather than guessing a split point. Segment text: %r",
                    cell_tag, i + 1, segment[:200],
                )

        if response_text:
            turns.append(("model", _strip_outer_bold_markers(response_text)))
        if next_prompt_text:
            turns.append(("user", _strip_outer_bold_markers(next_prompt_text)))

    return _AiModeTurnsExtraction(
        turns=turns, n_response_labels_found=len(response_matches),
        found_products_boundary=found_products_boundary, n_ambiguous_splits=n_ambiguous_splits,
    )


def _parse_ai_mode_html_conversations(
    data: bytes, *, source_name: str | None = None, logger: logging.Logger | None = None
) -> list[GeminiConversation]:
    """
    Parse My Activity/AI Mode/MyActivity.html (or the Spanish "Modo IA"
    equivalent) into GeminiConversation objects.

    Shares the outer-cell/content-cell/timestamp-splitting structure with
    _parse_prompt_response_html_conversations() (same underlying Takeout
    template), but uses _extract_ai_mode_response() instead of taking the
    post-timestamp content verbatim, since that content is a labeled
    prompt-echo + response + products block rather than a bare response --
    see the module comment above _extract_ai_mode_response() for details.

    Each outer-cell becomes one GeminiConversation with one OR MORE turns --
    some cells contain a single exchange, others contain several in
    sequence ("Search's response:" <resp1>, "Your prompt:" <prompt2>,
    "Search's response:" <resp2>, ...; see _extract_ai_mode_turns()):
      - role="user"  text = the query itself, with Google's "Searched for"/
        "Buscaste" activity-log label stripped (see
        _strip_ai_mode_title_prefix()) -- kept as the raw label if that
        prefix wasn't recognized, since guessing would risk corrupting an
        unfamiliar format rather than leaving it inspectable. Only the
        FIRST user turn comes from the cell's title this way; any
        subsequent user turns come from a "Your prompt:" label within the
        cell's body instead.
      - role="model" text = each isolated response in turn (absent entirely
        if no response-label marker could be found at all, e.g. an
        opaque/product-only cell with no generated response)

    Thread grouping: no conversation IDs in this file. Each cell is its own
    object.

    Every anomaly (missing response-label, missing products-boundary,
    unrecognized title prefix) is logged as a WARNING via `logger` (falling
    back to the module logger if not supplied), tagged with source_name and
    the cell index so a differently-formatted file/cell can be tracked down
    directly from the log rather than needing verbose=True. A summary count
    is logged once per file at the end so anomalies aren't easy to miss even
    when they're spread across many cells.
    """
    logger = logger or log

    if not _BS4_AVAILABLE:
        raise ImportError(
            "beautifulsoup4 is required for HTML parsing. "
            "Install with: pip install beautifulsoup4"
        )

    soup = BeautifulSoup(data, "html.parser")
    outer_cells = soup.find_all("div", class_=re.compile(r"\bouter-cell\b"))
    log.debug("[ai_mode_html] found %d outer-cell divs", len(outer_cells))

    result: list[GeminiConversation] = []
    skipped_no_prompt = 0
    no_response_label_cells: list[tuple[int, str]] = []  # (idx, cell_tag)
    n_no_products_boundary = 0
    n_unrecognized_title_prefix = 0
    n_ambiguous_multi_turn_splits = 0
    anomalous_cell_indices: set[int] = set()
    # Random per-file token so positional ids ("html_<token>_<idx>") are
    # unique across files, exports and timepoints, not just within one file.
    file_token = uuid.uuid4().hex[:8]

    for idx, cell in enumerate(outer_cells):
        left = cell.find(
            "div",
            class_=lambda c: (
                isinstance(c, str) and " " in c and
                "content-cell" in c and
                "mdl-cell--6-col" in c and
                "mdl-typography--text-right" not in c
            )
        )
        if not left:
            skipped_no_prompt += 1
            continue

        all_children = list(left.children)
        timestamp_idx = None
        for i, child in enumerate(all_children):
            if getattr(child, 'name', None) is None:
                t = str(child).strip().replace("\u202f", " ")
                if _HTML_TS_PATTERN.search(t) or _HTML_TS_PATTERN_ES.search(t):
                    timestamp_idx = i
                    break

        if timestamp_idx is None:
            # No timestamp found — can't split; skip
            skipped_no_prompt += 1
            continue

        prompt_nodes   = all_children[:timestamp_idx]
        response_nodes = all_children[timestamp_idx + 1:]

        # --- Extract prompt/query text ---
        # Uses _node_to_text() uniformly for every node (NavigableString or
        # any tag), rather than a hand-rolled loop that only captured bare
        # text and treated any <a> tag as a file-attachment link. That
        # assumption makes sense for Gemini Apps (a chat message really can
        # have an uploaded file attachment), but AI Mode's actual query TEXT
        # is itself commonly wrapped in a hyperlink (e.g. linking back to
        # the search results) -- treating it as an "attachment" was
        # silently diverting the entire real query out of the title into a
        # "[Attached: ...]" suffix, leaving query_text as JUST that suffix
        # once the bare "Searched for"/"Buscaste" label (all that was left
        # in prompt_parts) got stripped off by _strip_ai_mode_title_prefix.
        # _node_to_text()'s own fallback already recurses into an <a> tag's
        # children correctly, same as it does for <span>/<em>/etc.
        prompt_parts: list[str] = []
        for node in prompt_nodes:
            if getattr(node, 'name', None) == "br":
                continue
            t = _node_to_text(node).replace("\u202f", " ").replace("\xa0", " ").strip()
            if t and t != "-":
                prompt_parts.append(t)

        if not prompt_parts:
            skipped_no_prompt += 1
            continue

        prompt_text = " ".join(prompt_parts)
        # Google's AI Mode template appears to wrap some titles' entire text
        # in <b>/<strong> (a uniform styling choice, not genuine emphasis on
        # a specific phrase) -- _node_to_text() renders that as a literal
        # "**...**" wrapper, which is stripped here the same way as for
        # response/prompt text in _extract_ai_mode_turns() below.
        prompt_text = _strip_outer_bold_markers(prompt_text)

        cell_tag = _cell_ref(source_name, idx)

        if not _AI_MODE_TITLE_PREFIX_RE.match(prompt_text):
            n_unrecognized_title_prefix += 1
            anomalous_cell_indices.add(idx)
            logger.warning(
                "[ai_mode_html]%s Title text doesn't start with a recognized prefix "
                "('Searched for' / 'Buscaste') -- this may be a different locale or "
                "activity type than this parser was built against. Title began with: %r",
                cell_tag, prompt_text[:150],
            )

        # Isolate the actual query from Google's "Searched for X" activity-log
        # label -- same label-based approach as _extract_ai_mode_response().
        # Falls back to the raw (unstripped) text above if the prefix wasn't
        # recognized, since that's already flagged as an anomaly.
        query_text = _strip_ai_mode_title_prefix(prompt_text)

        # --- Extract timestamp ---
        ts = _parse_html_timestamp(left)  # searches whole cell, always finds it
        timestamp = ts.local

        # --- Extract response text (isolated from the prompt-echo/products
        # block) -- a cell can contain MORE THAN ONE exchange, so this
        # returns every (response, next-prompt) pair found, not just one. ---
        extraction = _extract_ai_mode_turns(response_nodes, cell_tag=cell_tag, logger=logger)
        if extraction.n_response_labels_found == 0:
            no_response_label_cells.append((idx, cell_tag))
        else:
            if extraction.found_products_boundary is False:
                n_no_products_boundary += 1
                anomalous_cell_indices.add(idx)
            if extraction.n_ambiguous_splits:
                n_ambiguous_multi_turn_splits += extraction.n_ambiguous_splits
                anomalous_cell_indices.add(idx)

        # --- Build turns: the initial user query (from the title), then
        # whatever alternating model/user turns were found in the cell's
        # remaining content -- a single "Search's response:" or a longer
        # "Search's response:" / "Your prompt:" / "Search's response:" / ...
        # sequence are both handled the same way here. ---
        turns: list[GeminiTurn] = [
            GeminiTurn(role="user", text=query_text, timestamp=timestamp,
                       tz_label=ts.tz_label, timestamp_utc=ts.utc)
        ]
        for role, text in extraction.turns:
            turns.append(GeminiTurn(role=role, text=text, timestamp=None))

        result.append(GeminiConversation(
            id=f"html_{file_token}_{idx}",
            title=query_text[:80],
            created_at=timestamp,
            turns=turns,
            created_at_tz_label=ts.tz_label,
            created_at_utc=ts.utc,
        ))

    log.debug(
        "[ai_mode_html] %d cells -> %d conversations, %d skipped (no timestamp/prompt)",
        len(outer_cells), len(result), skipped_no_prompt
    )

    # A missing response label on EVERY cell in the file is a different
    # situation than a missing label on SOME cells: the former looks like a
    # legitimate, consistent export variant (this account's/export's AI Mode
    # activity simply doesn't include response text at all -- e.g. Google
    # Search's AI Mode logging response content only for some accounts or
    # some snapshot of the feature), not a parsing defect, so it's logged
    # once at INFO rather than as a per-cell WARNING. A PARTIAL pattern
    # (some cells have the label, some don't, within the same file) is much
    # more likely to indicate an actual anomaly worth flagging per cell.
    if outer_cells and len(no_response_label_cells) == len(outer_cells):
        logger.info(
            "[ai_mode_html]%s This export's AI Mode entries do not include response text "
            "for any of the %d queries found -- treated as a valid query-only export "
            "variant (not a parsing anomaly). All %d queries were still captured as "
            "prompts; there are simply no response rows for this file.",
            f" [{source_name}]" if source_name else "",
            len(outer_cells), len(outer_cells),
        )
    elif no_response_label_cells:
        for idx, cell_tag in no_response_label_cells:
            logger.warning(
                "[ai_mode_html]%s No response-label marker ('Search's response:' / "
                "'Respuesta de la Búsqueda:') found for this cell, while other cells in "
                "the same file DO have one -- this cell's response could not be isolated "
                "and will be OMITTED.",
                cell_tag,
            )
        anomalous_cell_indices.update(idx for idx, _ in no_response_label_cells)

    if anomalous_cell_indices:
        logger.warning(
            "[ai_mode_html]%s SUMMARY: %d/%d cells had at least one formatting anomaly -- "
            "%d missing a response-label marker (response omitted for those cells), "
            "%d missing a Products/Productos boundary (response may retain trailing "
            "boilerplate), %d with an unrecognized title prefix, %d multi-turn response/"
            "next-prompt boundaries that couldn't be split precisely (kept together rather "
            "than guessed). This file may use a different format/locale than this parser was "
            "built against -- re-run with verbose=True to see each affected cell individually.",
            f" [{source_name}]" if source_name else "",
            len(anomalous_cell_indices), len(outer_cells),
            sum(1 for idx in anomalous_cell_indices if idx in {i for i, _ in no_response_label_cells}),
            n_no_products_boundary, n_unrecognized_title_prefix, n_ambiguous_multi_turn_splits,
        )

    return result


# ---------------------------------------------------------------------------
# ZIP scanning helper
# ---------------------------------------------------------------------------

def _scan_zip(zip_path: str, verbose: bool = False) -> None:
    """
    Print every file in the ZIP and whether it was recognised.
    Useful for diagnosing why expected files aren't being parsed.
    """
    print(f"\n=== ZIP contents: {zip_path} ===")
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = zf.infolist()
    print(f"Total files: {len(entries)}\n")

    recognised = []
    unrecognised = []
    for info in entries:
        name = info.filename
        kind = _classify_search(name)
        is_gc = _is_gemini_conv(name)
        if kind or is_gc:
            tag = "gemini_conv" if is_gc else f"{kind[0]}/{kind[1]}"
            recognised.append((name, tag, info.file_size))
        else:
            unrecognised.append(name)

    if recognised:
        print("RECOGNISED files:")
        for name, tag, size in recognised:
            print(f"  [{tag:28s}] {size:>10,} bytes  {name}")
    else:
        print("RECOGNISED files: none")

    if verbose:
        print(f"\nAll other files ({len(unrecognised)}):")
        for name in unrecognised:
            print(f"  {name}")
    else:
        print(f"\n(Pass verbose=True to _scan_zip() to see all {len(unrecognised)} other files)")
    print()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_takeout_zip(
    zip_path: str,
    *,
    prefer_json: bool = True,
    include_gemini_activity: bool = True,
    include_ai_mode: bool = True,
    verbose: bool = False,
) -> list[SearchEntry]:
    """
    Parse Gemini activity logs and AI Mode activity logs from a Takeout ZIP.

    Args:
        zip_path:               Path to the .zip file.
        prefer_json:            If JSON parsed successfully, discard HTML results
                                for the same source.
        include_gemini_activity: Include My Activity/Gemini and My Activity/Gemini Apps records.
        include_ai_mode:        Include My Activity/AI Mode ('Modo IA') records.
        verbose:                Enable DEBUG logging and print a ZIP file inventory.

    Returns:
        list[SearchEntry] sorted newest-first. Includes gemini activity and
        AI Mode entries; use ParseResult.gemini_activity or
        ParseResult.ai_mode_activity to split them out.
    """
    if verbose:
        _scan_zip(zip_path)

    sources_to_skip: set[str] = set()
    if not include_gemini_activity:
        sources_to_skip |= GEMINI_ACTIVITY_SOURCES
    if not include_ai_mode:
        sources_to_skip.add("ai_mode")

    # Collect files from ZIP
    found: dict[tuple[str, str], list[tuple[str, bytes]]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            kind = _classify_search(info.filename)
            if kind is None:
                continue
            source, fmt = kind
            if source in sources_to_skip:
                continue
            raw = zf.read(info.filename)
            found.setdefault(kind, []).append((info.filename, raw))
            log.debug("Queued for parsing: %s -> source=%s fmt=%s (%d bytes)",
                      info.filename, source, fmt, len(raw))

    if not found:
        log.warning(
            "No recognised Gemini/AI Mode activity-log files found in ZIP. "
            "Run with verbose=True to see full file inventory."
        )

    all_entries: list[SearchEntry] = []

    if prefer_json:
        # Parse JSON and HTML separately per source; keep JSON if it yielded results
        for source in {s for s, _ in found}:
            json_entries: list[SearchEntry] = []
            html_entries: list[SearchEntry] = []
            for (s, fmt), items in found.items():
                if s != source:
                    continue
                for zip_name, raw in items:
                    try:
                        parsed = (_parse_json_activity if fmt == "json"
                                  else _parse_html_activity)(raw, source)
                        (json_entries if fmt == "json" else html_entries).extend(parsed)
                    except Exception as exc:
                        log.warning("Could not parse %s: %s", zip_name, exc)
            if json_entries:
                log.debug("[%s] prefer_json: using %d JSON results, discarding %d HTML results",
                          source, len(json_entries), len(html_entries))
                all_entries.extend(json_entries)
            else:
                log.debug("[%s] prefer_json: JSON empty/absent, using %d HTML results",
                          source, len(html_entries))
                all_entries.extend(html_entries)
    else:
        for (source, fmt), items in found.items():
            for zip_name, raw in items:
                try:
                    parsed = (_parse_json_activity if fmt == "json"
                              else _parse_html_activity)(raw, source)
                    all_entries.extend(parsed)
                except Exception as exc:
                    log.warning("Could not parse %s: %s", zip_name, exc)

    all_entries.sort(
        key=lambda e: _sort_key_utc(e.timestamp, e.timestamp_utc),  # safe for mixed naive/aware times
        reverse=True,
    )

    if verbose:
        by_source: dict[str, int] = {}
        for e in all_entries:
            by_source[e.source] = by_source.get(e.source, 0) + 1
        print("=== Activity-log parse results ===")
        for src, count in sorted(by_source.items()):
            print(f"  {src:28s}: {count} entries")
        print(f"  {'TOTAL':28s}: {len(all_entries)}")
        print()

    return all_entries


def _normalize_prompt(text: str | None) -> str:
    return " ".join((text or "").split()).lower()


def _drop_html_duplicates_of_json(
    json_convos: list[GeminiConversation], html_convos: list[GeminiConversation],
    max_time_diff_seconds: float = 120.0,
) -> list[GeminiConversation]:
    """
    The same Gemini exchange can appear both in the full-conversation JSON
    and in the per-exchange HTML activity file. Drop an HTML exchange when a
    JSON user turn has the same prompt text (whitespace/case-insensitive)
    and, if both sides have a UTC timestamp, lies within
    max_time_diff_seconds of it. HTML exchanges with no JSON counterpart are
    kept (nothing is lost if the JSON is incomplete).
    """
    json_turns: dict[str, list] = {}
    for conv in json_convos:
        for t in conv.turns:
            if t.role == "user":
                json_turns.setdefault(_normalize_prompt(t.text), []).append(t.timestamp_utc or t.timestamp)

    kept = []
    for conv in html_convos:
        prompt = _normalize_prompt(conv.first_user_message)
        html_time = conv.created_at_utc
        candidates = json_turns.get(prompt, [])
        duplicate = any(
            html_time is None or json_time is None
            or abs((_sort_key_utc(json_time) - html_time).total_seconds()) <= max_time_diff_seconds
            for json_time in candidates
        )
        if not duplicate:
            kept.append(conv)
    return kept


def parse_gemini_zip(zip_path: str, *, verbose: bool = False) -> list[GeminiConversation]:
    """
    Parse full Gemini conversations from:
      - Takeout/Gemini Apps/MyActivity.json          (structured JSON, preferred)
      - My Activity/Gemini Apps/MyActivity.html       (HTML fallback with prompt+response)

    When both are present, HTML exchanges that duplicate a JSON conversation
    turn are dropped (see _drop_html_duplicates_of_json()).

    Returns [] if neither source is present.
    """
    json_results: list[GeminiConversation] = []
    html_results: list[GeminiConversation] = []
    found_json = False
    found_html = False

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if _is_gemini_conv(info.filename):
                found_json = True
                log.debug("Found Gemini conv JSON: %s (%d bytes)", info.filename, info.file_size)
                raw = zf.read(info.filename)
                try:
                    convos = _parse_gemini_conversations(raw)
                    log.debug("%s: parsed %d conversations", info.filename, len(convos))
                    json_results.extend(convos)
                except Exception as exc:
                    log.warning("Could not parse %s: %s", info.filename, exc)

            elif _is_gemini_apps_html(info.filename):
                found_html = True
                log.debug("Found Gemini Apps HTML: %s (%d bytes)", info.filename, info.file_size)
                raw = zf.read(info.filename)
                try:
                    convos = _parse_prompt_response_html_conversations(raw)
                    log.debug("%s: parsed %d exchange records", info.filename, len(convos))
                    html_results.extend(convos)
                except Exception as exc:
                    log.warning("Could not parse %s: %s", info.filename, exc)

    if not found_json and not found_html:
        log.debug(
            "No Gemini conversation source found. "
            "Gemini may not have been selected during Takeout export, "
            "or Gemini Apps Activity may be disabled in your Google account."
        )

    if json_results and html_results:
        n_html = len(html_results)
        html_results = _drop_html_duplicates_of_json(json_results, html_results)
        log.debug(
            "Both Gemini JSON and HTML sources found -- dropped %d HTML exchange(s) already "
            "present in the JSON, kept %d.", n_html - len(html_results), len(html_results)
        )

    results = json_results + html_results
    # _sort_key_utc: JSON times are tz-aware UTC, HTML times are naive local
    # -- comparing them directly raises TypeError.
    results.sort(
        key=lambda c: _sort_key_utc(c.created_at, c.created_at_utc),
        reverse=True,
    )
    return results


def parse_ai_mode_zip(
    zip_path: str, *, verbose: bool = False, logger: logging.Logger | None = None
) -> list[GeminiConversation]:
    """
    Parse full AI Mode conversations (query + AI-generated response) from:
      - My Activity/AI Mode/MyActivity.html (or Spanish "Modo IA" equivalent)

    Mirrors parse_gemini_zip(), reusing the same GeminiConversation/GeminiTurn
    shape, but uses the dedicated _parse_ai_mode_html_conversations() parser
    rather than _parse_prompt_response_html_conversations(): AI Mode's HTML
    shares the same outer-cell/content-cell/timestamp layout as Gemini Apps',
    but the content after the timestamp is a labeled "your prompt (echoed) /
    response / products" block rather than a bare response -- see the module
    comment above _extract_ai_mode_response() for why that needs separate
    handling.
    NOTE: no JSON full-conversation source is known for AI Mode (unlike
    Gemini, which also has a top-level "Gemini Apps/MyActivity.json"); if
    one exists, extend this function analogous to parse_gemini_zip().

    logger: if supplied (e.g. the per-participant run logger from
    process_google_takeout()), formatting-anomaly WARNINGs from
    _parse_ai_mode_html_conversations() are emitted through it -- so they
    land in that run's log file -- instead of only through the module-level
    logger, whose output depends on whatever logging config the caller has
    set up (may go nowhere in an unconfigured batch run).

    Returns [] if no AI Mode conversation HTML is present.
    """
    results: list[GeminiConversation] = []
    found_html = False

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if _is_ai_mode_html(info.filename):
                found_html = True
                log.debug("Found AI Mode HTML: %s (%d bytes)", info.filename, info.file_size)
                raw = zf.read(info.filename)
                try:
                    convos = _parse_ai_mode_html_conversations(
                        raw, source_name=info.filename, logger=logger,
                    )
                    log.debug("%s: parsed %d exchange records", info.filename, len(convos))
                    results.extend(convos)
                except Exception as exc:
                    log.warning("Could not parse %s: %s", info.filename, exc)

    if not found_html:
        log.debug(
            "No AI Mode conversation source found. "
            "AI Mode may not be available/enabled on this Google account, "
            "or the feature may not have been included in this Takeout export."
        )

    # _sort_key_utc: JSON times are tz-aware UTC, HTML times are naive local
    # -- comparing them directly raises TypeError.
    results.sort(
        key=lambda c: _sort_key_utc(c.created_at, c.created_at_utc),
        reverse=True,
    )
    return results


# ---------------------------------------------------------------------------
# Harmonized chatbot output schema (matches ChatGPT / Copilot parsers)
# ---------------------------------------------------------------------------
# See scripts/01a_parse_chatgpt.py and scripts/01c_parse_copilot.py. Both
# write a "messages" CSV with one row per message and a "metadata" CSV with
# one row per conversation. This section converts parsed GeminiConversation
# objects into the same two schemas so scripts/02_merge_participant_logs.py
# can merge Gemini output alongside ChatGPT/Claude/Copilot for the same participant.

GEMINI_ROLE_MAP = {
    "user": "user",
    "model": "assistant",
}

# Beyond the columns shared with GPT/Copilot, Gemini messages also carry
# tz_label/timestamp_utc: HTML-sourced conversations (the only source with
# full response text) get positional ids that aren't stable across separate
# Takeout exports, so scripts/02_merge_participant_logs.py needs the
# resolved UTC timestamp (not just a local unix time of unknown origin) to
# reliably deduplicate messages re-exported in a different timezone.
_GEMINI_MESSAGE_COLUMNS = [
    "conversation_id", "conversation_title", "message_id", "role", "content",
    "timestamp_unix", "timestamp_datetime", "timestamp_utc", "tz_label",
    "conversation_created_unix", "conversation_created_datetime", "conversation_created_utc",
]

_GEMINI_METADATA_COLUMNS = [
    "conversation_id", "title", "create_time_unix", "create_time_datetime", "create_time_utc",
    "update_time_unix", "update_time_datetime", "update_time_utc", "message_count",
    "num_user_messages", "num_assistant_messages",
]


def _dt_to_unix(dt: datetime | None) -> float | None:
    """Best-effort conversion of a (possibly naive) datetime to a Unix timestamp."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def deduplicate_gemini_conversations(gemini: list[GeminiConversation]) -> list[GeminiConversation]:
    """
    Drop conversations with a duplicate id, e.g. when the same JSON-sourced
    conversation shows up in more than one Takeout export for a participant.
    HTML-sourced conversations get ids like "html_<random token>_<index>"
    that are generated fresh on every parse, so the same exchange gets a
    different id in each export -- those are never deduplicated by id here
    (scripts/02_merge_participant_logs.py deduplicates them by content +
    UTC timestamp instead).
    """
    seen: set[str] = set()
    deduped: list[GeminiConversation] = []
    for conv in gemini:
        cid = conv.id
        if cid and not str(cid).startswith("html_"):
            if cid in seen:
                continue
            seen.add(cid)
        deduped.append(conv)
    return deduped


def gemini_conversations_to_dataframes(
    gemini: list[GeminiConversation],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert parsed Gemini conversations into (mostly) the same messages/
    metadata schema used by the ChatGPT and Copilot parsers:

    messages columns:
        conversation_id, conversation_title, message_id, role, content,
        timestamp_unix, timestamp_datetime, timestamp_utc, tz_label,
        conversation_created_unix, conversation_created_datetime, conversation_created_utc

    metadata columns:
        conversation_id, title, create_time_unix, create_time_datetime, create_time_utc,
        update_time_unix, update_time_datetime, update_time_utc, message_count,
        num_user_messages, num_assistant_messages

    timestamp_utc / tz_label are extra columns not present in the GPT/Copilot
    schema (those parsers already have a reliable single timezone). They
    exist here because HTML-sourced Gemini conversations don't have stable
    ids across independent Takeout exports -- scripts/02_merge_participant_logs.py
    uses the resolved UTC timestamp instead to catch cross-export duplicates.

    Gemini's "model" role is mapped to "assistant" to match the vocabulary
    used by the GPT/Copilot parsers. message_id is a standalone random
    alphanumeric code (not derived from conversation_id), matching the
    convention used for Copilot messages -- NOT the conversation's own id.
    """
    messages = []
    metadata = []

    for conv in gemini:
        # Prefer the normalized UTC timestamp when available (JSON-sourced
        # turns always have one; HTML-sourced turns only if the printed
        # timezone marker was resolvable -- see _resolve_tz_offset_hours()).
        conv_created_dt = conv.created_at_utc or conv.created_at
        conv_created_unix = _dt_to_unix(conv_created_dt)
        conv_created_str = conv_created_dt.strftime("%Y-%m-%d %H:%M:%S") if conv_created_dt else None
        conv_created_utc_iso = conv.created_at_utc.isoformat() if conv.created_at_utc else None

        turn_timestamps = []
        num_user = 0
        num_assistant = 0

        for turn in conv.turns:
            turn_dt = turn.timestamp_utc or turn.timestamp
            turn_unix = _dt_to_unix(turn_dt)
            turn_str = turn_dt.strftime("%Y-%m-%d %H:%M:%S") if turn_dt else None
            turn_utc_iso = turn.timestamp_utc.isoformat() if turn.timestamp_utc else None
            if turn_unix is not None:
                turn_timestamps.append(turn_unix)

            role = GEMINI_ROLE_MAP.get(turn.role, turn.role)
            if role == "user":
                num_user += 1
            elif role == "assistant":
                num_assistant += 1

            if not (turn.text or "").strip():
                continue

            messages.append({
                "conversation_id": conv.id,
                "conversation_title": conv.title,
                "message_id": uuid.uuid4().hex[:12],
                "role": role,
                "content": turn.text,
                "timestamp_unix": turn_unix,
                "timestamp_datetime": turn_str,
                "timestamp_utc": turn_utc_iso,
                "tz_label": turn.tz_label,
                "conversation_created_unix": conv_created_unix,
                "conversation_created_datetime": conv_created_str,
                "conversation_created_utc": conv_created_utc_iso,
            })

        update_unix = max(turn_timestamps) if turn_timestamps else conv_created_unix
        update_dt = (
            datetime.fromtimestamp(update_unix, tz=timezone.utc) if update_unix is not None else None
        )

        metadata.append({
            "conversation_id": conv.id,
            "title": conv.title,
            "create_time_unix": conv_created_unix,
            "create_time_datetime": conv_created_str,
            "create_time_utc": conv_created_utc_iso,
            "update_time_unix": update_unix,
            "update_time_datetime": update_dt.strftime("%Y-%m-%d %H:%M:%S") if update_dt else None,
            "update_time_utc": update_dt.isoformat() if update_dt else None,
            "message_count": len(conv.turns),
            "num_user_messages": num_user,
            "num_assistant_messages": num_assistant,
        })

    messages_df = pd.DataFrame(messages, columns=_GEMINI_MESSAGE_COLUMNS)
    metadata_df = pd.DataFrame(metadata, columns=_GEMINI_METADATA_COLUMNS)
    return messages_df, metadata_df


def parse_all(
    zip_path: str,
    *,
    prefer_json: bool = True,
    verbose: bool = False,
    logger: logging.Logger | None = None,
) -> ParseResult:
    """Parse everything. Returns ParseResult(searches, gemini, ai_mode).

    logger: if supplied, passed through to parse_ai_mode_zip() so its
    formatting-anomaly WARNINGs (see _parse_ai_mode_html_conversations())
    land in that logger's output -- e.g. the per-participant run log file
    when called from process_google_takeout() -- instead of only the
    module-level logger.
    """
    searches = parse_takeout_zip(zip_path, prefer_json=prefer_json, verbose=verbose)
    gemini   = parse_gemini_zip(zip_path, verbose=verbose)
    ai_mode  = parse_ai_mode_zip(zip_path, verbose=verbose, logger=logger)
    return ParseResult(searches=searches, gemini=gemini, ai_mode=ai_mode)

_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)

def _sort_key_utc(dt: datetime | None, dt_utc: datetime | None = None) -> datetime:
    """
    Always-aware datetime for sorting. Prefers the resolved UTC value; otherwise
    falls back to the raw timestamp, treating a naive one as UTC (same convention
    as _dt_to_unix). Entries with no usable time sort as the oldest.
    """
    d = dt_utc or dt
    if d is None:
        return _MIN_UTC
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d

def _merge_parse_results(results: list[ParseResult]) -> ParseResult:
    """
    Concatenate multiple ParseResult objects -- e.g. from several Takeout ZIPs
    belonging to the same participant/timepoint -- into one, sorted
    chronologically (newest-first, matching parse_takeout_zip's convention).

    Gemini and AI Mode conversations are deduplicated by id where possible
    (see deduplicate_gemini_conversations()) -- JSON-sourced conversations
    that appear in more than one export are collapsed to one. HTML-sourced
    conversations (AI Mode has no known JSON source, so this is *all* of
    them) can't be deduplicated this way (their ids are positional, not
    stable across exports); scripts/02_merge_participant_logs.py
    handles those separately using content + resolved UTC timestamp.

    Called unconditionally (even for a single-element list) so output
    ordering is identical whether one input file or several were supplied.
    """
    all_searches = [e for r in results for e in r.searches]
    all_gemini = deduplicate_gemini_conversations([c for r in results for c in r.gemini])
    all_ai_mode = deduplicate_gemini_conversations([c for r in results for c in r.ai_mode])

    all_searches.sort(
        key=lambda e: _sort_key_utc(e.timestamp, getattr(e, "timestamp_utc", None)),
        reverse=True,
    )
    all_gemini.sort(
        key=lambda c: _sort_key_utc(c.created_at, getattr(c, "created_at_utc", None)),
        reverse=True,
    )
    all_ai_mode.sort(
        key=lambda c: _sort_key_utc(c.created_at, getattr(c, "created_at_utc", None)),
        reverse=True,
    )
    return ParseResult(searches=all_searches, gemini=all_gemini, ai_mode=all_ai_mode)


# ---------------------------------------------------------------------------
# De-identification (uses chatbot_pipeline.deidentify)
# ---------------------------------------------------------------------------

def _deidentify_conversations(
    conversations: list[GeminiConversation],
    entity_map_path: str,
    logger: logging.Logger,
    label: str,
) -> list[GeminiConversation]:
    """
    De-identify a list of GeminiConversation objects (titles + turn text),
    sharing entity_map_path so the same person/email/phone number gets the
    same label consistently. Used for both Gemini and AI Mode conversations
    -- they're the same dataclass shape, just from different sources.
    """
    from chatbot_pipeline.deidentify import deidentify_dataframe

    if not conversations:
        return []

    title_df = pd.DataFrame({"title": [c.title or "" for c in conversations]})
    title_df = deidentify_dataframe(
        title_df, columns=["title"], entity_map_path=entity_map_path, logger=logger,
    )

    turn_rows = [
        {"conv_idx": ci, "turn_idx": ti, "text": turn.text}
        for ci, conv in enumerate(conversations)
        for ti, turn in enumerate(conv.turns)
    ]

    if turn_rows:
        turns_df = pd.DataFrame(turn_rows)
        turns_df = deidentify_dataframe(
            turns_df, columns=["text"], entity_map_path=entity_map_path, logger=logger,
        )
        text_lookup = {
            (row.conv_idx, row.turn_idx): row.text_deidentified
            for row in turns_df.itertuples()
        }
    else:
        text_lookup = {}

    new_conversations = []
    for ci, conv in enumerate(conversations):
        new_title = title_df["title_deidentified"].iloc[ci] or None
        new_turns = [
            GeminiTurn(
                role=turn.role,
                text=text_lookup.get((ci, ti), turn.text),
                timestamp=turn.timestamp,
                tz_label=turn.tz_label,
                timestamp_utc=turn.timestamp_utc,
            )
            for ti, turn in enumerate(conv.turns)
        ]
        new_conversations.append(GeminiConversation(
            id=conv.id, title=new_title, created_at=conv.created_at, turns=new_turns,
            created_at_tz_label=conv.created_at_tz_label,
            created_at_utc=conv.created_at_utc,
        ))
    logger.debug(
        f"De-identified {len(new_conversations)} {label} conversations ({len(turn_rows)} turns)."
    )
    return new_conversations


def _deidentify_result(
    result: ParseResult,
    entity_map_path: str,
    logger: logging.Logger,
) -> ParseResult:
    """
    De-identify a ParseResult using deidentify_dataframe() from
    chatbot_pipeline.deidentify (see that module for setup requirements,
    score thresholds, and protected-terms behavior).

    Runs passes over activity-log entries, Gemini conversation titles +
    turn text, and AI Mode conversation titles + turn text -- all sharing
    the same entity_map_path, so the same person/email/phone number gets
    the same label (PERSON1, EMAIL_ADDRESS2, ...) consistently across every
    field, and across repeated runs.
    """
    from chatbot_pipeline.deidentify import deidentify_dataframe

    # --- activity-log entries ---
    if result.searches:
        search_df = pd.DataFrame({"query": [e.query for e in result.searches]})
        search_df = deidentify_dataframe(
            search_df, columns=["query"], entity_map_path=entity_map_path, logger=logger,
        )
        new_searches = [
            # url is dropped (None): activity-log URLs can embed the query
            # text itself, which text de-identification doesn't reach.
            SearchEntry(query=deid_query, timestamp=e.timestamp, source=e.source, url=None,
                        tz_label=e.tz_label, timestamp_utc=e.timestamp_utc)
            for e, deid_query in zip(result.searches, search_df["query_deidentified"])
        ]
        logger.debug(f"De-identified {len(new_searches)} search/activity queries.")
    else:
        new_searches = []

    new_gemini = _deidentify_conversations(result.gemini, entity_map_path, logger, "Gemini")
    new_ai_mode = _deidentify_conversations(result.ai_mode, entity_map_path, logger, "AI Mode")

    return ParseResult(searches=new_searches, gemini=new_gemini, ai_mode=new_ai_mode)


# ---------------------------------------------------------------------------
# Batch pipeline (participant/timepoint logging + directory-wide extraction)
# ---------------------------------------------------------------------------
#
# Per-run file logging, participant/timepoint inference from the ZIP path, a
# single-group processing function, and a directory-wide batch runner with a
# meta-log summary. Multiple input ZIPs for the same participant/timepoint
# are grouped together and merged into one output.

# Module-level settings used by the batch functions below. Set them by
# calling run_google_takeout_pipeline(root_dir=..., output_base=..., cfg=...)
# rather than touching these globals directly.
OUTPUT_BASE = ''   # output root (one level above per-participant folders)
INPUT_ROOT = ''    # input root (one level above per-participant folders)
CONFIG: dict = {}  # loaded pipeline YAML config (timepoints, participants, google_takeout)

# Written after a participant/timepoint finishes successfully -- even one
# with no Gemini/AI Mode data at all -- so it isn't re-parsed on every run
# (used to skip when overwrite_output=False).
_DONE_MARKER_SUFFIX = "_google-takeout_done.json"

def _setup_logger(log_path: str) -> logging.Logger:
    """
    Create and return a logger that writes to both a timestamped log file and
    stdout.

    Parameters:
        log_path (str): Full path to the log file to create.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def _infer_participant_timepoint(zip_path: str) -> tuple[str | None, str]:
    """
    Infer (participant_id, timepoint_label) from a ZIP path.

    The participant id comes from the first folder below INPUT_ROOT (passed
    through participants.folder_regex from the config, if set -- see
    chatbot_pipeline.config.participant_id_from_folder). The timepoint
    label comes from matching the config's timepoint patterns against the
    ZIP's path relative to INPUT_ROOT (all folder names plus the file name),
    see chatbot_pipeline.config.detect_timepoint.

    Returns participant_id=None if the participant folder doesn't match
    participants.folder_regex (the ZIP is then skipped). Raises ValueError
    if timepoints are configured but none matches this path.
    """
    from chatbot_pipeline.config import detect_timepoint, participant_id_from_folder

    rel_path = os.path.relpath(zip_path, INPUT_ROOT)
    parts = rel_path.split(os.sep)
    if len(parts) < 2:
        # ZIP sits directly in INPUT_ROOT -- no participant folder to read an id from.
        return None, ''
    participant_id = participant_id_from_folder(parts[0], CONFIG)
    if participant_id is None:
        return None, ''
    timepoint = detect_timepoint(rel_path, CONFIG)
    return participant_id, timepoint


def _output_prefix(participant_id: str, timepoint: str) -> str:
    return os.path.join(OUTPUT_BASE, participant_id, timepoint, f'{participant_id}_{timepoint}')


def _already_processed(output_prefix: str) -> bool:
    return os.path.exists(output_prefix + _DONE_MARKER_SUFFIX)


def _write_done_marker(output_prefix: str, zip_paths: list[str], written: dict) -> None:
    with open(output_prefix + _DONE_MARKER_SUFFIX, "w", encoding="utf-8") as fh:
        json.dump({
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "n_input_zips": len(zip_paths),
            "outputs": sorted(os.path.basename(p) for p in written.values()),
        }, fh, indent=2)


def _write_parse_result_csvs(
    result: ParseResult,
    output_prefix: str,
    logger: logging.Logger,
) -> dict[str, str]:
    """
    Write a ParseResult to CSV/JSON files sharing a common path prefix.

    Produces up to eight files:
        <output_prefix>_gemini-activity.csv        Gemini activity log entries
        <output_prefix>_ai-mode.csv                AI Mode ('Modo IA') activity log entries
        <output_prefix>_gemini_conversations.csv   Full Gemini conversation messages
                                                    (same schema as the ChatGPT/Copilot
                                                    parsers -- see
                                                    gemini_conversations_to_dataframes())
        <output_prefix>_gemini_metadata.csv        One row per Gemini conversation
        <output_prefix>_gemini-turns.json          Full Gemini conversation turns
                                                    (archival; de-identified if the
                                                    result passed in was)
        <output_prefix>_ai_mode_conversations.csv  Full AI Mode query+response messages
                                                    (same schema as Gemini messages)
        <output_prefix>_ai_mode_metadata.csv       One row per AI Mode conversation
        <output_prefix>_ai-mode-turns.json         Full AI Mode conversation turns
                                                    (archival; de-identified if the
                                                    result passed in was)

    Parameters:
        result (ParseResult): Output of parse_all() (or _merge_parse_results()).
        output_prefix (str): Path prefix (no extension) shared by all outputs.
        logger (logging.Logger): Logger for status messages.

    Returns:
        dict[str, str]: Mapping of output kind -> file path, for files
            actually written.
    """
    written: dict[str, str] = {}

    act_csv_path = f"{output_prefix}_gemini-activity.csv"
    if result.gemini_activity:
        with open(act_csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["timestamp", "source", "query", "url", "tz_label", "timestamp_utc"])
            w.writeheader()
            w.writerows(e.to_dict() for e in result.gemini_activity)
        logger.info(f"Gemini activity log ({len(result.gemini_activity)}) -> {act_csv_path}")
        written["gemini_activity"] = act_csv_path
    else:
        logger.info("No Gemini activity log entries to write")

    ai_mode_csv_path = f"{output_prefix}_ai-mode.csv"
    if result.ai_mode_activity:
        with open(ai_mode_csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["timestamp", "source", "query", "url", "tz_label", "timestamp_utc"])
            w.writeheader()
            w.writerows(e.to_dict() for e in result.ai_mode_activity)
        logger.info(f"AI Mode activity log ({len(result.ai_mode_activity)}) -> {ai_mode_csv_path}")
        written["ai_mode_activity"] = ai_mode_csv_path
    else:
        logger.info("No AI Mode activity log entries to write")

    if result.gemini:
        # Full turn structure, kept for archival purposes.
        turns_json_path = f"{output_prefix}_gemini-turns.json"
        with open(turns_json_path, "w", encoding="utf-8") as fh:
            json.dump([c.to_dict() for c in result.gemini], fh, ensure_ascii=False, indent=2)
        written["gemini_turns_json"] = turns_json_path

        # Harmonized messages/metadata CSVs -- same schema as the ChatGPT and
        # Copilot parsers (see gemini_conversations_to_dataframes()), so
        # scripts/02_merge_participant_logs.py can merge this in
        # alongside ChatGPT/Claude/Copilot for the same participant.
        messages_df, metadata_df = gemini_conversations_to_dataframes(result.gemini)

        conv_csv_path = f"{output_prefix}_gemini_conversations.csv"
        meta_csv_path = f"{output_prefix}_gemini_metadata.csv"
        messages_df.to_csv(conv_csv_path, index=False)
        metadata_df.to_csv(meta_csv_path, index=False)
        logger.info(
            f"Gemini messages ({len(messages_df)} from {len(metadata_df)} conversations) -> "
            f"{conv_csv_path} / {meta_csv_path}"
        )
        written["gemini_conversations_csv"] = conv_csv_path
        written["gemini_metadata_csv"] = meta_csv_path
    else:
        logger.info("No Gemini conversation turns to write")

    if result.ai_mode:
        # Full turn structure, kept for archival purposes.
        ai_mode_turns_json_path = f"{output_prefix}_ai-mode-turns.json"
        with open(ai_mode_turns_json_path, "w", encoding="utf-8") as fh:
            json.dump([c.to_dict() for c in result.ai_mode], fh, ensure_ascii=False, indent=2)
        written["ai_mode_turns_json"] = ai_mode_turns_json_path

        # Same harmonized schema as Gemini messages -- each prompt or
        # response is its own row, role "model" mapped to "assistant".
        ai_mode_messages_df, ai_mode_metadata_df = gemini_conversations_to_dataframes(result.ai_mode)

        ai_mode_conv_csv_path = f"{output_prefix}_ai_mode_conversations.csv"
        ai_mode_meta_csv_path = f"{output_prefix}_ai_mode_metadata.csv"
        ai_mode_messages_df.to_csv(ai_mode_conv_csv_path, index=False)
        ai_mode_metadata_df.to_csv(ai_mode_meta_csv_path, index=False)
        logger.info(
            f"AI Mode messages ({len(ai_mode_messages_df)} from {len(ai_mode_metadata_df)} conversations) -> "
            f"{ai_mode_conv_csv_path} / {ai_mode_meta_csv_path}"
        )
        written["ai_mode_conversations_csv"] = ai_mode_conv_csv_path
        written["ai_mode_metadata_csv"] = ai_mode_meta_csv_path
    else:
        logger.info("No AI Mode conversation turns to write")

    return written



def _parse_all_with_retry(
    zip_path: str,
    verbose: bool = False,
    max_attempts: int = 6,
    initial_retry_delay_seconds: float = 5.0,
    max_retry_delay_seconds: float = 60.0,
    logger: logging.Logger | None = None,
) -> ParseResult:
    """
    Robust wrapper around parse_all() for zips living on a network mount
    (e.g. an SMB/NFS share).

    Two things go wrong with plain zipfile.ZipFile(zip_path) on a flaky
    network mount:

    1. zipfile does many small seeks (central directory is at the end of
       the file, then each member is read separately) -- each one is a
       network round-trip, and each is a chance for the mount to hiccup.
    2. When it does hiccup, the OSError can surface anywhere -- on close()
       after every read already succeeded, or even on the very first
       open() if the mount is briefly unresponsive (both observed as
       "OSError: [Errno 89] Operation canceled" on macOS SMB mounts).

    This copies the zip to a local temp file first (one bulk sequential
    read instead of many scattered network seeks) and parses that local
    copy instead, retrying the copy+parse with exponential backoff
    (initial_retry_delay_seconds, doubling each time, capped at
    max_retry_delay_seconds) if a transient OSError still occurs. A brief
    failure clears on the next attempt; a mount that's actually down for a
    while needs the longer delays this gives it.

    If it's still failing after every attempt, that generally means either
    the mount was down for longer than the whole retry window, or the
    process itself got suspended mid-I/O -- on macOS, an unattended
    background process can have its I/O cancelled by App Nap. Consider
    running the batch job under `caffeinate -i` to prevent that, and
    re-running just the failed participant/timepoint afterward.

    FileNotFoundError is deliberately NOT retried: a missing path is a
    permanent condition (wrong path, deleted file, a broken symlink whose
    target moved) that retrying cannot fix -- unlike a transient mount
    hiccup, waiting and trying again just wastes minutes before failing
    with the exact same error, and logging it as a "network-mount hiccup"
    would be actively misleading about what's actually wrong.

    zipfile.BadZipFile (a corrupted/truncated/not-actually-a-zip file) is
    ALSO not retried, for the same reason -- but it needs its own explicit
    except clause rather than falling under the OSError handling above,
    since zipfile.BadZipFile is a plain Exception subclass, not an OSError
    subclass, so it would otherwise fall through this function uncaught
    entirely (no retry, but also no clear "giving up" message -- it would
    just propagate immediately with whatever raw zipfile error text it
    came with).
    """
    log_fn = logger.warning if logger else (lambda msg: print(f"WARNING: {msg}"))
    log_err = logger.error if logger else (lambda msg: print(f"ERROR: {msg}"))

    if not os.path.exists(zip_path):
        log_err(
            f"{zip_path!r} does not exist -- not retrying (a missing/incorrect path won't "
            f"resolve itself by waiting). Check that this is really the intended file; if "
            f"it's a symlink, check whether its target still exists."
        )
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", zip_path)

    last_exc: OSError | None = None
    delay = initial_retry_delay_seconds
    for attempt in range(1, max_attempts + 1):
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                local_path = os.path.join(tmp_dir, os.path.basename(zip_path))
                shutil.copyfile(zip_path, local_path)
                return parse_all(local_path, verbose=verbose, logger=logger)
        except FileNotFoundError as exc:
            # The path existed a moment ago (checked above) but vanished
            # mid-copy -- possible on a network mount, but still not
            # something retrying with a delay is likely to fix, and
            # definitely not a "hiccup" in the ECANCELED sense. Fail now
            # rather than spending the whole backoff window on it.
            log_err(
                f"{zip_path!r} existed moments ago but is now unreadable ({exc!r}) -- "
                f"not retrying. Check whether something else is moving/deleting files in "
                f"this directory during the batch run."
            )
            raise
        except zipfile.BadZipFile as exc:
            # The file copied successfully (so this isn't a network-mount
            # issue at all) but isn't a valid zip archive -- truncated,
            # corrupted, a partial/interrupted Takeout export, or something
            # else entirely saved with a .zip extension. Waiting and
            # retrying the copy won't change what's actually in the file.
            log_err(
                f"{zip_path!r} is not a valid zip file ({exc!r}) -- not retrying. This usually "
                f"means the export is truncated/corrupted (e.g. an interrupted download or "
                f"re-upload) rather than anything wrong with how it's being read. Re-exporting "
                f"or re-transferring this participant's Takeout data is the likely fix, not "
                f"rerunning this script."
            )
            raise
        except OSError as exc:
            last_exc = exc
            if attempt < max_attempts:
                log_fn(
                    f"Transient error reading {zip_path!r} (attempt {attempt}/{max_attempts}): "
                    f"{exc!r} -- likely a network-mount hiccup, retrying in {delay:.0f}s."
                )
                time.sleep(delay)
                delay = min(delay * 2, max_retry_delay_seconds)
            else:
                log_err(
                    f"Giving up on {zip_path!r} after {max_attempts} attempts: {exc!r}. "
                    f"If this keeps happening, check that the SMB mount is actually reachable "
                    f"right now, and consider running the batch job under `caffeinate -i` so "
                    f"macOS doesn't cancel I/O for an unattended/backgrounded process."
                )

    assert last_exc is not None
    raise last_exc


def process_google_takeout(
    zip_paths: str | list[str],
    overwrite_output: bool = False,
    verbose: bool = False,
    deidentify: bool = False,
) -> ParseResult | None:
    """
    Full Google Takeout processing pipeline for one participant/timepoint.

    Accepts either a single ZIP path or a list of ZIP paths belonging to the
    same participant/timepoint (e.g. multiple Takeout exports requested at
    different times, or a re-export). All inputs are parsed, then merged and
    re-sorted chronologically before being written out -- so the output is
    identical in shape whether one file or several were supplied.

    Output layout (relative to OUTPUT_BASE), e.g. for participant P001 at
    timepoint "baseline":
        P001/baseline/P001_baseline_gemini-activity.csv
        P001/baseline/P001_baseline_ai-mode.csv
        P001/baseline/P001_baseline_gemini_conversations.csv   -- same columns as other parsers' messages CSV
        P001/baseline/P001_baseline_gemini_metadata.csv        -- same columns as other parsers' metadata CSV
        P001/baseline/P001_baseline_gemini-turns.json          -- full turn structure, archival
        (plus the matching ai_mode_* / ai-mode-turns.json files)

    A timestamped log file is created at the start of each run inside that
    same directory, named:
        <id>_<timepoint>_google-takeout_<YYYYMMDD_HHMMSS>.log

    Steps:

    1. Set up logging (timestamped log file + console).
    2. Parse every ZIP in zip_paths via parse_all() (Gemini + AI Mode).
    3. Merge all per-file results together and re-sort chronologically.
    4. Optionally de-identify the merged result (see chatbot_pipeline.deidentify).
    5. Save output to CSV/JSON files.

    Participant ID and timepoint are inferred from the first ZIP path via
    _infer_participant_timepoint(); every path passed in is assumed to belong
    to the same participant/timepoint.

    Parameters:
        zip_paths (str | list[str]): Path(s) to Google Takeout ZIP file(s)
            for a single participant/timepoint.
        overwrite_output (bool): If False (default), skip processing when this
            participant/timepoint already finished successfully (its
            *_google-takeout_done.json marker exists).
        verbose (bool): Pass verbose=True through to each parse_all() call for
            detailed diagnostic logging when results look empty.
        deidentify (bool): If True, run the de-identification pass from
            chatbot_pipeline.deidentify before writing output.

    Returns:
        ParseResult | None: The merged, parsed result, or None if processing
            was skipped because output already existed.
    """
    if isinstance(zip_paths, str):
        zip_paths = [zip_paths]

    participant_id, timepoint = _infer_participant_timepoint(zip_paths[0])
    if participant_id is None:
        raise ValueError(
            f"Could not infer a participant id for {zip_paths[0]!r} -- it must sit inside a "
            f"participant folder under {INPUT_ROOT!r} that matches participants.folder_regex."
        )

    output_prefix = _output_prefix(participant_id, timepoint)
    output_directory = os.path.dirname(output_prefix)
    os.makedirs(output_directory, exist_ok=True)

    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = f'{output_prefix}_google-takeout_{run_timestamp}.log'
    log = _setup_logger(log_path)
    log.info("=== Google Takeout processing started ===")
    log.info(f"ZIP path(s):   {zip_paths}")
    log.info(f"Participant:   {participant_id}")
    log.info(f"Timepoint:     {timepoint}")
    log.info(f"Output prefix: {output_prefix}")
    log.info(f"Log file:      {log_path}")
    log.info(f"Options:       overwrite_output={overwrite_output}, verbose={verbose}, deidentify={deidentify}")

    if _already_processed(output_prefix) and not overwrite_output:
        log.info("Output already exists and overwrite is False. Skipping.")
        return None

    try:
        if len(zip_paths) > 1:
            log.info(f"Merging {len(zip_paths)} input files for this participant/timepoint.")

        # Each zip is parsed independently and failures are caught PER FILE
        # here, rather than letting one unreadable zip (e.g. a corrupted or
        # truncated export -- zipfile.BadZipFile, which _parse_all_with_retry
        # deliberately doesn't retry) take down this entire participant/
        # timepoint when OTHER zip(s) in the list are still perfectly readable.
        # Losing a participant's whole timepoint because one of several exports
        # is bad is a worse outcome than just proceeding with what's good.
        per_file_results = []
        failed_zips: list[tuple[str, Exception]] = []
        for zp in zip_paths:
            try:
                per_file_results.append(_parse_all_with_retry(zp, verbose=verbose, logger=log))
            except Exception as exc:
                log.error(f"Skipping unreadable zip {zp!r}: {type(exc).__name__}: {exc}")
                log.debug(traceback.format_exc())
                failed_zips.append((zp, exc))

        if not per_file_results:
            raise RuntimeError(
                f"All {len(zip_paths)} zip file(s) for {participant_id}/{timepoint} failed to "
                f"parse -- nothing to write. See the per-file error(s) logged above."
            )
        if failed_zips:
            log.warning(
                f"{len(failed_zips)}/{len(zip_paths)} zip file(s) for this participant/timepoint "
                f"could not be parsed and were skipped -- proceeding with the remaining "
                f"{len(per_file_results)} file(s). This participant/timepoint's output is now based "
                f"on PARTIAL data; re-exporting/re-transferring the failed file(s) and rerunning "
                f"is worth doing once convenient."
            )

        result = _merge_parse_results(per_file_results)

        if deidentify:
            # The participant's single entity map, shared with the other
            # chatbot parsers and kept OUT of the output folder.
            from chatbot_pipeline.config import entity_map_path as _entity_map_path
            if not (CONFIG.get('paths') or {}):
                raise ValueError(
                    "De-identification needs the pipeline config (for the entity map location) -- "
                    "pass cfg=... to run_google_takeout_pipeline() or set CONFIG."
                )
            entity_map_path = _entity_map_path(CONFIG, participant_id)
            log.info("De-identifying (loading spaCy model, this may take a moment) ...")
            result = _deidentify_result(result, entity_map_path, log)
            log.info(f"Entity map saved to {entity_map_path}")

        written = _write_parse_result_csvs(result, output_prefix, log)
        _write_done_marker(output_prefix, zip_paths, written)
        log.info("=== Processing complete ===")

    except Exception:
        log.exception("Processing failed — see traceback above for details.")
        raise

    return result


def extract_all_google_takeouts(
    root_dir: str,
    overwrite_output: bool = False,
    verbose: bool = False,
    deidentify: bool = False,
) -> None:
    """
    Recursively find all Google Takeout ZIP files under *root_dir*, group them
    by (participant_id, timepoint), process each group through the parsing
    pipeline (merging multiple files per group), and save results as
    CSV/JSON.

    Matches files against google_takeout.zip_glob from the config (default
    '*google*.zip'; case-insensitive fallback). ZIP files whose paths
    contain any of google_takeout.exclude_path_keywords (default 'demo',
    'test', 'pilot'; case-insensitive, matched anywhere in the path BELOW
    root_dir -- folder names above root_dir are ignored) are excluded to avoid processing non-participant data. An optional
    folders_to_ignore.txt in root_dir (one relative folder path per line)
    excludes more.

    A timestamped meta-log is written to the shared output directory
    summarising which participant/timepoint groups were processed successfully,
    which were skipped, and which failed.

    Parameters:
        root_dir (str): Root directory to search for Takeout ZIP files.
        overwrite_output (bool): If False (default), already-processed
            participant/timepoint groups are skipped.
        verbose (bool): Pass verbose=True through to each parse_all() call.
        deidentify (bool): If True, de-identify each participant's output
            before writing.
    """
    # Set up logging FIRST, before the (potentially slow) recursive glob scan,
    # so progress is visible immediately instead of appearing "frozen" while
    # a large/networked directory tree is being walked.
    gcfg = CONFIG.get('google_takeout') or {}
    zip_glob = gcfg.get('zip_glob', '*google*.zip')
    exclude_keywords = tuple(k.lower() for k in gcfg.get('exclude_path_keywords', ('demo', 'test', 'pilot')))

    os.makedirs(OUTPUT_BASE, exist_ok=True)
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    meta_log_path = os.path.join(OUTPUT_BASE, f'google_takeout_batch_{run_timestamp}.log')
    meta_log = _setup_logger(meta_log_path)

    meta_log.info("=== Google Takeout batch processing started ===")
    meta_log.info(f"Root directory:    {root_dir}")
    meta_log.info(f"Options:           overwrite_output={overwrite_output}, verbose={verbose}, deidentify={deidentify}")
    meta_log.info(f"Meta-log:          {meta_log_path}")
    meta_log.info(f"Scanning {root_dir} recursively for {zip_glob} ... "
                  f"(this can take a while on large or networked directory trees)")

    scan_start = datetime.now()
    zip_files = glob.glob(os.path.join(root_dir, '**', zip_glob), recursive=True)
    # Case-insensitive glob fallback (glob is case-sensitive on some filesystems).
    if not zip_files:
        zip_files = [
            p for p in glob.glob(os.path.join(root_dir, '**', '*.zip'), recursive=True)
            if fnmatch.fnmatch(os.path.basename(p).lower(), zip_glob.lower())
        ]
    meta_log.info(f"Scan complete in {(datetime.now() - scan_start).total_seconds():.1f}s: "
                  f"{len(zip_files)} candidate zip file(s) found before filtering.")

    # Read ignore paths (one per line, relative to root_dir).
    # Optional: if folders_to_ignore.txt doesn't exist, just skip this filter
    # instead of crashing (this file is opt-in, not required).
    ignore_file = os.path.join(root_dir, 'folders_to_ignore.txt')
    ignored_paths: list[tuple[str, ...]] = []
    if os.path.isfile(ignore_file):
        with open(ignore_file, 'r') as f:
            ignored_paths = [
                tuple(os.path.normpath(line.strip()).lower().split(os.sep))
                for line in f
                if line.strip() and not line.strip().startswith('#')
            ]
    else:
        meta_log.debug(f"No folders_to_ignore.txt found at {ignore_file}; not filtering any folders.")

    zip_files = [
        p for p in zip_files
        if (
            not any(kw in os.path.relpath(p, root_dir).lower() for kw in exclude_keywords)
            and not any(
                tuple(
                    os.path.relpath(p, root_dir).lower().split(os.sep)[:len(ignore_path)]
                ) == ignore_path
                for ignore_path in ignored_paths
            )
        )
]

    meta_log.info(f"Files found after filtering: {len(zip_files)}")

    if not zip_files:
        meta_log.info("No matching zip files found. Exiting.")
        return

    # Group input files by (participant_id, timepoint) so that multiple exports
    # for the same participant/timepoint get merged into one chronological
    # output instead of overwriting each other. A ZIP whose participant
    # folder doesn't match participants.folder_regex is skipped; one whose
    # path matches no configured timepoint is reported as FAILED (not
    # silently processed under a made-up label).
    groups: dict[tuple[str, str], list[str]] = {}
    unassigned: list[tuple[str, str]] = []
    for zip_path in zip_files:
        try:
            key = _infer_participant_timepoint(zip_path)
        except ValueError as exc:
            unassigned.append((zip_path, str(exc).strip()))
            continue
        if key[0] is None:
            meta_log.info(f"  IGNORED (not inside a participant folder matching "
                          f"participants.folder_regex): {zip_path}")
            continue
        groups.setdefault(key, []).append(zip_path)

    meta_log.info(
        f"\n--- File list ({len(zip_files)} file(s) across "
        f"{len(groups)} participant/timepoint group(s)) ---"
    )
    for (participant_id, timepoint), paths in groups.items():
        tag = f"{participant_id}/{timepoint}"
        if len(paths) > 1:
            meta_log.info(f"  QUEUED: {tag}  ({len(paths)} input files, will be merged)")
        else:
            meta_log.info(f"  QUEUED: {tag}")
        for p in paths:
            meta_log.info(f"    - {p}")

    results = {'success': [], 'skipped': [], 'failed': []}
    for zip_path, msg in unassigned:
        meta_log.error(f"  FAILED (no timepoint matched): {zip_path}")
        results['failed'].append((zip_path, 'ValueError', 'no configured timepoint pattern matched this path'))

    for (participant_id, timepoint), paths in groups.items():
        tag = f"{participant_id}/{timepoint}"
        meta_log.info(f"\nProcessing: {tag}  ({len(paths)} input file(s))")

        prefix = _output_prefix(participant_id, timepoint)

        try:
            if _already_processed(prefix) and not overwrite_output:
                meta_log.info(f"  SKIPPED: {tag}")
                meta_log.info(f"           Output already exists under: {os.path.dirname(prefix)}")
                results['skipped'].append(tag)
            else:
                process_google_takeout(
                    zip_paths=paths,
                    overwrite_output=overwrite_output,
                    verbose=verbose,
                    deidentify=deidentify,
                )
                meta_log.info(f"  SUCCESS: {tag}")
                results['success'].append(tag)

        except Exception as e:
            error_type = type(e).__name__
            meta_log.error(f"  FAILED:  {tag}")
            meta_log.error(f"           {error_type}: {e}")
            meta_log.debug(traceback.format_exc())
            results['failed'].append((tag, error_type, str(e)))

    total = len(results['success']) + len(results['skipped']) + len(results['failed'])
    meta_log.info("\n=== Batch processing complete ===")
    meta_log.info(f"  Total:     {total}")
    meta_log.info(f"  Succeeded: {len(results['success'])}")
    meta_log.info(f"  Skipped:   {len(results['skipped'])}  (output already existed)")
    meta_log.info(f"  Failed:    {len(results['failed'])}")

    if results['success']:
        meta_log.info("\n  Successful participant/timepoint groups:")
        for tag in results['success']:
            meta_log.info(f"    - {tag}")

    if results['skipped']:
        meta_log.info("\n  Skipped participant/timepoint groups:")
        for tag in results['skipped']:
            meta_log.info(f"    - {tag}")

    if results['failed']:
        meta_log.info("\n  Failed participant/timepoint groups:")
        for tag, error_type, error_msg in results['failed']:
            meta_log.info(f"    - {tag}")
            meta_log.info(f"      {error_type}: {error_msg}")

    meta_log.info(f"\nMeta-log saved to: {meta_log_path}")


def run_google_takeout_pipeline(
    root_dir: str,
    output_base: str,
    cfg: dict | None = None,
    overwrite_output: bool = False,
    verbose: bool = False,
    deidentify: bool = False,
) -> None:
    """
    Convenience entry point for calling the batch pipeline from another
    Python script (no CLI involved).

    This just sets the module-level OUTPUT_BASE / INPUT_ROOT / CONFIG
    (which process_google_takeout and extract_all_google_takeouts rely on)
    and then runs extract_all_google_takeouts().

    Example
    -------
        from chatbot_pipeline.config import load_config
        from chatbot_pipeline.google_takeout import run_google_takeout_pipeline

        run_google_takeout_pipeline(
            root_dir="/path/to/google_takeout_input",
            output_base="/path/to/google_output",
            cfg=load_config("config.yaml"),
            overwrite_output=False,
            verbose=True,
            deidentify=True,
        )

    Parameters:
        root_dir (str): Root directory to recursively search for Takeout
            ZIP files (one subfolder per participant).
        output_base (str): Directory where per-participant/timepoint output
            subfolders and the batch meta-log will be written.
        cfg (dict): Loaded pipeline config (chatbot_pipeline.config.load_config);
            supplies timepoints, participants.folder_regex and the
            google_takeout options. None = no timepoints, every folder is a
            participant, default google_takeout options.
        overwrite_output (bool): If False (default), already-processed
            participant/timepoint groups are skipped.
        verbose (bool): Pass verbose=True through to each parse_all() call.
        deidentify (bool): If True, de-identify each participant's output
            before writing.
    """
    global OUTPUT_BASE, INPUT_ROOT, CONFIG
    OUTPUT_BASE = output_base
    INPUT_ROOT = root_dir
    CONFIG = cfg or {}
    extract_all_google_takeouts(
        root_dir=root_dir,
        overwrite_output=overwrite_output,
        verbose=verbose,
        deidentify=deidentify,
    )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def filter_by_source(entries: list[SearchEntry], source: str) -> list[SearchEntry]:
    return [e for e in entries if e.source == source]


def filter_by_date_range(
    entries: list[SearchEntry],
    start: datetime,
    end: datetime,
) -> list[SearchEntry]:
    result = []
    for e in entries:
        if e.timestamp is None:
            continue
        ts = e.timestamp
        if ts.tzinfo is None and start.tzinfo is not None:
            ts = ts.replace(tzinfo=timezone.utc)
        if start <= ts <= end:
            result.append(e)
    return result


def gemini_search(
    conversations: list[GeminiConversation],
    keyword: str,
    *,
    case_sensitive: bool = False,
) -> list[GeminiConversation]:
    needle = keyword if case_sensitive else keyword.lower()
    def _matches(c: GeminiConversation) -> bool:
        return any(
            needle in (t.text if case_sensitive else t.text.lower())
            for t in c.turns
        )
    return [c for c in conversations if _matches(c)]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Single-ZIP inspection tool (no config needed). For batch processing,
    # use scripts/01d_parse_google_takeout.py instead.
    #   python -m chatbot_pipeline.google_takeout <takeout.zip> [output_prefix] [-v] [-d]

    args = sys.argv[1:]
    verbose     = "--verbose"     in args or "-v" in args
    deidentify  = "--deidentify"  in args or "-d" in args
    args = [a for a in args if a not in ("--verbose", "-v", "--deidentify", "-d")]

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    if not args:
        print("Usage: python -m chatbot_pipeline.google_takeout <takeout.zip> [output_prefix] [-v] [-d]")
        print("  -v / --verbose      show detailed file inventory and parse stats")
        print("  -d / --deidentify   replace PII with stable labels before output "
              "(uses chatbot_pipeline.deidentify defaults)")
        print()
        print("Output files written when output_prefix is given:")
        print("  <prefix>_gemini-activity.csv        Gemini activity log (prompt titles)")
        print("  <prefix>_ai-mode.csv                AI Mode ('Modo IA') activity log")
        print("  <prefix>_gemini_conversations.csv   Full Gemini conversation messages")
        print("                                       (same schema as the other chatbot parsers)")
        print("  <prefix>_gemini_metadata.csv        One row per Gemini conversation")
        print("  <prefix>_gemini-turns.json          Full Gemini conversation turns (archival)")
        print("  <prefix>_ai_mode_conversations.csv  AI Mode query+response messages")
        print("  <prefix>_ai_mode_metadata.csv       One row per AI Mode exchange")
        print("  <prefix>_ai-mode-turns.json         Full AI Mode turns (archival)")
        sys.exit(1)

    zip_path = args[0]
    out_prefix = args[1] if len(args) > 1 else None

    print(f"Parsing {zip_path} ...")
    result = _parse_all_with_retry(zip_path, verbose=verbose)
    result = ParseResult(
        searches=result.searches,
        gemini=deduplicate_gemini_conversations(result.gemini),
        ai_mode=deduplicate_gemini_conversations(result.ai_mode),
    )

    if deidentify:
        try:
            entity_map_path = "entity_map.json"
            print("De-identifying (loading spaCy model, this may take a moment) ...")
            result = _deidentify_result(result, entity_map_path, log)
            print(f"Entity map saved to {entity_map_path} -- it contains the ORIGINAL "
                  f"identifiers; keep it private.")
        except ImportError as e:
            print(f"WARNING: de-identification skipped — {e}", file=sys.stderr)

    # --- summary ---
    gemini_a  = sum(1 for e in result.searches if e.source == "gemini_activity")
    gemini_aa = sum(1 for e in result.searches if e.source == "gemini_apps_activity")
    ai_mode_n = sum(1 for e in result.searches if e.source == "ai_mode")

    print(f"Gemini activity log : {gemini_a + gemini_aa} entries  "
          f"({gemini_a} from My Activity/Gemini, {gemini_aa} from My Activity/Gemini Apps)")
    print(f"AI Mode activity log : {ai_mode_n} entries")

    if result.gemini:
        total_turns = sum(len(c.turns) for c in result.gemini)
        user_turns  = sum(len(c.user_turns) for c in result.gemini)
        print(f"Gemini conversations: {len(result.gemini)}  "
              f"({total_turns} turns, {user_turns} user messages)")
    else:
        print("Gemini conversations: none found")
    print(f"AI Mode exchanges: {len(result.ai_mode)}")

    if not result.searches and not result.gemini and not result.ai_mode:
        print("\nNothing found. Re-run with -v to see full ZIP inventory and parse details.")

    if out_prefix:
        print()
        written = _write_parse_result_csvs(result, out_prefix, log)
        if not written:
            print("Nothing to write.")
