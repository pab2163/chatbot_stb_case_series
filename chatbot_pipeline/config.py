"""
Shared configuration helpers for every pipeline script.

All site-specific settings (input/output paths, timepoint labels, participant
folder naming, de-identification thresholds, ...) live in ONE YAML file --
see config.example.yaml at the repo root. Copy it to config.yaml, edit it,
and every script picks it up (or pass --config /path/to/other.yaml).

This module provides:
  - load_config()            read + lightly validate the YAML file
  - detect_timepoint()       map a file name/path to a configured timepoint label
  - list_participant_dirs()  list participant folders (optionally regex-filtered)
  - participant_id_from_folder()  extract a participant id from a folder name
  - configure_deidentification()  push the YAML's deidentification settings
                                  into chatbot_pipeline.deidentify
  - entity_map_path()        the ONE private entity map per participant, shared
                             by every parser (so PERSON1 means the same person
                             across platforms and timepoints)
  - timepoint_rank()         chronological position of each timepoint label
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Optional

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config.yaml")

# Label used for every file when the config defines no timepoints at all
# (i.e. a single-collection study with no repeated exports).
SINGLE_TIMEPOINT_LABEL = "all"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def add_config_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG_PATH,
        help=f"Path to the pipeline YAML config (default: {DEFAULT_CONFIG_PATH}). "
             f"Start from config.example.yaml.",
    )
    return parser


def load_config(path: Optional[str] = None) -> dict:
    path = path or DEFAULT_CONFIG_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Copy config.example.yaml to config.yaml and fill in your paths, "
            f"or pass --config /path/to/your_config.yaml."
        )
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("paths", {})
    cfg.setdefault("timepoints", [])
    cfg.setdefault("participants", {})
    cfg.setdefault("deidentification", {})
    cfg.setdefault("parsing", {})
    cfg.setdefault("google_takeout", {})
    cfg.setdefault("merge", {})
    cfg.setdefault("translation", {})
    cfg["_config_path"] = os.path.abspath(path)
    return cfg


def require_path(cfg: dict, key: str) -> str:
    """Return cfg['paths'][key], failing loudly if it's missing or still a placeholder."""
    value = (cfg.get("paths") or {}).get(key)
    if not value or str(value).startswith("/path/to/"):
        raise ValueError(
            f"paths.{key} is not set in {cfg.get('_config_path', 'the config file')}. "
            f"Edit it to point at your own data location."
        )
    return os.path.expanduser(str(value))


# ---------------------------------------------------------------------------
# Timepoints
# ---------------------------------------------------------------------------

def timepoint_rank(cfg: dict) -> dict:
    """
    {label: position} in CHRONOLOGICAL order (earliest = 0), from
    cfg['timepoint_order'] if set, else the order of the 'timepoints' list.
    (The 'timepoints' list is ordered for pattern matching -- most specific
    first -- which isn't necessarily chronological, hence the separate
    setting.) Labels missing from timepoint_order sort after the listed ones.
    """
    order = cfg.get("timepoint_order") or timepoint_labels(cfg)
    rank = {label: i for i, label in enumerate(order)}
    for label in timepoint_labels(cfg):
        rank.setdefault(label, len(rank))
    return rank


def timepoint_labels(cfg: dict) -> list[str]:
    tps = cfg.get("timepoints") or []
    if not tps:
        return [SINGLE_TIMEPOINT_LABEL]
    return [tp["label"] for tp in tps]


def detect_timepoint(name: str, cfg: dict) -> str:
    """
    Return the configured timepoint label for a file name / relative path.

    cfg['timepoints'] is an ORDERED list of {label, patterns}. Each pattern is
    a case-insensitive regular expression searched for anywhere in `name`.
    The FIRST timepoint with a matching pattern wins -- so put more specific
    patterns first (e.g. '6month_followup' before a bare 'followup').

    If no timepoints are configured at all, every file gets the label
    SINGLE_TIMEPOINT_LABEL ("all").

    Raises ValueError loudly if timepoints ARE configured but none match --
    the file is NOT processed, rather than being silently skipped or
    mislabeled.
    """
    tps = cfg.get("timepoints") or []
    if not tps:
        return SINGLE_TIMEPOINT_LABEL

    for tp in tps:
        for pattern in tp.get("patterns") or []:
            if re.search(pattern, name, flags=re.IGNORECASE):
                return tp["label"]

    expected = " | ".join(
        f"{tp['label']} ({', '.join(tp.get('patterns') or [])})" for tp in tps
    )
    raise ValueError(
        f"\n{'='*70}"
        f"\nERROR: Could not detect a timepoint label in:\n  {name}"
        f"\nConfigured timepoints (label (patterns)): {expected}"
        f"\nFix the filename, or the 'timepoints' section of your config, and re-run."
        f"\nNo files were written for this entry."
        f"\n{'='*70}"
    )


# ---------------------------------------------------------------------------
# Participants
# ---------------------------------------------------------------------------

def participant_id_from_folder(folder_name: str, cfg: dict) -> Optional[str]:
    """
    Map a participant folder name to a participant id.

    participants.folder_regex (optional):
      - unset / null: every folder is a participant, id = folder name.
      - set: folders that don't match (re.match, i.e. anchored at the start)
        are skipped (returns None). If the regex has a capture group, the id
        is group 1 -- useful when folder names carry extra text, e.g.
        '^(\\d{4})' turns a folder named '1234_followup' into id '1234'.
        With no capture group, the id is the whole folder name.
    """
    pattern = (cfg.get("participants") or {}).get("folder_regex")
    if not pattern:
        return folder_name
    m = re.match(pattern, folder_name)
    if not m:
        return None
    return m.group(1) if m.groups() else folder_name


def list_participant_dirs(root: str, cfg: dict) -> list[tuple[str, str]]:
    """
    Return sorted (participant_id, folder_path) for every subfolder of `root`
    that participant_id_from_folder() accepts.
    """
    out = []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        if not os.path.isdir(full):
            continue
        pid = participant_id_from_folder(name, cfg)
        if pid is not None:
            out.append((pid, full))
    return out


# ---------------------------------------------------------------------------
# De-identification
# ---------------------------------------------------------------------------

def _is_within(path: str, parent: str) -> bool:
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return os.path.commonpath([path, parent]) == parent


def entity_map_path(cfg: dict, participant_id: str) -> str:
    """
    Path of the participant's entity map (the re-identification key: it
    holds every original name/email/... next to its label). One map per
    participant, shared by ALL parsers (ChatGPT, Claude, Copilot, Google
    Takeout) so labels are consistent across platforms and timepoints.

      paths.entity_map_dir set   -> <entity_map_dir>/<participant>/entity_map.json
      unset                      -> <chatbot_input_dir>/<participant>/entity_map.json

    Refuses (ValueError) a location inside either OUTPUT folder, so the key
    can't end up shared alongside the de-identified data.
    """
    paths = cfg.get("paths") or {}
    base = paths.get("entity_map_dir")
    if not base or str(base).startswith("/path/to/"):
        base = require_path(cfg, "chatbot_input_dir")
    path = os.path.join(os.path.expanduser(str(base)), participant_id, "entity_map.json")

    for out_key in ("deidentified_output_dir", "google_output_dir"):
        out = paths.get(out_key)
        if out and not str(out).startswith("/path/to/") and _is_within(path, os.path.expanduser(str(out))):
            raise ValueError(
                f"Entity map location {path} is inside paths.{out_key}. The entity map is a "
                f"re-identification key and must not be stored with the de-identified output -- "
                f"set paths.entity_map_dir to a private folder."
            )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def configure_deidentification(cfg: dict) -> None:
    """Push the YAML 'deidentification' section into chatbot_pipeline.deidentify."""
    from chatbot_pipeline import deidentify

    d = cfg.get("deidentification") or {}
    deidentify.configure(
        score_threshold=d.get("score_threshold"),
        entity_score_thresholds=d.get("entity_score_thresholds"),
        languages=d.get("languages"),
        entity_types=d.get("entity_types"),
        protected_terms=d.get("protected_terms"),
        extra_protected_terms=d.get("extra_protected_terms"),
    )
