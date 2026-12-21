"""
Step 2: merge every platform's de-identified conversation CSVs into ONE
chronologically sorted file per participant.

Reads:
  <paths.deidentified_output_dir>/<participant>/<participant>_<timepoint>_<platform>_conversations_deidentified.csv
      (platform = gpt | claude | copilot; written by steps 1a-1c)
  <paths.google_output_dir>/<participant>/<timepoint>/<participant>_<timepoint>_gemini_conversations.csv
  <paths.google_output_dir>/<participant>/<timepoint>/<participant>_<timepoint>_ai_mode_conversations.csv
      (written by step 1d; AI Mode only if merge.include_ai_mode is true)

Writes:
  <paths.deidentified_output_dir>/<participant>/<participant>_merged.csv
  with added columns: timepoint, platform, source_file,
  order_timestamp_unix, used_fallback_timestamp, order_timestamp_utc_iso.

Usage:
    python scripts/02_merge_participant_logs.py [--config config.yaml]
"""

import argparse
import os
import re
import sys
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline.config import (  # noqa: E402
    add_config_arg, load_config, require_path, timepoint_labels, timepoint_rank,
)


def build_filename_regexes(cfg):
    """
    Filename patterns for every platform's conversation CSV, built from the
    timepoint labels in the config (so they always agree with what steps
    1a-1d wrote).
    """
    labels = "|".join(re.escape(l) for l in sorted(timepoint_labels(cfg), key=len, reverse=True))
    filename_re = re.compile(
        rf'^(?P<participant_id>.+?)_(?P<timepoint>{labels})'
        r'_(?P<platform>gpt|claude|copilot)_conversations_deidentified\.csv$'
    )
    gemini_filename_re = re.compile(
        rf'^(?P<participant_id>.+?)_(?P<timepoint>{labels})_gemini_conversations\.csv$'
    )
    ai_mode_filename_re = re.compile(
        rf'^(?P<participant_id>.+?)_(?P<timepoint>{labels})_ai_mode_conversations\.csv$'
    )
    return filename_re, gemini_filename_re, ai_mode_filename_re


# Platforms whose message_id (and, for Copilot and Gemini/AI Mode HTML,
# conversation_id) is a random code assigned at parse time rather than
# derived from the source data -- NOT stable across independent exports of
# the same conversation, so id-based dedup would never catch a genuine
# cross-export duplicate. These are deduplicated by content identity
# instead: conversation title + role + message text + timestamp.
#   gemini / ai_mode: the resolved UTC timestamp (the local unix timestamp
#     can be ambiguous/tz-dependent on its own -- see the HTML timestamp
#     notes in chatbot_pipeline/google_takeout.py). Rows with no resolvable
#     timezone match on content alone.
#   copilot: the export's own timestamp (identical across exports).
CONTENT_DEDUP_COLUMNS = {
    'gemini':  ['conversation_title', 'role', 'content', 'timestamp_utc'],
    'ai_mode': ['conversation_title', 'role', 'content', 'timestamp_utc'],
    'copilot': ['conversation_title', 'role', 'content', 'timestamp_unix'],
}


def find_conversation_files(participant_dir, filename_re):
    """GPT/Claude/Copilot files, from the deidentified_output_dir.
    Returns [] if participant_dir doesn't exist -- true for a participant who
    only has Google Gemini/AI Mode data and never had a GPT/Claude/Copilot
    export, so no subfolder was ever created for them under
    deidentified_output_dir until this script creates one (see main())."""
    if not os.path.isdir(participant_dir):
        return []
    matches = []
    for fname in sorted(os.listdir(participant_dir)):
        m = filename_re.match(fname)
        if m:
            matches.append((os.path.join(participant_dir, fname), m.group('timepoint'), m.group('platform')))
    return matches


def find_google_output_conversation_files(google_output_dir, participant_id, filename_re, platform):
    """
    Files from the dedicated Google Takeout output folder (a different
    directory tree: <google_output_dir>/<participant>/<timepoint>/ -- see
    chatbot_pipeline/google_takeout.py). Used for both Gemini and AI Mode
    conversation CSVs. Returns the same (filepath, timepoint, platform) shape as
    find_conversation_files() so all of them can be merged into one list.
    """
    matches = []
    participant_google_dir = os.path.join(google_output_dir, participant_id)
    if not os.path.isdir(participant_google_dir):
        return matches

    for timepoint_dir in sorted(os.listdir(participant_google_dir)):
        timepoint_path = os.path.join(participant_google_dir, timepoint_dir)
        if not os.path.isdir(timepoint_path):
            continue
        for fname in sorted(os.listdir(timepoint_path)):
            m = filename_re.match(fname)
            if not m or m.group('participant_id') != participant_id:
                continue
            matches.append((os.path.join(timepoint_path, fname), m.group('timepoint'), platform))
    return matches


def find_all_files_for_participant(participant_dir, google_output_dir, participant_id, regexes,
                                   include_ai_mode=True):
    """
    Every conversation CSV available for one participant, across both
    output trees (GPT/Claude/Copilot + Gemini/AI Mode). Used both by
    main() (to decide whether a folder is even worth creating for this
    participant) and by merge_participant() (to actually load and merge
    them) so the two never disagree about what counts as "this participant
    has data."
    """
    filename_re, gemini_filename_re, ai_mode_filename_re = regexes
    files = find_conversation_files(participant_dir, filename_re)
    if google_output_dir:
        files += find_google_output_conversation_files(google_output_dir, participant_id, gemini_filename_re, 'gemini')
        if include_ai_mode:
            files += find_google_output_conversation_files(google_output_dir, participant_id, ai_mode_filename_re, 'ai_mode')
    return files


def merge_participant(participant_id, participant_dir, google_output_dir, regexes, overwrite=True,
                       include_ai_mode=True, rank=None):
    out_path = os.path.join(participant_dir, f"{participant_id}_merged.csv")

    files = find_all_files_for_participant(participant_dir, google_output_dir, participant_id, regexes,
                                           include_ai_mode)
    if not files:
        print(f"  No conversation CSVs found for {participant_id}, skipping.")
        return

    # Without overwrite, skip only if the merged file is newer than every
    # input -- so newly parsed exports still get merged in.
    if not overwrite and os.path.exists(out_path):
        newest_input = max(os.path.getmtime(f) for f, _, _ in files)
        if os.path.getmtime(out_path) >= newest_input:
            print(f"  Skipping {participant_id} — merged file is up to date.")
            return
        print(f"  {participant_id}: inputs changed since the last merge -- re-merging.")

    # Read files in CHRONOLOGICAL timepoint order (config: timepoint_order),
    # so when a later export repeats a message from an earlier one, the
    # dedup below (keep='first') keeps the copy from the EARLIEST export the
    # message appeared in.
    rank = rank or {}
    files = sorted(files, key=lambda f: (rank.get(f[1], len(rank)), f[2], os.path.basename(f[0])))

    frames = []
    for filepath, timepoint, platform in files:
        df = pd.read_csv(filepath)
        if df.empty:
            print(f"    {os.path.basename(filepath)} is empty, skipping.")
            continue
        df['timepoint'] = timepoint
        df['platform'] = platform
        df['source_file'] = os.path.basename(filepath)
        frames.append(df)
        print(f"    Loaded {len(df)} rows from {os.path.basename(filepath)}")

    if not frames:
        print(f"  All conversation files empty for {participant_id}, skipping.")
        return

    merged = pd.concat(frames, ignore_index=True)

    # conversation_created_unix is only a fallback for ordering -- add it
    # empty if no input has it, rather than failing.
    if 'conversation_created_unix' not in merged.columns:
        merged['conversation_created_unix'] = float('nan')

    required_cols = {'timestamp_unix', 'role', 'content'}
    missing = required_cols - set(merged.columns)
    if missing:
        raise ValueError(
            f"Cannot dedupe/sort {participant_id}: missing expected columns {missing}. "
            f"Found columns: {list(merged.columns)}"
        )

    # --- ordering timestamp: message timestamp, falling back to conversation
    # creation time when the message-level timestamp is missing ---
    merged['order_timestamp_unix'] = merged['timestamp_unix']
    fallback_mask = merged['order_timestamp_unix'].isna()
    merged.loc[fallback_mask, 'order_timestamp_unix'] = merged.loc[fallback_mask, 'conversation_created_unix']
    merged['used_fallback_timestamp'] = fallback_mask
    n_fallback = int(fallback_mask.sum())
    if n_fallback:
        print(f"    {n_fallback} rows missing timestamp_unix — fell back to conversation_created_unix")

    still_missing = merged['order_timestamp_unix'].isna().sum()
    if still_missing:
        print(f"    WARNING: {still_missing} rows have neither timestamp_unix nor "
              f"conversation_created_unix — these will sort to the bottom")

    # explicit UTC ISO 8601 string, so downstream readers don't have to guess
    # what local timezone produced the existing *_datetime columns
    def to_utc_iso(ts):
        if pd.isna(ts):
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()

    merged['order_timestamp_utc_iso'] = merged['order_timestamp_unix'].apply(to_utc_iso)

    # --- dedup, done separately per platform (identity/columns aren't
    # comparable across platforms) ---
    required_id_cols = {'conversation_id', 'message_id'}
    missing_id_cols = required_id_cols - set(merged.columns)
    if missing_id_cols:
        raise ValueError(f"Cannot dedupe by id: missing columns {missing_id_cols}")

    deduped_frames = []
    for platform, group in merged.groupby('platform', sort=False):
        before = len(group)
        if platform in CONTENT_DEDUP_COLUMNS:
            # ids aren't stable across exports for these platforms -- see
            # CONTENT_DEDUP_COLUMNS above.
            dedup_cols = [c for c in CONTENT_DEDUP_COLUMNS[platform] if c in group.columns]
            group = group.drop_duplicates(subset=dedup_cols, keep='first')
            dedup_desc = f"by {', '.join(dedup_cols)}"
        else:
            group = group.drop_duplicates(subset=['conversation_id', 'message_id'], keep='first')
            dedup_desc = "by conversation_id + message_id"
        removed = before - len(group)
        if removed:
            print(f"    Deduplicated {removed} duplicate messages for platform '{platform}' ({dedup_desc})")
        deduped_frames.append(group)
    merged = pd.concat(deduped_frames, ignore_index=True)

    # --- sort oldest first; rows with no usable timestamp go to the bottom.
    # Ties (identical order_timestamp_unix -- seen in practice with Copilot,
    # whose exported Time resolution is coarse enough that a fast response
    # can land on the same second as the prompt that triggered it) are
    # broken by conversational role, so a user prompt always sorts before
    # the reply to it rather than depending on incidental file-read order.
    # pandas' default sort is NOT guaranteed stable, so without this a tied
    # pair could come out in either order, non-deterministically. ---
    ROLE_SORT_PRIORITY = {'system': 0, 'user': 1, 'tool': 2, 'assistant': 3}
    DEFAULT_ROLE_PRIORITY = 4  # any other/unrecognized role sorts after the known ones

    merged['_role_priority'] = merged['role'].map(ROLE_SORT_PRIORITY).fillna(DEFAULT_ROLE_PRIORITY)
    merged['_has_ts'] = merged['order_timestamp_unix'].notna()
    merged = merged.sort_values(
        by=['_has_ts', 'order_timestamp_unix', '_role_priority'],
        ascending=[False, True, True],
        kind='mergesort',  # stable, so any remaining ties keep read order deterministically
    ).drop(columns=['_has_ts', '_role_priority'])

    merged.to_csv(out_path, index=False)
    print(f"  -> Merged {len(merged)} rows ({len(files)} files) -> {out_path}")


def find_all_participant_ids(deidentified_output_dir, google_output_dir):
    """
    Union of participant ids found under EITHER output tree. A participant
    with only Google Gemini/AI Mode data (no GPT/Claude/Copilot export) has
    a folder under google_output_dir but none yet under
    deidentified_output_dir -- without this, main() would only ever look at
    deidentified_output_dir and silently never process that participant at
    all, since merge_participant() was never even called for them.
    """
    ids = set()
    if os.path.isdir(deidentified_output_dir):
        ids.update(
            d for d in os.listdir(deidentified_output_dir)
            if os.path.isdir(os.path.join(deidentified_output_dir, d))
        )
    if google_output_dir and os.path.isdir(google_output_dir):
        ids.update(
            d for d in os.listdir(google_output_dir)
            if os.path.isdir(os.path.join(google_output_dir, d))
        )
    return sorted(ids)


def main():
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    cfg = load_config(args.config)

    deidentified_output_dir = require_path(cfg, 'deidentified_output_dir')
    # Google output is optional: leave paths.google_output_dir unset/null if
    # you have no Google Takeout data.
    google_output_dir = (cfg['paths'].get('google_output_dir') or '')
    if google_output_dir.startswith('/path/to/'):
        google_output_dir = ''
    google_output_dir = os.path.expanduser(google_output_dir)

    overwrite = bool(cfg['merge'].get('overwrite', False))
    # Set include_ai_mode to false to exclude Google Search's "AI Mode"
    # conversations from the merge entirely. Gemini is always included --
    # this only toggles AI Mode.
    include_ai_mode = bool(cfg['merge'].get('include_ai_mode', False))
    regexes = build_filename_regexes(cfg)
    rank = timepoint_rank(cfg)
    failed = []

    participant_ids = find_all_participant_ids(deidentified_output_dir, google_output_dir)

    for participant_id in participant_ids:
        print(f'Merging {participant_id}')
        participant_dir = os.path.join(deidentified_output_dir, participant_id)

        # Check for actual data BEFORE creating anything. A participant can
        # show up in find_all_participant_ids() just because a folder
        # exists for them somewhere (e.g. an empty/near-empty
        # google_output_dir/<id>/ with no matching gemini/ai_mode filenames
        # inside, or ai_mode data only when include_ai_mode=False) without
        # actually having any usable conversation CSV -- don't create an
        # empty folder for that participant.
        files = find_all_files_for_participant(participant_dir, google_output_dir, participant_id, regexes,
                                               include_ai_mode)
        if not files:
            print(f"  No conversation CSVs found for {participant_id} (across either output tree), "
                  f"skipping -- no folder created.")
            continue

        if not os.path.isdir(participant_dir):
            # Google-only participant -- no GPT/Claude/Copilot folder exists
            # for them yet. The merged output always lives under
            # deidentified_output_dir (that's the single expected home for
            # <id>_merged.csv downstream, e.g. 03_translate_batch.py's
            # --data-root), so create it now that we know there's actually
            # something to merge.
            print(f"    No folder yet for {participant_id} under deidentified_output_dir "
                  f"(Google-only participant) -- creating {participant_dir}")
            os.makedirs(participant_dir, exist_ok=True)

        # One participant's bad input shouldn't stop everyone after them.
        try:
            merge_participant(participant_id, participant_dir, google_output_dir, regexes, overwrite=overwrite,
                              include_ai_mode=include_ai_mode, rank=rank)
        except Exception as exc:
            print(f"  FAILED {participant_id}: {type(exc).__name__}: {exc}")
            failed.append((participant_id, exc))

    if failed:
        print(f"\n{len(failed)} participant(s) failed to merge:")
        for pid, exc in failed:
            print(f"  - {pid}: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == '__main__':
    main()
