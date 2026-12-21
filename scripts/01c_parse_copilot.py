"""
Step 1c: parse Microsoft Copilot CSV exports.

Input:  <paths.chatbot_input_dir>/<participant>/  containing Copilot export
        CSV files (columns: Conversation, Time, Author, Message). Only .csv
        files with "copilot" in the file name are picked up (this script's
        own *_copilot_conversations.csv / *_copilot_metadata.csv outputs,
        which are written to the same folder, are ignored). The timepoint
        label is detected from each file NAME using the 'timepoints' section
        of the config.

Output (per participant x timepoint):
  RAW (identifiable -- written next to the input, never share):
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_copilot_conversations.csv
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_copilot_metadata.csv
  DE-IDENTIFIED:
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_copilot_conversations_deidentified.csv
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_copilot_metadata_deidentified.csv
  ENTITY MAP (re-identification key -- never share), shared by all parsers:
    <entity_map_dir or chatbot_input_dir>/<participant>/entity_map.json

Copilot exports identify a conversation only by its TITLE (the
"Conversation" column). The title goes in conversation_title (de-identified);
conversation_id is a random id generated per conversation (kept stable across
exports via a private lookup, <entity map folder>/copilot_conversation_ids.json),
so the raw title never appears un-redacted. Two different conversations that share a title
cannot be told apart and are treated as one.

Usage:
    python scripts/01c_parse_copilot.py [--config config.yaml]
"""

import argparse
import json
import os
import csv
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline.config import (  # noqa: E402
    add_config_arg, configure_deidentification, detect_timepoint, entity_map_path,
    list_participant_dirs, load_config, require_path,
)
from chatbot_pipeline.deidentify import deidentify_dataframe  # noqa: E402


ROLE_MAP = {
    'human': 'user',
    'ai': 'assistant',
}


def load_conversations_from_csv(csv_file_path):
    """Load a single Copilot export CSV (Conversation, Time, Author, Message)."""
    print(f"  Loading from CSV: {csv_file_path}")
    df = pd.read_csv(csv_file_path, dtype=str, keep_default_na=False)

    expected_cols = {'Conversation', 'Time', 'Author', 'Message'}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_file_path} is missing expected column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    return df


def load_conversation_ids(path):
    if path and os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_conversation_ids(path, ids):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(ids, f, indent=2, ensure_ascii=False)


def parse_copilot_data_to_csv(raw_df, csv_file_path, metadata_csv_path, conversation_ids=None):
    """Parse a raw Copilot dataframe and write messages + metadata CSVs.

    conversation_ids: {conversation title: generated id}, updated in place.
    Pass the same dict (persisted privately next to the entity map) for every
    export of a participant so a conversation keeps one id across exports."""
    messages = []

    # Parse timestamps once up front
    raw_df = raw_df.copy()
    raw_df['_parsed_time'] = pd.to_datetime(raw_df['Time'], errors='coerce')

    # Preserve original row order as a tiebreaker within a conversation,
    # in case two messages share an identical timestamp.
    raw_df['_orig_order'] = range(len(raw_df))

    # The export's "Conversation" value is the conversation's TITLE, which
    # can contain identifying text -- so it's only used as the (to be
    # de-identified) title, and each conversation gets a random id instead.
    if conversation_ids is None:
        conversation_ids = {}
    for title in raw_df['Conversation'].unique():
        conversation_ids.setdefault(title, uuid.uuid4().hex[:12])

    for conversation_title, convo_df in raw_df.groupby('Conversation', sort=False):
        convo_df = convo_df.sort_values(['_parsed_time', '_orig_order'])
        conversation_id = conversation_ids[conversation_title]
        convo_times = convo_df['_parsed_time'].dropna()
        convo_created = convo_times.min() if not convo_times.empty else None

        for _, row in convo_df.iterrows():
            role = ROLE_MAP.get(str(row['Author']).strip().lower(), row['Author'])
            content = row['Message'] if row['Message'] is not None else ""
            ts = row['_parsed_time']

            if not str(content).strip():
                continue

            messages.append({
                'conversation_id': conversation_id,
                'conversation_title': conversation_title,
                'message_id': uuid.uuid4().hex[:12],
                'role': role,
                'content': content,
                'timestamp_unix': ts.timestamp() if pd.notna(ts) else None,
                'timestamp_datetime': ts.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(ts) else None,
                'conversation_created_unix': convo_created.timestamp() if convo_created is not None else None,
                'conversation_created_datetime': convo_created.strftime('%Y-%m-%d %H:%M:%S') if convo_created is not None else None,
            })

    # Build metadata: one row per conversation
    conversations_metadata = []
    for conversation_title, convo_df in raw_df.groupby('Conversation', sort=False):
        times = convo_df['_parsed_time'].dropna()
        create_time = times.min() if not times.empty else None
        update_time = times.max() if not times.empty else None
        authors = convo_df['Author'].str.strip().str.lower()

        conversations_metadata.append({
            'conversation_id': conversation_ids[conversation_title],
            'title': conversation_title,
            'create_time_unix': create_time.timestamp() if create_time is not None and pd.notna(create_time) else None,
            'create_time_datetime': create_time.strftime('%Y-%m-%d %H:%M:%S') if create_time is not None and pd.notna(create_time) else None,
            'update_time_unix': update_time.timestamp() if update_time is not None and pd.notna(update_time) else None,
            'update_time_datetime': update_time.strftime('%Y-%m-%d %H:%M:%S') if update_time is not None and pd.notna(update_time) else None,
            'message_count': len(convo_df),
            'num_human_messages': int((authors == 'human').sum()),
            'num_ai_messages': int((authors == 'ai').sum()),
        })

    # Write messages CSV
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            'conversation_id', 'conversation_title', 'message_id', 'role',
            'content', 'timestamp_unix', 'timestamp_datetime',
            'conversation_created_unix', 'conversation_created_datetime',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(messages)

    # Write metadata CSV
    with open(metadata_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        metadata_fieldnames = [
            'conversation_id', 'title', 'create_time_unix', 'create_time_datetime',
            'update_time_unix', 'update_time_datetime', 'message_count',
            'num_human_messages', 'num_ai_messages',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=metadata_fieldnames)
        writer.writeheader()
        writer.writerows(conversations_metadata)

    print(f"  -> {len(messages)} messages from {len(conversations_metadata)} conversations")
    print(f"  -> Messages:  {csv_file_path}")
    print(f"  -> Metadata:  {metadata_csv_path}")

    return pd.DataFrame(messages), pd.DataFrame(conversations_metadata)


def deduplicate_rows(df):
    """Drop exact-duplicate message rows (can happen if the same conversation
    appears across more than one export file for a visit)."""
    before = len(df)
    deduped = df.drop_duplicates(subset=['Conversation', 'Time', 'Author', 'Message'])
    if len(deduped) < before:
        print(f"  Deduplicated {before - len(deduped)} duplicate message rows")
    return deduped


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    cfg = load_config(args.config)
    configure_deidentification(cfg)

    ai_chatbot_data_path = require_path(cfg, 'chatbot_input_dir')
    deidentified_output_dir = require_path(cfg, 'deidentified_output_dir')
    Path(deidentified_output_dir).mkdir(parents=True, exist_ok=True)

    overwrite = bool((cfg['parsing'].get('copilot') or {}).get('overwrite', False))
    # This script's own raw outputs live in the same folder as the inputs
    # and also contain "copilot" -- never read them back in as input.
    own_output_re = re.compile(r'_copilot_(conversations|metadata)\.csv$', re.IGNORECASE)

    for participant_id, participant_dir in list_participant_dirs(ai_chatbot_data_path, cfg):
        print(f'Working on {participant_id}')
        participant_output_dir = os.path.join(deidentified_output_dir, participant_id)
        os.makedirs(participant_output_dir, exist_ok=True)

        # Shared with the other chatbot parsers for this participant, so the same person
        # gets the same PERSONn label across both chatbots' outputs.

        copilot_csv_files = sorted([
            os.path.join(participant_dir, f)
            for f in os.listdir(participant_dir)
            if 'copilot' in f.lower() and f.endswith('.csv') and not own_output_re.search(f)
        ])

        if not copilot_csv_files:
            continue

        # Group input files by timepoint label. detect_timepoint raises immediately
        # on any unrecognized filename so the script halts -- nothing is
        # silently skipped or mislabeled.
        timepoints = {}  # label -> [csv paths]
        for filepath in copilot_csv_files:
            label = detect_timepoint(os.path.basename(filepath), cfg)  # raises on bad filename
            timepoints.setdefault(label, []).append(filepath)

        # One entity map per participant, shared by every parser.
        participant_entity_map = entity_map_path(cfg, participant_id)
        # Private title -> id lookup kept next to the entity map (titles are
        # identifiable), so a conversation keeps the same id in every export.
        conversation_ids_path = os.path.join(os.path.dirname(participant_entity_map),
                                             "copilot_conversation_ids.json")
        conversation_ids = load_conversation_ids(conversation_ids_path)

        for timepoint, csv_paths in sorted(timepoints.items()):
            csv_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_copilot_conversations.csv")
            metadata_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_copilot_metadata.csv")

            deid_csv = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_copilot_conversations_deidentified.csv")
            deid_metadata = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_copilot_metadata_deidentified.csv")

            # Skip only when the FINAL (de-identified) outputs exist, so a run
            # that died after writing the raw CSVs is retried next time.
            if not overwrite and os.path.exists(deid_csv) and os.path.exists(deid_metadata):
                print(f"Skipping {participant_id} / {timepoint} — de-identified output already exists.")
                continue

            print(f"Processing {participant_id} / {timepoint}")

            raw_frames = [load_conversations_from_csv(p) for p in csv_paths]
            raw_df = pd.concat(raw_frames, ignore_index=True) if len(raw_frames) > 1 else raw_frames[0]

            if raw_df.empty:
                print("  No conversation data found, skipping.")
                continue

            raw_df = deduplicate_rows(raw_df)

            messages_df, metadata_df = parse_copilot_data_to_csv(raw_df, csv_file, metadata_file,
                                                             conversation_ids=conversation_ids)
            save_conversation_ids(conversation_ids_path, conversation_ids)

            if messages_df.empty:
                print("  No non-empty messages found after parsing, skipping deidentification.")
                continue

            # Deidentify data
            print("Deidentifying...")
            messages_deid = deidentify_dataframe(
                messages_df,
                columns=["conversation_title", "content"],
                entity_map_path=participant_entity_map,
            )
            messages_deid["conversation_title"] = messages_deid.pop("conversation_title_deidentified")
            messages_deid["content"] = messages_deid.pop("content_deidentified")
            messages_deid = messages_deid.drop(
                columns=[c for c in messages_deid.columns if c.endswith("_deidentified")]
            )

            metadata_deid = deidentify_dataframe(
                metadata_df,
                columns="title",
                entity_map_path=participant_entity_map,
            )
            metadata_deid["title"] = metadata_deid.pop("title_deidentified")
            metadata_deid = metadata_deid.drop(
                columns=[c for c in metadata_deid.columns if c.endswith("_deidentified")]
            )

            print(f"Saving messages to: {os.path.abspath(deid_csv)}")
            print(f"Saving metadata to: {os.path.abspath(deid_metadata)}")

            messages_deid.to_csv(deid_csv, index=False)
            metadata_deid.to_csv(deid_metadata, index=False)


if __name__ == '__main__':
    main()
