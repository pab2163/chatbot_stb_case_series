"""
Step 1b: parse Claude (claude.ai) data exports.

Input:  <paths.chatbot_input_dir>/<participant>/  containing Claude export
        .zip files and/or loose conversations*.json files. Only files with
        "claude" in the file name are picked up. The timepoint label is
        detected from each file NAME using the 'timepoints' section of the
        config.

Output (per participant x timepoint):
  RAW (identifiable -- written next to the input, never share):
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_claude_conversations.csv
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_claude_metadata.csv
  DE-IDENTIFIED:
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_claude_conversations_deidentified.csv
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_claude_metadata_deidentified.csv
  ENTITY MAP (re-identification key -- never share), shared by all parsers:
    <entity_map_dir or chatbot_input_dir>/<participant>/entity_map.json

The de-identified metadata omits account_uuid; attachments_raw (which can
hold attachment file names and extracted file text) is de-identified.

Usage:
    python scripts/01b_parse_claude.py [--config config.yaml]
"""

import argparse
import json
import csv
import zipfile
import io
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline.config import (  # noqa: E402
    add_config_arg, configure_deidentification, detect_timepoint, entity_map_path,
    list_participant_dirs, load_config, require_path,
)
from chatbot_pipeline.deidentify import deidentify_dataframe  # noqa: E402

# Claude's export uses "human"/"assistant" -- mapped to this pipeline's
# harmonized role vocabulary (user/assistant), matching how the Copilot
# parser maps "Human"->"user" and the Gemini parser maps "model"->"assistant".
# Anything else observed gets passed through unchanged rather than dropped,
# so an unexpected sender value is visible in the output instead of silently
# vanishing.
ROLE_MAP = {
    'human': 'user',
    'assistant': 'assistant',
}


def _parse_claude_timestamp(ts):
    """
    Claude's export uses ISO 8601 strings with fractional seconds and a
    trailing 'Z' (e.g. "2026-09-08T19:05:48.091719Z") -- NOT a unix epoch
    number like ChatGPT's export. datetime.fromisoformat() only accepts a
    'Z' suffix directly on Python 3.11+; the explicit replace() below keeps
    this working on older 3.x too. Returns None (not a raised exception) for
    a missing/unparseable value, mirroring how the GPT parser treats a
    missing create_time.
    """
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace('Z', '+00:00'))
    except (ValueError, AttributeError):
        return None


def load_conversations_from_zip(zip_file_path):
    """Load and merge all conversations*.json files from a zip archive."""
    all_conversations = []
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        json_files = sorted([
            info for info in zip_ref.infolist()
            if 'conversations' in info.filename.lower() and info.filename.endswith('.json')
        ], key=lambda x: x.filename)

        if not json_files:
            print(f"  No conversations JSON files found in {zip_file_path}")
            return []

        for file_info in json_files:
            print(f"  Loading from zip: {file_info.filename}")
            with zip_ref.open(file_info) as json_file:
                data = json.load(io.TextIOWrapper(json_file, 'utf-8'))
                all_conversations.extend(data)

    return all_conversations


def load_conversations_from_json_files(json_files):
    """Load and merge all conversations from a list of .json file paths."""
    all_conversations = []
    for json_file_path in sorted(json_files):
        print(f"  Loading from JSON: {json_file_path}")
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            all_conversations.extend(data)
    return all_conversations


def parse_claude_data_to_csv(conversations, csv_file_path, metadata_csv_path):
    """Parse a list of conversation dicts (Claude's chat_messages format) and
    write to CSV files."""
    messages = []
    conversations_metadata = []

    for conversation in conversations:
        conversation_id = conversation.get('uuid', 'unknown')
        conversation_title = conversation.get('name') or 'Untitled'
        summary = conversation.get('summary') or None
        created_at = _parse_claude_timestamp(conversation.get('created_at'))
        updated_at = _parse_claude_timestamp(conversation.get('updated_at'))
        account_uuid = (conversation.get('account') or {}).get('uuid')

        chat_messages = conversation.get('chat_messages', [])
        n_human = 0
        n_assistant = 0

        for message in chat_messages:
            if not message:
                continue

            raw_sender = message.get('sender', 'unknown')
            role = ROLE_MAP.get(raw_sender, raw_sender)
            if role == 'user':
                n_human += 1
            elif role == 'assistant':
                n_assistant += 1

            message_created_at = _parse_claude_timestamp(message.get('created_at'))

            # Claude's top-level "text" field is already the flattened,
            # human-readable text of the message (matches the single
            # content block's own "text" in every example seen so far) --
            # used directly here rather than manually re-joining the
            # "content" block list, since that list can in principle hold
            # non-text block types (tool_use/tool_result/thinking/etc.)
            # this parser hasn't been verified against a real example of.
            # Any non-"text" block type actually present is still recorded
            # below (content_block_types), so it's visible rather than
            # silently invisible if "text" turns out to be incomplete for
            # some message.
            content_text = message.get('text') or ''

            content_blocks = message.get('content') or []
            block_types = sorted({
                b.get('type') for b in content_blocks
                if isinstance(b, dict) and b.get('type') and b.get('type') != 'text'
            })

            # NOTE: no confirmed example of a populated attachments/files
            # list as of writing -- this only detects PRESENCE (any
            # attachment/file at all), not what kind. attachments_raw keeps
            # the raw structure for manual inspection/audit rather than
            # guessing at fields within it.
            attachments = message.get('attachments') or []
            files = message.get('files') or []
            has_attachment = bool(attachments or files)
            attachments_raw = json.dumps(attachments + files) if (attachments or files) else None

            if content_text.strip() or has_attachment:
                messages.append({
                    'conversation_id': conversation_id,
                    'conversation_title': conversation_title,
                    'message_id': message.get('uuid'),
                    'role': role,
                    'content': content_text,
                    'has_attachment': has_attachment,
                    'attachments_raw': attachments_raw,
                    'content_block_types': ','.join(block_types) if block_types else None,
                    'timestamp_unix': message_created_at.timestamp() if message_created_at else None,
                    'timestamp_datetime': message_created_at.strftime('%Y-%m-%d %H:%M:%S') if message_created_at else None,
                    'conversation_created_unix': created_at.timestamp() if created_at else None,
                    'conversation_created_datetime': created_at.strftime('%Y-%m-%d %H:%M:%S') if created_at else None,
                })

        conversations_metadata.append({
            'conversation_id': conversation_id,
            'title': conversation_title,
            'summary': summary,
            'create_time_unix': created_at.timestamp() if created_at else None,
            'create_time_datetime': created_at.strftime('%Y-%m-%d %H:%M:%S') if created_at else None,
            'update_time_unix': updated_at.timestamp() if updated_at else None,
            'update_time_datetime': updated_at.strftime('%Y-%m-%d %H:%M:%S') if updated_at else None,
            'account_uuid': account_uuid,
            'message_count': len(chat_messages),
            'num_human_messages': n_human,
            'num_assistant_messages': n_assistant,
        })

    # Write messages CSV
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            'conversation_id', 'conversation_title', 'message_id', 'role',
            'content', 'has_attachment', 'attachments_raw', 'content_block_types',
            'timestamp_unix', 'timestamp_datetime',
            'conversation_created_unix', 'conversation_created_datetime',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(messages)

    # Write metadata CSV
    with open(metadata_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        metadata_fieldnames = [
            'conversation_id', 'title', 'summary', 'create_time_unix', 'create_time_datetime',
            'update_time_unix', 'update_time_datetime', 'account_uuid', 'message_count',
            'num_human_messages', 'num_assistant_messages',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=metadata_fieldnames)
        writer.writeheader()
        writer.writerows(conversations_metadata)

    print(f"  -> {len(messages)} messages from {len(conversations)} conversations")
    print(f"  -> Messages:  {csv_file_path}")
    print(f"  -> Metadata:  {metadata_csv_path}")

    messages_df = pd.DataFrame(messages)
    metadata_df = pd.DataFrame(conversations_metadata)

    return messages_df, metadata_df


def deduplicate_conversations(conversations):
    """
    One copy per conversation uuid. When the same conversation appears in
    more than one export file, keep the copy with the LATEST updated_at (the
    most complete one), regardless of file order.
    """
    def updated(convo):
        dt = _parse_claude_timestamp(convo.get('updated_at'))
        return dt.timestamp() if dt else 0

    best = {}
    order = []
    for i, convo in enumerate(conversations):
        cid = convo.get('uuid') or f'__no_id_{i}'
        if cid not in best:
            best[cid] = convo
            order.append(cid)
        elif updated(convo) > updated(best[cid]):
            best[cid] = convo
    return [best[cid] for cid in order]


# Columns kept in the raw metadata CSV but DROPPED from the de-identified one.
METADATA_COLUMNS_DROPPED_FROM_DEIDENTIFIED = ['account_uuid']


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

    overwrite = bool((cfg['parsing'].get('claude') or {}).get('overwrite', False))

    for participant_id, participant_dir in list_participant_dirs(ai_chatbot_data_path, cfg):
        print(f'Working on {participant_id}')
        participant_output_dir = os.path.join(deidentified_output_dir, participant_id)
        os.makedirs(participant_output_dir, exist_ok=True)

        zip_files = sorted([
            os.path.join(participant_dir, f)
            for f in os.listdir(participant_dir)
            if f.endswith('.zip') and 'claude' in f.lower()
        ])
        loose_json_files = sorted([
            os.path.join(participant_dir, f)
            for f in os.listdir(participant_dir)
            if 'conversations' in f.lower() and 'claude' in f.lower() and f.endswith('.json')
        ])

        if not zip_files and not loose_json_files:
            print(f"  No Claude zip/JSON files found for {participant_id}, skipping.")
            continue

        print(f"  Found {len(zip_files)} zip file(s) and {len(loose_json_files)} loose JSON file(s) to parse:")
        for f in zip_files + loose_json_files:
            print(f"    - {os.path.basename(f)}")

        # One entity map per participant, shared by every parser.
        participant_entity_map = entity_map_path(cfg, participant_id)

        # Group all input files (zips and loose JSONs) by timepoint label.
        # detect_timepoint raises ValueError immediately on any unrecognized filename
        # so the script halts — nothing is silently skipped or mislabeled.
        timepoints = {}  # label -> {'zips': [...], 'jsons': [...]}
        for filepath in zip_files + loose_json_files:
            label = detect_timepoint(os.path.basename(filepath), cfg)  # raises on bad filename
            timepoints.setdefault(label, {'zips': [], 'jsons': []})
            if filepath.endswith('.zip'):
                timepoints[label]['zips'].append(filepath)
            else:
                timepoints[label]['jsons'].append(filepath)

        # Process each timepoint separately
        for timepoint, sources in sorted(timepoints.items()):
            csv_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_claude_conversations.csv")
            metadata_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_claude_metadata.csv")
            deid_csv = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_claude_conversations_deidentified.csv")
            deid_metadata = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_claude_metadata_deidentified.csv")

            # Skip only when the FINAL (de-identified) outputs exist, so a run
            # that died after writing the raw CSVs is retried next time.
            if not overwrite and os.path.exists(deid_csv) and os.path.exists(deid_metadata):
                print(f"Skipping {participant_id} / {timepoint} — de-identified output already exists.")
                continue

            print(f"Processing {participant_id} / {timepoint}")
            all_conversations = []

            for zip_file in sources['zips']:
                print(f"  Zip: {os.path.basename(zip_file)}")
                all_conversations.extend(load_conversations_from_zip(zip_file))

            if sources['jsons']:
                all_conversations.extend(load_conversations_from_json_files(sources['jsons']))

            if not all_conversations:
                print(f"  No conversation data found, skipping.")
                continue

            deduped = deduplicate_conversations(all_conversations)
            if len(deduped) < len(all_conversations):
                print(f"  Deduplicated {len(all_conversations) - len(deduped)} duplicate conversations")

            # Parse to csv (also return dataframes)
            messages_df, metadata_df = parse_claude_data_to_csv(deduped, csv_file, metadata_file)

            if messages_df.empty:
                print("  No non-empty messages found after parsing, skipping deidentification.")
                continue

            # Deidentify data -- attachments_raw too: it can contain
            # attachment file names and extracted file contents.
            print("Deidentifying...")
            messages_deid = deidentify_dataframe(
                messages_df,
                columns=["conversation_title", "content", "attachments_raw"],
                entity_map_path=participant_entity_map,
            )

            messages_deid["conversation_title"] = messages_deid.pop("conversation_title_deidentified")

            messages_deid["content"] = messages_deid.pop(
                "content_deidentified"
            )

            # fillna("") inside deidentify_dataframe turns missing values into
            # empty strings -- put them back as missing.
            messages_deid["attachments_raw"] = messages_deid.pop("attachments_raw_deidentified").where(
                messages_df["attachments_raw"].notna(), None)

            # remove the extra columns
            messages_deid = messages_deid.drop(
                columns=[
                    c for c in messages_deid.columns
                    if c.endswith("_deidentified")
                ]
            )

            # Deidentify title AND summary -- summary is a short auto-generated
            # blurb of what the conversation was about, so it can carry the same
            # kind of identifying content as the title.
            metadata_deid_cols = ["title"]
            if "summary" in metadata_df.columns and metadata_df["summary"].notna().any():
                metadata_deid_cols.append("summary")

            metadata_deid = deidentify_dataframe(
                metadata_df.drop(columns=METADATA_COLUMNS_DROPPED_FROM_DEIDENTIFIED),
                columns=metadata_deid_cols,
                entity_map_path=participant_entity_map,
            )

            for col in metadata_deid_cols:
                metadata_deid[col] = metadata_deid.pop(f"{col}_deidentified")

            metadata_deid = metadata_deid.drop(
                columns=[
                    c for c in metadata_deid.columns
                    if c.endswith("_deidentified")
                ]
            )

            print(f"Saving messages to: {os.path.abspath(deid_csv)}")
            print(f"Saving metadata to: {os.path.abspath(deid_metadata)}")

            messages_deid.to_csv(deid_csv, index=False)
            metadata_deid.to_csv(deid_metadata, index=False)


if __name__ == '__main__':
    main()
