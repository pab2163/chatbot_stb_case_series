"""
Step 1a: parse ChatGPT data exports.

Input:  <paths.chatbot_input_dir>/<participant>/  containing ChatGPT export
        .zip files (with conversations*.json inside) and/or loose
        conversations*.json files. Files whose names contain any of
        parsing.chatgpt.exclude_filename_keywords (default: claude, copilot,
        google) are ignored, and any loaded record that isn't in ChatGPT's
        format (no "mapping") is skipped with a warning. The timepoint label is
        detected from each file NAME using the 'timepoints' section of the
        config.

        By default only the conversation's CURRENT branch is kept (the path
        to current_node -- what the participant saw last), and messages
        ChatGPT hides from the conversation view (system prompts, custom
        instructions) are dropped; see parsing.chatgpt in the config.

Output (per participant x timepoint):
  RAW (identifiable -- written next to the input, never share):
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_gpt_conversations.csv
    <chatbot_input_dir>/<participant>/<participant>_<timepoint>_gpt_metadata.csv
  DE-IDENTIFIED:
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_gpt_conversations_deidentified.csv
    <deidentified_output_dir>/<participant>/<participant>_<timepoint>_gpt_metadata_deidentified.csv
  ENTITY MAP (re-identification key -- never share), shared by all parsers:
    <entity_map_dir or chatbot_input_dir>/<participant>/entity_map.json

All *_datetime columns are UTC.

Usage:
    python scripts/01a_parse_chatgpt.py [--config config.yaml]
"""

import argparse
import json
import csv
import zipfile
import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline.config import (  # noqa: E402
    add_config_arg, configure_deidentification, detect_timepoint, entity_map_path,
    list_participant_dirs, load_config, require_path,
)
from chatbot_pipeline.deidentify import deidentify_dataframe  # noqa: E402


def load_conversations_from_zip(zip_file_path):
    """Load and merge all conversations-*.json files from a zip archive."""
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


def _utc_str(ts):
    """Unix timestamp -> 'YYYY-MM-DD HH:MM:SS' in UTC (None if missing)."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S') if ts else None


def _part_is_image(part):
    return isinstance(part, dict) and 'image' in str(part.get('content_type', '')).lower()


def _extract_text(content):
    """
    Plain text of one message's content.
      - "parts" (text / multimodal_text): string parts are kept as-is; dict
        parts contribute their own "text" (e.g. audio transcriptions) or a
        short placeholder such as "[image]" -- never the raw dict, which
        holds internal asset pointers.
      - no "parts" (e.g. code, execution_output, tether_quote): the
        content's "text" (or "result") field.
    """
    if not isinstance(content, dict):
        return str(content) if content else ""
    parts = content.get('parts')
    if parts:
        texts = []
        for part in parts:
            if isinstance(part, str):
                if part:
                    texts.append(part)
            elif isinstance(part, dict):
                if part.get('text'):
                    texts.append(str(part['text']))
                elif _part_is_image(part):
                    texts.append('[image]')
                elif part.get('content_type'):
                    texts.append(f"[{part['content_type']}]")
            elif part:
                texts.append(str(part))
        return "\n".join(texts)
    for key in ('text', 'result'):
        if content.get(key):
            return str(content[key])
    return ""


def _current_branch_node_ids(mapping, current_node):
    """Node ids on the path from the root to current_node (the branch the
    participant last saw). Empty set if current_node is missing."""
    ids = set()
    node_id = current_node
    while node_id and node_id in mapping and node_id not in ids:
        ids.add(node_id)
        node_id = (mapping[node_id] or {}).get('parent')
    return ids


def parse_chatgpt_data_to_csv(conversations, csv_file_path, metadata_csv_path,
                              include_all_branches=False, include_hidden_messages=False):
    """Parse a list of conversation dicts and write to CSV files."""
    messages = []
    conversations_metadata = []

    for conversation in conversations:
        conversation_id = conversation.get('conversation_id') or conversation.get('id') or 'unknown'
        conversation_title = conversation.get('title', 'Untitled')
        create_time = conversation.get('create_time')
        update_time = conversation.get('update_time')

        mapping = conversation.get('mapping', {})

        # Editing a prompt or regenerating a reply creates a new branch in
        # "mapping"; only the path to current_node is what the participant
        # ended up with. Fall back to every node if current_node is absent.
        current_branch = _current_branch_node_ids(mapping, conversation.get('current_node'))

        # Track every distinct model_slug seen on an actual model response in
        # this conversation, so we can record it alongside default_model_slug
        # (which only reflects what the conversation *started* with -- a
        # thread can switch models partway through).
        models_used: set[str] = set()

        for message_id, message_data in mapping.items():
            if not message_data or 'message' not in message_data:
                continue
            message = message_data.get('message')
            if not message:
                continue

            is_current_branch = (message_id in current_branch) if current_branch else True
            if not include_all_branches and not is_current_branch:
                continue

            message_metadata = message.get('metadata', {}) or {}
            if not include_hidden_messages and message_metadata.get('is_visually_hidden_from_conversation'):
                continue

            role = message.get('author', {}).get('role', 'unknown')
            create_time_msg = message.get('create_time')
            content = message.get('content', {})
            content_type = content.get('content_type', 'text') if isinstance(content, dict) else 'text'
            parts = (content.get('parts') or []) if isinstance(content, dict) else []

            # model_slug lives in message.metadata, and is only populated for
            # actual model responses (role == "assistant"); user/system/tool
            # messages won't have one.
            model_slug = message_metadata.get('model_slug')
            if model_slug and role == 'assistant':
                models_used.add(model_slug)

            # Only an actual image part counts -- not the word "image" in text.
            has_image = content_type == 'image' or any(_part_is_image(part) for part in parts)

            content_text = _extract_text(content)

            if content_text.strip() or has_image:
                messages.append({
                    'conversation_id': conversation_id,
                    'conversation_title': conversation_title,
                    'message_id': message_id,
                    'role': role,
                    'content': content_text,
                    'content_type': content_type,
                    'has_image': has_image,
                    'model_slug': model_slug,
                    'is_current_branch': is_current_branch,
                    'timestamp_unix': create_time_msg,
                    'timestamp_datetime': _utc_str(create_time_msg),
                    'conversation_created_unix': create_time,
                    'conversation_created_datetime': _utc_str(create_time),
                })

        conversations_metadata.append({
            'conversation_id': conversation_id,
            'title': conversation_title,
            'create_time_unix': create_time,
            'create_time_datetime': _utc_str(create_time),
            'update_time_unix': update_time,
            'update_time_datetime': _utc_str(update_time),
            'default_model_slug': conversation.get('default_model_slug'),
            'models_used': ','.join(sorted(models_used)) if models_used else None,
            'gizmo_id': conversation.get('gizmo_id'),
            'gizmo_type': conversation.get('gizmo_type'),
            'plugin_ids': ','.join(conversation.get('plugin_ids', [])) if conversation.get('plugin_ids') else None,
            'disabled_tool_ids': ','.join(conversation.get('disabled_tool_ids', [])) if conversation.get('disabled_tool_ids') else None,
            'voice': conversation.get('voice'),
            'is_archived': conversation.get('is_archived', False),
            'is_starred': conversation.get('is_starred', False),
            'pinned_time': conversation.get('pinned_time'),
            'is_read_only': conversation.get('is_read_only', False),
            'moderation_results': str(conversation.get('moderation_results')) if conversation.get('moderation_results') else None,
            'safe_urls': ','.join(conversation.get('safe_urls', [])) if conversation.get('safe_urls') else None,
            'blocked_urls': ','.join(conversation.get('blocked_urls', [])) if conversation.get('blocked_urls') else None,
            'is_do_not_remember': conversation.get('is_do_not_remember', False),
            'memory_scope': conversation.get('memory_scope'),
            'context_scopes': str(conversation.get('context_scopes')) if conversation.get('context_scopes') else None,
            'conversation_template_id': conversation.get('conversation_template_id'),
            'conversation_origin': conversation.get('conversation_origin'),
            'async_status': conversation.get('async_status'),
            'is_study_mode': conversation.get('is_study_mode', False),
            'sugar_item_id': conversation.get('sugar_item_id'),
            'sugar_item_visible': conversation.get('sugar_item_visible'),
            'owner': conversation.get('owner'),
            'current_node': conversation.get('current_node'),
        })

    # Write messages CSV
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            'conversation_id', 'conversation_title', 'message_id', 'role',
            'content', 'content_type', 'has_image', 'model_slug', 'is_current_branch', 'timestamp_unix',
            'timestamp_datetime', 'conversation_created_unix', 'conversation_created_datetime'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(messages)

    # Write metadata CSV
    with open(metadata_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        metadata_fieldnames = [
            'conversation_id', 'title', 'create_time_unix', 'create_time_datetime',
            'update_time_unix', 'update_time_datetime', 'default_model_slug', 'models_used',
            'gizmo_id', 'gizmo_type', 'plugin_ids', 'disabled_tool_ids', 'voice', 'is_archived',
            'is_starred', 'pinned_time', 'is_read_only', 'moderation_results', 'safe_urls',
            'blocked_urls', 'is_do_not_remember', 'memory_scope', 'context_scopes',
            'conversation_template_id', 'conversation_origin', 'async_status', 'is_study_mode',
            'sugar_item_id', 'sugar_item_visible', 'owner', 'current_node',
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
    One copy per conversation id. When the same conversation appears in more
    than one export file, keep the copy with the LATEST update_time (the
    most complete one), regardless of file order.
    """
    best = {}
    order = []
    for i, convo in enumerate(conversations):
        cid = convo.get('conversation_id') or convo.get('id') or f'__no_id_{i}'
        if cid not in best:
            best[cid] = convo
            order.append(cid)
        elif (convo.get('update_time') or 0) > (best[cid].get('update_time') or 0):
            best[cid] = convo
    return [best[cid] for cid in order]


def is_chatgpt_conversation(convo):
    """ChatGPT export records always carry a 'mapping' tree."""
    return isinstance(convo, dict) and isinstance(convo.get('mapping'), dict)


# Columns copied into the raw metadata CSV but DROPPED from the
# de-identified one: account identifiers and URL lists that can identify a
# participant and aren't covered by text de-identification.
METADATA_COLUMNS_DROPPED_FROM_DEIDENTIFIED = ['owner', 'safe_urls', 'blocked_urls']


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

    gpt_cfg = cfg['parsing'].get('chatgpt') or {}
    overwrite = bool(gpt_cfg.get('overwrite', False))
    include_all_branches = bool(gpt_cfg.get('include_all_branches', False))
    include_hidden_messages = bool(gpt_cfg.get('include_hidden_messages', False))
    exclude_keywords = [k.lower() for k in gpt_cfg.get('exclude_filename_keywords', ['claude', 'copilot', 'google'])]

    def is_excluded(fname):
        return any(k in fname.lower() for k in exclude_keywords)

    for participant_id, participant_dir in list_participant_dirs(ai_chatbot_data_path, cfg):
        print(f'Working on {participant_id}')
        participant_output_dir = os.path.join(deidentified_output_dir, participant_id)
        os.makedirs(participant_output_dir, exist_ok=True)

        zip_files = sorted([
            os.path.join(participant_dir, f)
            for f in os.listdir(participant_dir) if f.endswith('.zip') and not is_excluded(f)
        ])
        loose_json_files = sorted([
            os.path.join(participant_dir, f)
            for f in os.listdir(participant_dir)
            if 'conversations' in f.lower() and f.endswith('.json') and not is_excluded(f)
        ])
        if not zip_files and not loose_json_files:
            print(f"  No ChatGPT zip/JSON files found for {participant_id}, skipping.")
            continue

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
            csv_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_gpt_conversations.csv")
            metadata_file = os.path.join(participant_dir, f"{participant_id}_{timepoint}_gpt_metadata.csv")
            deid_csv = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_gpt_conversations_deidentified.csv")
            deid_metadata = os.path.join(participant_output_dir, f"{participant_id}_{timepoint}_gpt_metadata_deidentified.csv")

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

            n_loaded = len(all_conversations)
            all_conversations = [c for c in all_conversations if is_chatgpt_conversation(c)]
            if len(all_conversations) < n_loaded:
                print(f"  WARNING: skipped {n_loaded - len(all_conversations)} record(s) that are not in "
                      f"ChatGPT's export format (no 'mapping') -- another platform's export in this folder?")

            if not all_conversations:
                print(f"  No conversation data found, skipping.")
                continue

            deduped = deduplicate_conversations(all_conversations)
            if len(deduped) < len(all_conversations):
                print(f"  Deduplicated {len(all_conversations) - len(deduped)} duplicate conversations")

            # Parse to csv (also return dataframes)
            messages_df, metadata_df = parse_chatgpt_data_to_csv(
                deduped, csv_file, metadata_file,
                include_all_branches=include_all_branches,
                include_hidden_messages=include_hidden_messages,
            )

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

            messages_deid["content"] = messages_deid.pop(
                "content_deidentified"
            )

            # remove the extra columns
            messages_deid = messages_deid.drop(
                columns=[
                    c for c in messages_deid.columns
                    if c.endswith("_deidentified")
                ]
            )

            metadata_deid = deidentify_dataframe(
                metadata_df.drop(columns=METADATA_COLUMNS_DROPPED_FROM_DEIDENTIFIED),
                columns=["title", "moderation_results"],
                entity_map_path=participant_entity_map,
            )

            metadata_deid["title"] = metadata_deid.pop("title_deidentified")
            # fillna("") inside deidentify_dataframe turns missing values into
            # empty strings -- put them back as missing.
            metadata_deid["moderation_results"] = metadata_deid.pop("moderation_results_deidentified").where(
                metadata_df["moderation_results"].notna(), None)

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
