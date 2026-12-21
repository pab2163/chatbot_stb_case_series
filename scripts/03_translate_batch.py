"""
Step 3: batch wrapper for chatbot_pipeline/translation.py -- runs the 2-stage
language-ID + translation pipeline across every participant folder under a
root data directory, instead of one file at a time.

Expects: <data_root>/<participant>/<participant>_merged.csv   (written by step 2)
Writes:  <data_root>/<participant>/<participant>_merged_translated.csv

--data-root defaults to paths.deidentified_output_dir from the config.
Every subfolder of --data-root is treated as a participant folder; set
--participant-dir-regex (or translation.participant_dir_regex in the
config) to restrict that.

Loads the fastText language-ID model and the translation LLM ONCE and
reuses them across every participant. Looping by invoking
`python -m chatbot_pipeline.translation` as a fresh process per
participant would reload a 14B-parameter model from scratch every single
time -- far more expensive than the actual translation work.

FAILS GRACEFULLY: an error on one participant (malformed CSV, missing
columns, an out-of-memory error even the pipeline's own retry logic
couldn't recover from, an unexpected file-permission issue, etc.) is
caught, logged with a full traceback to --failure-log, and the batch
continues to the next participant rather than aborting the whole run.

Usage:
    python scripts/03_translate_batch.py --config config.yaml \
        --conversation-col conversation_id --text-col content \
        --role-col role --platform-col platform --order-col order_timestamp_unix \
        --model-dir /path/to/model_cache/ --device cuda \
        --skip-existing \
        --failure-log translation_batch_failures.log
"""

import argparse
import glob
import os
import re
import sys
import time
import traceback

import pandas as pd

from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline import translation as tpp  # noqa: E402
from chatbot_pipeline.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402


def find_participant_dirs(data_root: str, participant_dir_regex: str = None) -> list:
    """Returns a sorted list of (participant_id, dir_path) for every
    subdirectory directly under data_root (only those whose name fully
    matches participant_dir_regex, if one is given). These folders were
    created by steps 1-2 and are already named by participant id."""
    pattern = re.compile(participant_dir_regex) if participant_dir_regex else None
    entries = []
    for name in sorted(os.listdir(data_root)):
        full = os.path.join(data_root, name)
        if os.path.isdir(full) and (pattern is None or pattern.fullmatch(name)):
            entries.append((name, full))
    return entries


def find_input_file(participant_dir: str, participant_id: str) -> str:
    """Looks for <id>_merged.csv first (the expected convention). Falls
    back to a glob in case of a minor naming variation, so a slightly
    different filename doesn't need to count as a hard failure -- but
    raises clearly if that fallback is itself ambiguous or empty."""
    exact = os.path.join(participant_dir, f"{participant_id}_merged.csv")
    if os.path.isfile(exact):
        return exact
    candidates = [c for c in glob.glob(os.path.join(participant_dir, f"{participant_id}_merged*")) if os.path.isfile(c)]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(f"Multiple ambiguous candidate input files found: {candidates}")
    raise FileNotFoundError(f"No input file matching {participant_id}_merged* found in {participant_dir}")


def process_one_participant(input_path: str, output_path: str, args, lid_model, generate_fn) -> dict:
    """Runs the full 2-stage pipeline on one participant's file, reusing
    the ALREADY-LOADED lid_model/generate_fn. Mirrors
    chatbot_pipeline/translation.py's main() logic exactly, just
    without re-loading models -- see that script for what each step does."""
    df = pd.read_csv(input_path)
    required_cols = [args.conversation_col, args.text_col, args.role_col, args.platform_col, args.order_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Available: {list(df.columns)}")

    if args.sample_n is not None:
        df = df.head(args.sample_n).copy()

    lid_results = tpp.run_language_id_pass(df, args.text_col, lid_model)
    lid_results = tpp.escalate_with_context(
        df, lid_results, args.conversation_col, args.order_col, args.text_col,
        args.short_text_threshold, args.context_window, platform_col=args.platform_col,
    )

    escalated_indices = tpp.escalate_short_prompts_via_response(
        df, lid_results, args.conversation_col, args.order_col, args.text_col, args.role_col,
        args.platform_col, args.short_text_threshold, args.response_confidence_threshold,
    )

    flagged_indices = sorted(set(
        idx for idx in df.index
        if tpp.needs_translation(lid_results[idx], args.min_non_english_confidence)
    ) | escalated_indices)

    translations = {}
    if flagged_indices:
        translations = tpp.translate_flagged_rows(
            df, args.text_col, flagged_indices, generate_fn,
            max_new_tokens=args.translation_max_new_tokens, llm_batch_size=args.llm_batch_size,
        )

    tpp.save_output(df, args.text_col, lid_results, translations, args.min_non_english_confidence,
                     output_path, escalated_indices=escalated_indices)
    return {"n_rows": len(df), "n_flagged": len(flagged_indices), "n_escalated": len(escalated_indices)}


def _ensure_parent_dir(path: str):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def log_failure(log_path: str, participant_id: str, exc: Exception):
    _ensure_parent_dir(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 70}\n")
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Participant {participant_id} FAILED\n")
        f.write(f"{type(exc).__name__}: {exc}\n")
        f.write(traceback.format_exc())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                   help="Pipeline YAML config. Used for the --data-root and "
                        "--participant-dir-regex defaults; optional if both are given.")
    p.add_argument("--data-root", default=None,
                   help="Root directory containing one subfolder per participant, each holding "
                        "that participant's <id>_merged.csv. Default: "
                        "paths.deidentified_output_dir from --config.")
    p.add_argument("--participant-dir-regex", default=None,
                   help="Only process subfolders of --data-root whose name fully matches this "
                        "regex (e.g. '\\d{4}'). Default: translation.participant_dir_regex from "
                        "--config, or every subfolder if unset.")
    p.add_argument("--conversation-col", required=True)
    p.add_argument("--text-col", required=True)
    p.add_argument("--role-col", required=True,
                   help="Column identifying whether a row is a prompt or a response (e.g. "
                        "'user'/'assistant') -- used by escalate_short_prompts_via_response() "
                        "to decide whether a short prompt is immediately followed by a reply.")
    p.add_argument("--platform-col", required=True,
                   help="Column identifying which chatbot platform a row came from (e.g. "
                        "'gpt'/'claude'/'copilot'/'gemini'/'ai_mode', as produced by "
                        "scripts/02_merge_participant_logs.py). Required so a short prompt "
                        "is only escalated using a reply from the SAME platform -- "
                        "conversation_id formats vary across platforms and aren't guaranteed "
                        "unique across them.")
    p.add_argument("--order-col", required=True,
                   help="Column to order messages within a conversation. Use order_timestamp_unix "
                        "(numeric, written by step 2): the *_datetime string columns are not in "
                        "the same timezone for every platform.")

    p.add_argument("--skip-existing", action="store_true", default=False,
                   help="Skip a participant entirely (no model calls at all) if "
                        "<id>_merged_translated.csv already exists in their folder AND is newer "
                        "than their <id>_merged.csv (a re-merged participant is re-translated).")
    p.add_argument("--failure-log", default="translation_batch_failures.log",
                   help="Path to a log file recording which participants failed and why, "
                        "with a full traceback for each. Appended to (not overwritten) so "
                        "repeated runs accumulate history -- each entry is timestamped.")

    p.add_argument("--short-text-threshold", type=int, default=20)
    p.add_argument("--min-non-english-confidence", type=float, default=0.5,
                   help="A row is flagged for translation only if its top-predicted language "
                        "is non-English AND that call's confidence clears this bar. Turn-level "
                        "detection (no clause/sentence splitting).")
    p.add_argument("--response-confidence-threshold", type=float, default=0.75,
                   help="For a SHORT prompt (< --short-text-threshold) immediately followed by "
                        "a same-platform reply in the same conversation: if the reply's own LID "
                        "call is non-English with confidence >= this bar, the prompt is flagged "
                        "for translation too, even if the prompt's own (unreliable, too-short) "
                        "LID call said otherwise. See "
                        "chatbot_pipeline.translation.escalate_short_prompts_via_response().")
    p.add_argument("--context-window", type=int, default=2)

    p.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--llm-4bit", action="store_true", default=True)
    p.add_argument("--no-llm-4bit", dest="llm_4bit", action="store_false")
    p.add_argument("--model-dir", default=None,
                   help="Directory to cache/load BOTH the fastText LID model and the "
                        "translation LLM from.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--llm-batch-size", type=int, default=2)
    p.add_argument("--translation-max-new-tokens", type=int, default=400)

    p.add_argument("--sample-n", type=int, default=None,
                   help="If set, only process the first N rows OF EACH PARTICIPANT -- for a "
                        "quick test run across the whole batch.")
    p.add_argument("--max-participants", type=int, default=None,
                   help="If set, only process the first N participants found -- for a quick "
                        "test run.")
    return p.parse_args()


def main():
    run_start = time.time()
    args = parse_args()

    if args.data_root is None or args.participant_dir_regex is None:
        if os.path.isfile(args.config):
            cfg = load_config(args.config)
            if args.data_root is None:
                args.data_root = os.path.expanduser(str(cfg['paths'].get('deidentified_output_dir') or ''))
            if args.participant_dir_regex is None:
                args.participant_dir_regex = cfg['translation'].get('participant_dir_regex')
        elif args.data_root is None:
            sys.exit(f"[ERROR] No --data-root given and config file {args.config} not found.")

    if not args.data_root or not os.path.isdir(args.data_root):
        sys.exit(f"[ERROR] --data-root does not exist or isn't a directory: {args.data_root}")

    participants = find_participant_dirs(args.data_root, args.participant_dir_regex)
    if not participants:
        sys.exit(f"[ERROR] No participant directories found directly under {args.data_root}"
                 f"{f' matching {args.participant_dir_regex!r}' if args.participant_dir_regex else ''}")
    print(f"[INFO] Found {len(participants)} participant directories under {args.data_root}")

    if args.max_participants is not None:
        participants = participants[:args.max_participants]
        print(f"[INFO] --max-participants: limited to {len(participants)}.")

    # Resolve output paths and apply --skip-existing BEFORE loading any
    # models -- if everything is already done, we shouldn't pay the
    # (substantial) model-load cost at all.
    to_process = []
    n_skipped = 0
    for pid, pdir in participants:
        output_path = os.path.join(pdir, f"{pid}_merged_translated.csv")
        merged_path = os.path.join(pdir, f"{pid}_merged.csv")
        if (args.skip_existing and os.path.isfile(output_path)
                and not (os.path.isfile(merged_path)
                         and os.path.getmtime(merged_path) > os.path.getmtime(output_path))):
            n_skipped += 1
            continue
        to_process.append((pid, pdir, output_path))

    print(f"[INFO] {len(to_process)} participants to process, {n_skipped} skipped "
          f"(--skip-existing, already have output).")

    if not to_process:
        print("[DONE] Nothing to do.")
        return

    # Load models ONCE, reused across every participant in the loop below.
    lid_model = tpp.load_lid_model(cache_dir=args.model_dir)
    generate_fn = tpp.make_hf_generate_fn(args.llm_model, use_4bit=args.llm_4bit,
                                          cache_dir=args.model_dir, device=args.device)

    n_ok, n_failed = 0, 0
    for pid, pdir, output_path in tqdm(to_process, desc="Participants", unit="participant"):
        try:
            input_path = find_input_file(pdir, pid)
            summary = process_one_participant(input_path, output_path, args, lid_model, generate_fn)
            n_ok += 1
            print(f"[OK] Participant {pid}: {summary['n_rows']} rows, "
                  f"{summary['n_flagged']} flagged for translation "
                  f"({summary['n_escalated']} via short-prompt-following-response escalation).")
        except Exception as e:
            n_failed += 1
            log_failure(args.failure_log, pid, e)
            print(f"[FAILED] Participant {pid}: {e} (full traceback in {args.failure_log}). "
                  f"Continuing to next participant.")
            continue

    print(f"\n[SUMMARY] {n_ok} succeeded, {n_failed} failed, {n_skipped} skipped "
          f"(out of {len(participants)} total participants found).")
    if n_failed:
        print(f"[SUMMARY] See {args.failure_log} for per-participant failure details.")
    print(f"[TIMING] Total run time: {time.time() - run_start:.1f}s")
    print("[DONE]")


if __name__ == "__main__":
    main()