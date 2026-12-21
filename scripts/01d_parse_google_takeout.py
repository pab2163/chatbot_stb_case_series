"""
Step 1d: parse Gemini + Google Search "AI Mode" history from Google Takeout ZIPs.

Input:  Takeout ZIPs found recursively under <paths.google_takeout_input_dir>,
        one top-level folder per participant, e.g.
            <google_takeout_input_dir>/P001/takeout-baseline-google.zip
            <google_takeout_input_dir>/P001/followup/takeout-google.zip
        The participant id is the top-level folder name (passed through
        participants.folder_regex, if set). The timepoint label is detected
        from the ZIP's path relative to google_takeout_input_dir (folder
        names AND file name) using the 'timepoints' section of the config.

Output: <paths.google_output_dir>/<participant>/<timepoint>/<participant>_<timepoint>_*
        (gemini_conversations.csv, ai_mode_conversations.csv, metadata,
        activity logs, archival turn JSON, a per-run log file, and -- when
        de-identification is on -- <participant>_<timepoint>_entity_map.json,
        the re-identification key: never share it.)
        See chatbot_pipeline/google_takeout.py for the full list.

Usage:
    python scripts/01d_parse_google_takeout.py [--config config.yaml]

    # Try parsing changes on ONE participant first (always overwrites):
    python scripts/01d_parse_google_takeout.py --participant P001
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot_pipeline import google_takeout as gt  # noqa: E402
from chatbot_pipeline.config import (  # noqa: E402
    add_config_arg, configure_deidentification, load_config, require_path,
)


def main():
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument(
        "--participant", default=None,
        help="SINGLE-PARTICIPANT TEST: process only the ZIP(s) under folders whose name starts "
             "with this id, always overwriting existing output. Handy for trying out parsing "
             "changes before running the full batch.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_deidentification(cfg)
    gcfg = cfg.get('google_takeout') or {}

    root_dir = require_path(cfg, 'google_takeout_input_dir')
    output_base = require_path(cfg, 'google_output_dir')
    verbose = bool(gcfg.get('verbose', True))
    deidentify = bool(gcfg.get('deidentify', True))

    if args.participant is None:
        # =====================================================================
        # FULL BATCH RUN -- every participant found under root_dir.
        # =====================================================================
        gt.run_google_takeout_pipeline(
            root_dir=root_dir,
            output_base=output_base,
            cfg=cfg,
            overwrite_output=bool(gcfg.get('overwrite', False)),  # skip participants already processed
            verbose=verbose,                                       # detailed per-file parse diagnostics
            deidentify=deidentify,                                 # run the PII redaction pass
        )
        return

    # =========================================================================
    # SINGLE-PARTICIPANT TEST -- try new/changed parsing code against just one
    # participant's zip(s) before trusting it on everyone. overwrite_output is
    # forced to True here (unlike the batch run's default) so reruns while
    # you're actively debugging aren't silently skipped just because an
    # output file already exists.
    # =========================================================================
    test_participant_id = args.participant

    # process_google_takeout() (the single-participant/timepoint entry point)
    # doesn't take output_base/root_dir/cfg as arguments the way
    # run_google_takeout_pipeline() does -- it relies on module-level
    # settings instead, so they're set here directly.
    gt.OUTPUT_BASE = output_base
    gt.INPUT_ROOT = root_dir
    gt.CONFIG = cfg

    zip_glob = gcfg.get('zip_glob', '*google*.zip')
    # Find this participant's zip file(s) the same way the batch pipeline
    # does -- scoped to just their own folder(s) so it's fast even on a
    # large/networked root_dir.
    participant_zips = glob.glob(
        os.path.join(root_dir, f"{test_participant_id}*", "**", zip_glob), recursive=True
    )
    if not participant_zips:
        # Case-insensitive fallback, same as the batch pipeline's own fallback
        # (glob is case-sensitive on some filesystems).
        import fnmatch
        participant_zips = [
            p for p in glob.glob(os.path.join(root_dir, f"{test_participant_id}*", "**", "*.zip"), recursive=True)
            if fnmatch.fnmatch(os.path.basename(p).lower(), zip_glob.lower())
        ]

    if not participant_zips:
        raise FileNotFoundError(
            f"No Google Takeout zip found for participant {test_participant_id!r} under "
            f"{root_dir} -- check the id and folder naming."
        )

    # The trailing '*' above (needed to also match folder-name variants like
    # '<id>_followup') can ALSO match an unrelated folder that just happens to
    # start with the same id -- flag it explicitly rather than relying on
    # catching it while skimming the printed path list below.
    matched_top_level_dirs = {
        os.path.relpath(z, root_dir).split(os.sep)[0] for z in participant_zips
    }
    if len(matched_top_level_dirs) > 1:
        print(f"WARNING: the '{test_participant_id}*' pattern matched {len(matched_top_level_dirs)} "
              f"DIFFERENT top-level folders: {sorted(matched_top_level_dirs)} -- double check these "
              f"are all really the same participant before trusting the results below.")

    print(f"Found {len(participant_zips)} zip(s) for participant {test_participant_id}:")
    for z in participant_zips:
        print(f"  - {z}")

    # Group by timepoint so each one gets its own output folder (the batch
    # pipeline does the same grouping).
    groups = {}
    for z in participant_zips:
        pid, timepoint = gt._infer_participant_timepoint(z)
        groups.setdefault((pid, timepoint), []).append(z)

    for (pid, timepoint), paths in sorted(groups.items()):
        print(f"\n=== {pid} / {timepoint} ({len(paths)} zip(s)) ===")
        gt.process_google_takeout(
            zip_paths=paths,
            overwrite_output=True,
            verbose=verbose,
            deidentify=deidentify,
        )


if __name__ == "__main__":
    main()
