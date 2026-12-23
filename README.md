# Chatbot log pipeline for Case-Series Study

Scripts for turning participants' exported AI-chatbot histories (**ChatGPT**,
**Claude**, **Microsoft Copilot**, and **Google Gemini / Search "AI Mode"** via
Google Takeout) into one harmonized, de-identified, chronologically ordered
table per participant, with optional language detection and machine
translation of non-English messages into English.

This is code used for "Characterizing AI Chatbot Logs Among Youth Visiting the Emergency Department for Suicide Concerns: A Case Series Study", which has been refactored for deidentification and greater compatibility with processing multiple chatbot log datasets. 


Everything runs locally. De-identification uses
[Microsoft Presidio](https://microsoft.github.io/presidio/) with spaCy, and
translation uses a local Hugging Face model. Model weights are downloaded once;
no conversation text is sent to any API.

> **De-identification here is automated and imperfect.** It catches most
> names, emails, phone numbers, street addresses and ID numbers, but not city
> names, employers or details described in free text (see [Limitations](#limitations)). Even text with after such direct identifiers are removed is considered identifiable.

---

## Contents

```
config.example.yaml              # copy to config.yaml and edit: ALL paths & settings live here
requirements.txt
scripts/                         # the pipeline steps, run in order
  01a_parse_chatgpt.py           # ChatGPT export (.zip / conversations.json)
  01b_parse_claude.py            # Claude export (.zip / conversations.json)
  01c_parse_copilot.py           # Copilot export (.csv)
  01d_parse_google_takeout.py    # Gemini + AI Mode from Google Takeout .zip
  02_merge_participant_logs.py   # merge all platforms -> <id>_merged.csv
  03_translate_batch.py          # language ID + translation -> <id>_merged_translated.csv
chatbot_pipeline/                # shared library code used by the scripts
  config.py                      # YAML loading, timepoint + participant detection
  deidentify.py                  # Presidio/spaCy PII redaction (configurable thresholds/languages)
  google_takeout.py              # Google Takeout Gemini / AI Mode parser
  translation.py                 # fastText language ID + local-LLM translation (also usable standalone)
examples/
  run_translation_slurm.sh       # example SLURM job for step 3 (fill in placeholders)
```

---

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

```bash
python -m spacy download en_core_web_sm
```

Download one spaCy model for each language listed under
`deidentification.languages` in your config (for example
`python -m spacy download es_core_news_sm`).

Steps 1 and 2 only need the first block of `requirements.txt`. Step 3
(translation) also needs `torch`, `transformers`, `bitsandbytes` and so on,
and in practice a CUDA GPU (the default model is Qwen2.5-14B-Instruct, 4-bit).
On first run it downloads the fastText language-ID model and the LLM from the
Hugging Face Hub into `--model-dir`.

---

## Configuration

```bash
cp config.example.yaml config.yaml
```

Then edit `config.yaml`. Every script reads `config.yaml` from the repo root
by default; use `--config path/to/other.yaml` to point at another file.
`config.yaml` is gitignored so your local paths don't get committed. Every
option is documented inline in `config.example.yaml`. The main ones:

| Section | What it controls |
|---|---|
| `paths` | Raw chatbot export folder, Google Takeout folder, the two output folders, and (optionally) a separate private folder for entity maps. |
| `timepoints` | Ordered list of `{label, patterns}`. Each input file is assigned the first label whose regex pattern appears in its file name (or, for Takeout, its path). Use `[]` for a single collection; everything is then labelled `all`. |
| `timepoint_order` | The labels in chronological order. The merge reads earlier exports first, so a repeated message is attributed to the first export it appeared in. |
| `participants.folder_regex` | Optional. Restricts which folders count as participants, and can extract the id from a longer folder name with a capture group, e.g. `'^([A-Za-z0-9]+)'` turns `P001_followup` into `P001`. |
| `deidentification` | `score_threshold`, per-entity `entity_score_thresholds`, the spaCy model(s) and languages, entity types, protected (never-redacted) terms. |
| `parsing`, `google_takeout`, `merge`, `translation` | Per-step options: overwrite or skip existing output, include AI Mode in the merge, and so on. |

### Expected input layout

```
<chatbot_input_dir>/
  P001/
    P001_baseline_chatgpt.zip          # ChatGPT export (or loose conversations*.json)
    P001_baseline_claude.zip           # Claude export: "claude" must be in the file name
    P001_month3_copilot.csv            # Copilot export: "copilot" must be in the file name
  P002/
    ...

<google_takeout_input_dir>/
  P001/                                # first folder level = participant (see folder_regex)
    baseline/takeout-...-google.zip    # timepoint is matched against folders + file name
  P001_month3/takeout-google.zip       # also fine with folder_regex '^([A-Za-z0-9]+)'
```

The timepoint must be recognisable from each file name (or, for Takeout, its
path) using your `timepoints` patterns. ChatGPT/Claude/Copilot files that
match no pattern stop the parser with an error, and unmatched Takeout ZIPs are
reported as failed. Nothing is silently mislabeled.

The ChatGPT parser skips files whose names contain `claude`, `copilot` or
`google` (`parsing.chatgpt.exclude_filename_keywords`), so keep those words in
the other platforms' file names.

---

## Running the pipeline

Run the steps in order from the repo root. Each step skips work that is already
done, according to the `overwrite` settings in the config.

```bash
python scripts/01a_parse_chatgpt.py
```

```bash
python scripts/01b_parse_claude.py
```

```bash
python scripts/01c_parse_copilot.py
```

```bash
python scripts/01d_parse_google_takeout.py
```

```bash
python scripts/02_merge_participant_logs.py
```

```bash
python scripts/03_translate_batch.py --conversation-col conversation_id --text-col content --role-col role --platform-col platform --order-col order_timestamp_unix --model-dir /path/to/model_cache --device cuda --skip-existing
```

Steps 1a–1d are independent of each other; run only the ones for platforms you
have. On a SLURM cluster, see `examples/run_translation_slurm.sh` for step 3.

To try parser changes on one participant's Takeout data before a full batch
(this always overwrites that participant's output):

```bash
python scripts/01d_parse_google_takeout.py --participant P001
```

To inspect a single Takeout ZIP without any config:

```bash
python -m chatbot_pipeline.google_takeout /path/to/takeout.zip -v
```

### What each step writes

| Step | Output |
|---|---|
| 1a–1c | `<chatbot_input_dir>/<id>/<id>_<timepoint>_<platform>_{conversations,metadata}.csv` | 
| 1a–1d | `<entity_map_dir or chatbot_input_dir>/<id>/entity_map.json` |
| 1c | `<entity_map_dir or chatbot_input_dir>/<id>/copilot_conversation_ids.json` | 
| 1a–1c | `<deidentified_output_dir>/<id>/<id>_<timepoint>_<platform>_{conversations,metadata}_deidentified.csv` | 
| 1d | `<google_output_dir>/<id>/<timepoint>/<id>_<timepoint>_{gemini,ai_mode}_{conversations,metadata}.csv`, activity logs (`url` blanked), `*-turns.json`, run logs, `*_google-takeout_done.json` marker |
| 2 | `<deidentified_output_dir>/<id>/<id>_merged.csv` |
| 3 | `<deidentified_output_dir>/<id>/<id>_merged_translated.csv` | 

Platform values in file names and in the merged `platform` column are `gpt`,
`claude`, `copilot`, `gemini` and `ai_mode`.

### Merged file schema (step 2)

One row per message, sorted oldest first. Rows with no usable timestamp go
last. Ties on timestamp are broken by role (user before assistant). Shared
columns:

- `conversation_id`, `conversation_title`, `message_id`, `role`
  (`user` / `assistant` / ...), `content`
- `timestamp_unix`, `timestamp_datetime`, `conversation_created_unix`,
  `conversation_created_datetime`
- Added by the merge: `timepoint`, `platform`, `source_file`,
  `order_timestamp_unix` (message time, falling back to conversation creation
  time), `used_fallback_timestamp`, `order_timestamp_utc_iso`

Platform-specific columns are kept and left blank for other platforms, for
example `model_slug`, `has_image` and `is_current_branch` (ChatGPT), `has_attachment` and
`content_block_types` (Claude), `timestamp_utc` and `tz_label` (Gemini / AI
Mode).

Step 3 adds `detected_language`, `qwen_detected_language`,
`language_confidence`, `escalated_via_response`, `needs_translation`,
`translation_failed` and `content_en`. See the docstring of
`chatbot_pipeline/translation.py`.

---

## De-identification

`chatbot_pipeline/deidentify.py` replaces detected entities with consistent
labels (`PERSON1`, `EMAIL_ADDRESS2`, ...), stored in an entity map so that
the same name gets the same label across files and runs. Use
`debug_analyze("some text")` to see what was detected, the score, and whether
it would be redacted under your thresholds.

All of these are set in the config under `deidentification`:

- **`entity_score_thresholds`**: the minimum score per entity type. Each
  default sits at the score that recognizer gives a plain match, so strong
  detections are redacted on their own:

  | Entity | Default | Redacted when |
  |---|---|---|
  | `PERSON` | 0.85 | any spaCy name detection |
  | `EMAIL_ADDRESS` | 0.5 | any valid email |
  | `PHONE_NUMBER` | 0.4 | any phone-number match |
  | `CREDIT_CARD` | 0.3 | any number passing the checksum |
  | `IP_ADDRESS` | 0.6 | any IPv4/IPv6 address |
  | `US_SSN`, `US_ITIN`, `US_BANK_NUMBER`, `US_PASSPORT` | 0.4 | typical format or a cue word nearby ("SSN", "account", "passport", ...) |
  | `US_DRIVER_LICENSE` | 0.6 | a cue word nearby ("license", "DL", ...) |
  | `STREET_ADDRESS` | 0.4 | a street address ("123 Main St, Apt 4B, Springfield, IL 62704"), P.O. box, "City, ST 12345", or Spanish-style "Calle Mayor 12"; a bare ZIP code only with a cue word ("zip", "address", ...) |

  `STREET_ADDRESS` is this pipeline's own regex recognizer, because Presidio
  has none. Street names must be capitalized (or ordinals like "42nd"), so
  phrases like "5 miles on the main road" are not taken as addresses.

  The weak ID recognizers are held back so that bare numbers ("I walked
  12345678 steps") are not redacted. Raise a value for fewer false positives,
  lower it for more recall, and use `null` to fall back to `score_threshold`.
- **`score_threshold`** (default 0.5): used for entity types with no
  per-entity value.
- **`languages`**: one spaCy model per language. Use `en_core_web_lg` or
  `en_core_web_trf` for better English recall. Add for example
  `{lang_code: es, spacy_model: es_core_news_sm}` for Spanish text: each text
  is then analyzed once per language and the results are combined.
  Overlapping detections are resolved (the longest span wins, then the highest
  score).
- **`entity_types`**, **`protected_terms`** / **`extra_protected_terms`**:
  what to detect, and terms never to redact. The default protected terms are
  pronouns and crisis-line terms such as "988", which the recognizers would
  otherwise sometimes flag.

URLs are deliberately left untouched so they don't trigger false positives.


## Use of Large Language Models

The authors used variants of Anthropic’s Claude models (Sonnet 4 and 5 series, Opus 4 and 5 series) for developing and documenting analysis code. 