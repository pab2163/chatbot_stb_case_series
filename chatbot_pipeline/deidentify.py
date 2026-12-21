"""
Deidentification helper for AI chatbot logs.

SETUP (one-time, needs network):
    pip install presidio-analyzer presidio-anonymizer spacy
    python -m spacy download en_core_web_sm
    # plus one model per extra language you configure, e.g.:
    # python -m spacy download es_core_news_sm

After that, this module does not need the network. (One of Presidio's
dependencies, tldextract, may try to fetch a public-suffix list the first
time it runs and quietly falls back to a bundled copy if it can't.)

CONFIGURATION: every setting below (score threshold, per-entity thresholds,
spaCy model(s)/languages, entity types, protected terms) can be set from the
'deidentification' section of the pipeline's YAML config -- see
config.example.yaml -- which the pipeline scripts pass in via configure().
The module-level values below are only the defaults.

NER engine: Presidio's default spaCy-based recognizer (en_core_web_sm) is
used for PERSON detection, rather than a zero-shot model like GLiNER.
Trade-off vs. GLiNER: spaCy misses more informal names (nicknames, lowercase
names, fragments) since it's trained on news-style prose, but it produces
far fewer false positives on non-name tokens (pronouns, crisis-line numbers,
etc.) which was the more urgent problem for this dataset.

IMPORTANT ABOUT SCORING: Presidio's spaCy-based recognizer does not produce
a continuous confidence score per detection. Every PERSON span it finds
gets a fixed base score of 0.85. Presidio's built-in context-aware enhancer
(LemmaContextAwareEnhancer, enabled by default on the AnalyzerEngine) then
boosts that score toward 1.0 *only* if a relevant context word (e.g. "name",
"call", "mr", "ms") appears within a few tokens of the span. There is no
smooth confidence gradient to threshold against otherwise.

Practical implication for SCORE_THRESHOLD:
    - threshold <= 0.85  -> keep every spaCy PERSON detection, context-boosted
                            or not (highest recall, most false positives)
    - 0.85 < threshold <= 1.0 -> keep ONLY detections that got a context
                            boost, i.e. a nearby cue word confirmed it's
                            plausibly a name (much higher precision, lower
                            recall)
    - threshold > 1.0 (effectively) -> nothing will ever pass; do not do this

The defaults set PERSON's threshold (ENTITY_SCORE_THRESHOLDS["PERSON"]) to
0.85, i.e. every spaCy PERSON detection is redacted -- favouring recall,
since a missed name is worse than an over-redacted word in this setting.
If you're seeing too many false positives, raise it toward 0.95 (context-
boosted detections only, which misses most names), add the offending terms
to PROTECTED_TERMS, or use debug_analyze() to see why something triggered.

Note: Presidio's built-in regex+checksum recognizers (CREDIT_CARD, SSN,
US_BANK_NUMBER, etc.) don't depend on the NLP engine, but they DO have their
own base scores, so each entity type gets its own threshold in
ENTITY_SCORE_THRESHOLDS (config: entity_score_thresholds); SCORE_THRESHOLD
is only the fallback for entity types not listed there. The defaults:
  - strong formats are redacted whenever they match: EMAIL_ADDRESS (base
    0.5), PHONE_NUMBER (0.4), IP_ADDRESS (0.6), CREDIT_CARD (0.3 pattern,
    then a checksum check that drops invalid numbers)
  - weak, generic-number formats are redacted only with a nearby cue word
    (context adds ~0.35): US_SSN / US_ITIN / US_BANK_NUMBER / US_PASSPORT at
    0.4 (e.g. "account 123456789" scores 0.4, a bare 123456789 scores 0.05),
    US_DRIVER_LICENSE at 0.6. Lowering these further redacts nearly every
    long number in the text.
  - STREET_ADDRESS is this module's own regex recognizer (Presidio has
    none): street addresses with a street-type word (0.7), P.O. boxes (0.7),
    "City, ST 12345" (0.6) and Spanish-style "Calle X 12" (0.6) are always
    redacted at the 0.4 threshold; a bare 5-digit ZIP (0.05) only with a cue
    word like "zip" or "address".
Use debug_analyze() to see the scores on your own text.

NON-ENGLISH TEXT: LANGUAGES (config: languages) lists one spaCy model per
language code. When more than one is configured, every text is analyzed once
per language and the detections are combined (overlapping spans are resolved
by keeping the longest, then highest-scoring, span). Presidio's context-word
boost uses English cue words, so non-English PERSON hits sit at the 0.85 base
score -- they're kept with the default PERSON threshold of 0.85, but would be
dropped if you raise it.

USAGE:
    from chatbot_pipeline.deidentify import configure, deidentify_dataframe

    configure(entity_score_thresholds={"PERSON": 0.95})   # optional, overrides the defaults below

    df_clean = deidentify_dataframe(df, columns=["message_text"])
    # or multiple columns, sharing one entity map so the same person gets
    # the same label across all of them:
    df_clean = deidentify_dataframe(df, columns=["dm_text", "comment_text"])
"""

import json
import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional, Union

import pandas as pd
import regex
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')

ENTITY_TYPES = [
    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
    "IP_ADDRESS", "US_SSN", "US_BANK_NUMBER", "US_ITIN",
    "US_PASSPORT", "US_DRIVER_LICENSE", "STREET_ADDRESS",
]

# See the module docstring's "IMPORTANT ABOUT SCORING" section before
# changing this. With spaCy's recognizer, 0.85 is the base score for every
# PERSON hit; anything above 0.85 (up to 1.0) requires a context-word boost.
# Fallback threshold for any entity type NOT listed in ENTITY_SCORE_THRESHOLDS.
SCORE_THRESHOLD = 0.5

# Per-entity-type thresholds (take precedence over SCORE_THRESHOLD). See the
# module docstring for the base score each recognizer produces.
DEFAULT_ENTITY_SCORE_THRESHOLDS = {
    "PERSON": 0.85,             # every spaCy PERSON detection
    "EMAIL_ADDRESS": 0.5,       # every email match
    "PHONE_NUMBER": 0.4,        # every phone-number match
    "CREDIT_CARD": 0.3,         # every checksum-valid card number
    "IP_ADDRESS": 0.6,          # every IPv4/IPv6 match
    "US_SSN": 0.4,              # strong SSN format, or weak format + cue word ("ssn", "social")
    "US_ITIN": 0.4,             # strong ITIN format, or weak format + cue word
    "US_BANK_NUMBER": 0.4,      # only with a cue word ("account", "bank", ...)
    "US_PASSPORT": 0.4,         # only with a cue word ("passport", ...)
    "US_DRIVER_LICENSE": 0.6,   # only with a cue word ("license", "driver", ...)
    "STREET_ADDRESS": 0.4,      # street addresses, P.O. boxes, "City, ST 12345";
                                # bare ZIP codes only with a cue word ("zip", "address", ...)
}
ENTITY_SCORE_THRESHOLDS: dict = dict(DEFAULT_ENTITY_SCORE_THRESHOLDS)

# Terms that must NEVER be redacted, regardless of what a recognizer flags.
# Even with spaCy (instead of GLiNER) this is still worth keeping: spaCy's
# NER occasionally mislabels capitalized pronouns/sentence-initial words as
# PERSON, and context-boosting can drag crisis-line numbers etc. across the
# threshold if a cue word like "call" sits nearby. Extend this set (config:
# extra_protected_terms) for any other terms you find getting swept in.
# Matching is case-insensitive; keep entries lowercase.
DEFAULT_PROTECTED_TERMS = {
    # pronouns / indefinite pronouns
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "someone", "somebody", "anyone", "anybody",
    "everyone", "everybody", "no one", "nobody",
    "who", "whom", "whoever",
    # crisis / safety resources
    "988", "911", "988 lifeline", "the 988 lifeline",
    "suicide and crisis lifeline", "crisis text line", "741741",
}
PROTECTED_TERMS = set(DEFAULT_PROTECTED_TERMS)

# One spaCy model per language code. Every model listed must be
# pre-downloaded (see module docstring). The first entry is the primary
# language.
LANGUAGES = [{"lang_code": "en", "spacy_model": "en_core_web_sm"}]


# ---------------------------------------------------------------------------
# Street addresses (custom recognizer -- Presidio has none built in)
# ---------------------------------------------------------------------------
# Regexes, matched case-SENSITIVELY so that street names must be Capitalized
# (or ordinals like 5th / 42nd): this keeps phrases like "5 miles on the main
# road" from being taken as an address. The street-type word itself may be in
# any case ("Main st", "Main ST"). Lower-case addresses ("123 main st") are
# therefore missed -- see the README's Limitations.

_STREET_TYPES = (
    r"Street|St|Avenue|Ave|Av|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|"
    r"Court|Ct|Place|Pl|Terrace|Ter|Parkway|Pkwy|Highway|Hwy|Circle|Cir|"
    r"Square|Sq|Trail|Trl|Plaza|Plz|Alley|Aly|Crescent|Cres|Close|Row|Path|"
    r"Pike|Turnpike|Tpke|Expressway|Expy|Freeway|Fwy|Loop|Run|Walk|Point|Pt|"
    r"Heights|Hts|Gardens|Gdns|Grove|Grv|Park|Commons|Crossing|Xing|Mews"
)
_DIRECTION = r"(?:[NSEW]|North|South|East|West|N\.?E|N\.?W|S\.?E|S\.?W)\.?"
_NAME_WORD = r"(?:[A-Z][A-Za-z'\-]*\.?|\d+(?i:st|nd|rd|th))"
_UNIT = r"(?:,?\s+(?i:apt|apartment|unit|suite|ste|fl|floor|rm|room|#)\.?\s*#?\s*[A-Za-z0-9\-]+)"
_US_STATES = (
    r"AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|"
    r"MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|"
    r"WV|WI|WY|PR"
)
_CITY_STATE_ZIP = (
    rf"(?:,?\s+[A-Z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]*){{0,3}},?\s+(?:{_US_STATES})"
    rf"(?:\s+\d{{5}}(?:-\d{{4}})?)?)"
)

STREET_ADDRESS_PATTERNS = [
    # 123 Main St / 4500 N. Martin Luther King Jr Blvd, Apt 4B, Springfield, IL 62704
    (
        "street_address_us",
        rf"\b\d{{1,6}}[A-Za-z]?(?:-\d{{1,5}})?\s+(?:{_DIRECTION}\s+)?"
        rf"(?:{_NAME_WORD}\s+){{1,5}}(?i:{_STREET_TYPES})\b\.?"
        rf"(?:\s+{_DIRECTION}(?![A-Za-z]))?{_UNIT}?{_CITY_STATE_ZIP}?",
        0.7,
    ),
    # P.O. Box 1234
    ("po_box", r"\b(?i:p\.?\s?o\.?\s?box|post\s+office\s+box)\s+\d{1,7}\b", 0.7),
    # Springfield, IL 62704  (city + state + ZIP, no street)
    (
        "city_state_zip",
        rf"\b[A-Z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]*){{0,3}},\s+(?:{_US_STATES})\s+\d{{5}}(?:-\d{{4}})?\b",
        0.6,
    ),
    # Spanish-style: Calle Mayor 12 / Avenida de la Reforma 222, piso 3
    (
        "street_address_es",
        r"\b(?i:calle|c/|avenida|avda\.?|av\.|carrera|cra\.?|paseo|plaza|camino|"
        r"carretera|ctra\.?|pasaje|rua|rúa|travesía|ronda)\s+"
        r"(?:(?:de|del|la|las|los|el|y)\s+|[A-ZÁÉÍÓÚÑ0-9][\wÁÉÍÓÚÑáéíóúñ'\-]*\.?\s+){1,6}"
        r"(?:n(?:o|º|°)\.?\s*)?#?\d{1,5}[A-Za-z]?\b",
        0.6,
    ),
    # Bare ZIP code: only redacted with a nearby cue word ("zip", "postal", ...)
    ("zip_code", r"\b\d{5}(?:-\d{4})?\b", 0.05),
]

# Cue words. Only the bare-ZIP pattern depends on them (0.05 + ~0.35 boost
# clears the 0.4 threshold); the other patterns are redacted without them.
# Kept narrow so ordinary 5-digit numbers aren't swept in.
STREET_ADDRESS_CONTEXT = [
    "address", "zip", "zipcode", "postal", "postcode", "mailing", "shipping",
    "dirección", "direccion", "código", "codigo",
]


def _street_address_recognizers(language_codes: List[str]) -> list:
    """One STREET_ADDRESS PatternRecognizer per configured language (Presidio
    only applies a recognizer to texts analyzed in its own language)."""
    patterns = [Pattern(name=n, regex=r, score=s) for n, r, s in STREET_ADDRESS_PATTERNS]
    return [
        PatternRecognizer(
            supported_entity="STREET_ADDRESS",
            name=f"StreetAddressRecognizer_{code}",
            supported_language=code,
            patterns=patterns,
            context=STREET_ADDRESS_CONTEXT,
            # Case-sensitive on purpose (see the comment above _STREET_TYPES).
            global_regex_flags=regex.MULTILINE,
        )
        for code in language_codes
    ]


# ---------------------------------------------------------------------------
# Analyzer (built once, reused across every call/column/row)
# ---------------------------------------------------------------------------

_analyzer: Optional[AnalyzerEngine] = None


def configure(
    score_threshold: Optional[float] = None,
    entity_score_thresholds: Optional[dict] = None,
    languages: Optional[list] = None,
    entity_types: Optional[list] = None,
    protected_terms: Optional[list] = None,
    extra_protected_terms: Optional[list] = None,
) -> None:
    """
    Override this module's defaults. Any argument left as None keeps the
    current value. Called by the pipeline scripts with the 'deidentification'
    section of the YAML config (see chatbot_pipeline.config).

    score_threshold         fallback minimum score for entity types without their own threshold
    entity_score_thresholds {ENTITY_TYPE: threshold}, MERGED over the defaults
                            (DEFAULT_ENTITY_SCORE_THRESHOLDS); set an entry to
                            null to fall back to score_threshold for that type
    languages               [{"lang_code": "en", "spacy_model": "en_core_web_sm"}, ...]
    entity_types            Presidio entity types to detect
    protected_terms         REPLACES the default never-redact list
    extra_protected_terms   ADDED to the (default or replaced) never-redact list
    """
    global SCORE_THRESHOLD, ENTITY_SCORE_THRESHOLDS, LANGUAGES, ENTITY_TYPES
    global PROTECTED_TERMS, _analyzer

    if score_threshold is not None:
        SCORE_THRESHOLD = float(score_threshold)
    if entity_score_thresholds is not None:
        merged = dict(DEFAULT_ENTITY_SCORE_THRESHOLDS)
        for k, v in entity_score_thresholds.items():
            if v is None:
                merged.pop(k, None)
            else:
                merged[k] = float(v)
        ENTITY_SCORE_THRESHOLDS = merged
    if entity_types is not None:
        ENTITY_TYPES = list(entity_types)
    if languages is not None:
        new_languages = [
            {"lang_code": l["lang_code"], "spacy_model": l["spacy_model"]} for l in languages
        ]
        if new_languages != LANGUAGES:
            LANGUAGES = new_languages
            _analyzer = None  # rebuild with the new model(s) on next use
    if protected_terms is not None:
        PROTECTED_TERMS = {str(t).lower() for t in protected_terms}
    if extra_protected_terms:
        PROTECTED_TERMS = set(PROTECTED_TERMS) | {str(t).lower() for t in extra_protected_terms}


def _language_codes() -> List[str]:
    return [l["lang_code"] for l in LANGUAGES]


def get_analyzer() -> AnalyzerEngine:
    """
    Build (once, lazily) and return a Presidio AnalyzerEngine.

    Uses Presidio's default spaCy-based recognizer for PERSON/name detection
    (one spaCy model per configured language -- see LANGUAGES), plus
    Presidio's built-in regex+checksum recognizers (EMAIL_ADDRESS,
    PHONE_NUMBER, CREDIT_CARD, SSN, etc.), which don't depend on the NLP
    engine at all.

    Does NOT download anything at call time. If a spaCy model is missing,
    this raises rather than silently falling back or reaching out to the
    network.
    """
    global _analyzer
    if _analyzer is None:
        nlp_configuration = {
            "nlp_engine_name": "spacy",
            "models": [
                {"lang_code": l["lang_code"], "model_name": l["spacy_model"]} for l in LANGUAGES
            ],
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=nlp_configuration).create_engine()
        codes = _language_codes()
        # Default registry registers the spaCy-based recognizer for PERSON
        # (among other entities) for each language; AnalyzerEngine applies
        # the built-in context-aware score enhancer -- no extra
        # registration needed here.
        registry = RecognizerRegistry(supported_languages=codes)
        registry.load_predefined_recognizers(languages=codes, nlp_engine=nlp_engine)
        # Presidio has no street-address recognizer; add our own.
        for recognizer in _street_address_recognizers(codes):
            registry.add_recognizer(recognizer)
        analyzer = AnalyzerEngine(
            registry=registry, nlp_engine=nlp_engine, supported_languages=codes,
        )
        _analyzer = analyzer
    return _analyzer


def _threshold_for(entity_type: str, score_threshold: Optional[float] = None) -> float:
    """
    A per-call score_threshold (deidentify_dataframe(score_threshold=...))
    applies to every entity type for that call; otherwise the entity's own
    threshold, else the global SCORE_THRESHOLD fallback.
    """
    if score_threshold is not None:
        return score_threshold
    if entity_type in ENTITY_SCORE_THRESHOLDS:
        return ENTITY_SCORE_THRESHOLDS[entity_type]
    return SCORE_THRESHOLD


def _resolve_overlaps(results: list) -> list:
    """
    Overlapping detections (two recognizers, or two languages, flagging the
    same or overlapping text) would garble the text if each were replaced
    in turn. Keep the longest span (then the highest score) and drop
    anything overlapping it.
    """
    ordered = sorted(results, key=lambda r: (-(r.end - r.start), -r.score, r.start))
    kept = []
    for r in ordered:
        if all(r.end <= k.start or r.start >= k.end for k in kept):
            kept.append(r)
    return kept


# ---------------------------------------------------------------------------
# Entity labeling
# ---------------------------------------------------------------------------

def consistent_label(entity_type: str, entity_text: str, entity_map: dict) -> str:
    """
    Return a consistent positional label (e.g. PERSON1, PERSON2) for a given
    entity type + text value, creating a new entry on first sight.

    Matching is case-insensitive: "Eric", "ERIC", and "eric" all map to the
    same label.
    """
    key = f"{entity_type}:{entity_text.lower()}"
    if key not in entity_map:
        same_type = [k for k in entity_map if k.startswith(f"{entity_type}:")]
        entity_map[key] = f"{entity_type.upper()}{len(same_type) + 1}"
    return entity_map[key]


def _is_protected(entity_text: str, protected_terms: set) -> bool:
    """
    True if this span should never be redacted, regardless of what a
    recognizer flagged it as (pronouns, crisis-line numbers, etc.).
    """
    normalized = entity_text.strip().strip('.,!?;:"\'').lower()
    if normalized in protected_terms:
        return True
    # Also catch multi-word spans made entirely of protected words, e.g.
    # a recognizer grabbing "you and I" as one span.
    words = normalized.split()
    if words and all(w in protected_terms for w in words):
        return True
    return False


def _deidentify_text(
    text: str,
    analyzer: AnalyzerEngine,
    entity_map: dict,
    protected_terms: Optional[Iterable[str]] = None,
    score_threshold: Optional[float] = None,
) -> str:
    """Deidentify a single string, given a live analyzer and mutable entity_map."""
    # Temporarily swap out URLs so Presidio doesn't false-positive on them
    url_placeholders = {}

    def replace_url(match):
        placeholder = f"__URL_{len(url_placeholders)}__"
        url_placeholders[placeholder] = match.group(0)
        return placeholder

    if protected_terms is None:
        protected_terms = PROTECTED_TERMS

    text_for_analysis = URL_PATTERN.sub(replace_url, text)

    # Ask Presidio for everything at or above the LOWEST threshold in play,
    # then apply each entity type's own threshold below.
    if score_threshold is not None:
        min_threshold = score_threshold
    else:
        min_threshold = min([SCORE_THRESHOLD, *ENTITY_SCORE_THRESHOLDS.values()])

    results = []
    for lang_code in _language_codes():
        results.extend(analyzer.analyze(
            text=text_for_analysis,
            language=lang_code,
            entities=ENTITY_TYPES,
            score_threshold=min_threshold,
        ))
    results = [r for r in results if r.score >= _threshold_for(r.entity_type, score_threshold)]
    results = _resolve_overlaps(results)

    # Right-to-left so earlier offsets stay valid after substitution
    results = sorted(results, key=lambda r: r.start, reverse=True)
    new_text = text_for_analysis
    for result in results:
        original = text_for_analysis[result.start:result.end]
        if _is_protected(original, protected_terms):
            continue
        label = consistent_label(result.entity_type, original.lower(), entity_map)
        new_text = new_text[:result.start] + label + new_text[result.end:]

    for placeholder, url in url_placeholders.items():
        new_text = new_text.replace(placeholder, url)

    return new_text


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def deidentify_dataframe(
    df: pd.DataFrame,
    columns: Union[str, List[str]],
    entity_map_path: str = "entity_map.json",
    suffix: str = "_deidentified",
    protected_terms: Optional[set] = None,
    logger: Optional[logging.Logger] = None,
    score_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Deidentify one or more text columns in a DataFrame.

    A single AnalyzerEngine and a single entity_map are shared across every
    column and every row passed in (and, if entity_map_path already exists
    on disk, across previous runs too) -- so the same person gets the same
    label (PERSON1, EMAIL_ADDRESS2, ...) everywhere.

    Parameters
    ----------
    df : pd.DataFrame
    columns : str or list[str]
        Column name(s) to deidentify.
    entity_map_path : str
        JSON file used to persist/share entity labels across calls. Created
        if it doesn't exist; updated after processing.
    suffix : str
        Appended to each column name for the new output column,
        e.g. "text" -> "text_deidentified".
    protected_terms : set, optional
        Terms that should never be redacted (pronouns, crisis line numbers,
        etc.), lowercased. Defaults to PROTECTED_TERMS above; pass your own
        set (e.g. PROTECTED_TERMS | {"your org's extra terms"}) to extend it.
    logger : logging.Logger, optional
    score_threshold : float, optional
        If given, used as the threshold for EVERY entity type for this call
        only, instead of the per-entity thresholds / SCORE_THRESHOLD set via
        configure() or the YAML config.

    Returns
    -------
    pd.DataFrame
        A copy of df with new "<col><suffix>" columns added.
        Original columns are left untouched.
    """
    log = logger or logging.getLogger(__name__)
    terms = protected_terms if protected_terms is not None else PROTECTED_TERMS

    if isinstance(columns, str):
        columns = [columns]

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in dataframe: {missing}")

    analyzer = get_analyzer()

    entity_map_path = Path(entity_map_path)
    entity_map = {}
    if entity_map_path.exists():
        with open(entity_map_path, "r") as f:
            entity_map = json.load(f)

    df = df.copy()
    for column_name in columns:
        new_col = [
            _deidentify_text(raw_text, analyzer, entity_map, terms, score_threshold)
            for raw_text in df[column_name].fillna("").astype(str)
        ]
        df[column_name + suffix] = new_col
        log.debug(f"deidentify_dataframe: processed {len(new_col)} rows in '{column_name}'.")

    with open(entity_map_path, "w") as f:
        json.dump(entity_map, f, indent=2)

    return df


def debug_analyze(text: str) -> None:
    """
    Print every span a recognizer flagged, with entity type, score, and
    (where available) recognition_metadata -- so you can see exactly which
    recognizer is responsible for a given redaction instead of guessing.
    Also useful for seeing whether a PERSON hit is sitting at the base 0.85
    (no context boost) or has been pushed toward 1.0 by a nearby cue word.

    Run this on any string that's getting over-redacted, e.g.:
        debug_analyze("The suicide crisis hotline is 988.")
    """
    analyzer = get_analyzer()
    any_found = False
    for lang_code in _language_codes():
        results = analyzer.analyze(
            text=text, language=lang_code, entities=ENTITY_TYPES, score_threshold=0.0,
        )
        for r in sorted(results, key=lambda x: x.start):
            any_found = True
            span = text[r.start:r.end]
            recognizer_name = r.recognition_metadata.get(
                "recognizer_name", "unknown"
            ) if r.recognition_metadata else "unknown"
            kept = r.score >= _threshold_for(r.entity_type)
            print(f"[{lang_code}] {r.entity_type:15s} score={r.score:.2f}  "
                  f"threshold={_threshold_for(r.entity_type):.2f} {'REDACT' if kept else 'keep  '}  "
                  f"recognizer={recognizer_name:20s}  text={span!r}")
    if not any_found:
        print("No entities flagged.")


if __name__ == "__main__":
    # Quick smoke test
    sample = pd.DataFrame({
        "text": [
            "Hi, this is Eric, reach me at eric@example.com or see https://eric.dev",
            "ERIC called again, his number is 555-123-4567.",
            "If you are in crisis, please call or text 988.",
            "I told someone about it and they said to call 988.",
        ]
    })
    result = deidentify_dataframe(sample, columns="text", entity_map_path="entity_map_test.json")
    print(result[["text", "text_deidentified"]].to_string())