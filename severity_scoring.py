"""
severity_scoring.py
Builds a continuous dysarthria severity index for TORGO speakers from
Frenchay Dysarthria Assessment (FDA) intelligibility sub-scores, and maps
that continuous index onto Whisper decoding parameters -- replacing a fixed
mild/moderate/severe bucket system with something that actually reflects
what's in the data (continuous 0-8 ratings, not discrete categories).

Workflow:
  1. Manually transcribe each dysarthric speaker's FDA "Intelligibility"
     sub-scores (Words, Sentences, Conversation -- each rated 0-8, where
     8 = normal function) from their Notes/ folder into
     severity_scores_template.csv.
  2. This module converts those raw scores into a single continuous
     severity_index in [0, 1], where 0 = no impairment, 1 = most severe.
  3. Whisper decode parameters are linearly interpolated between a
     "mild-extreme" and "severe-extreme" setting as a function of that
     index, instead of picking from 3 fixed buckets.

If instead you transcribe all 28 Frenchay dimensions (approach 1) rather
than just the 3 Intelligibility ones, add the extra columns to the CSV and
extend DEFAULT_WEIGHTS / compute_severity_index accordingly -- the rest of
this module doesn't need to change.
"""

import csv
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Step A: load raw FDA intelligibility sub-scores
# ---------------------------------------------------------------------------

# The Frenchay scale's 5 lettered descriptors anchor the EVEN numbers on the
# 0-8 scale. The clinician marks a slash between two letters (e.g. "d/e")
# when the behavior sits between two descriptors -- this is a DEFINED score
# (the odd number between them), not an ambiguous or missing value.
LETTER_TO_SCORE = {
    "a": 8.0, "a/b": 7.0,
    "b": 6.0, "b/c": 5.0,
    "c": 4.0, "c/d": 3.0,
    "d": 2.0, "d/e": 1.0,
    "e": 0.0,
}

# Markers that mean the task genuinely could not be assessed (e.g. fatigue,
# poor breath control preventing task completion -- noted in the TORGO paper
# itself). These are true missing data, NOT a score, and must not be guessed.
MISSING_MARKERS = {"", "n/a", "na", "nt", "not tested", "unable", "untestable", "-"}


def parse_score(raw: str):
    """
    Parses a single Frenchay cell into a float score, or None if it's
    genuinely missing/untestable. Accepts:
      - a plain number ("6", "6.0")
      - a single letter grade ("d")
      - a slash between two adjacent letters ("d/e") -- a defined
        intermediate score, not ambiguity
      - missing-data markers (see MISSING_MARKERS) -> returns None
    Raises ValueError on anything else, so a genuine typo gets caught rather
    than silently mis-scored.
    """
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned in MISSING_MARKERS:
        return None
    if cleaned in LETTER_TO_SCORE:
        return LETTER_TO_SCORE[cleaned]
    try:
        return float(cleaned)
    except ValueError:
        raise ValueError(
            f"Unrecognized Frenchay score '{raw}'. Expected a number 0-8, "
            f"a letter grade (a-e), a slash grade (e.g. 'd/e'), or a missing "
            f"marker ({sorted(MISSING_MARKERS)})."
        )


def load_severity_scores(csv_path: str) -> dict:
    """
    Expects a CSV with columns:
        speaker_id, intelligibility_words, intelligibility_sentences,
        intelligibility_conversation
    Cells may be numeric (0-8), letter grades (a-e), slash grades (d/e),
    or a missing marker. A speaker with ALL THREE dimensions missing is
    skipped entirely; a speaker with SOME dimensions missing is kept, with
    compute_severity_index() reweighting over whatever is available.
    """
    scores = {}
    # utf-8-sig strips the BOM Excel adds when saving CSVs, which would
    # otherwise glue itself onto the first header (e.g. '\ufeffspeaker_id')
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {
                "words": parse_score(row["intelligibility_words"]),
                "sentences": parse_score(row["intelligibility_sentences"]),
                "conversation": parse_score(row["intelligibility_conversation"]),
            }
            available = {k: v for k, v in parsed.items() if v is not None}
            if not available:
                continue  # nothing usable for this speaker yet -- skip
            scores[row["speaker_id"]] = parsed  # keep None entries as markers
    return scores


# ---------------------------------------------------------------------------
# Step B: convert raw scores into a single continuous severity index
# ---------------------------------------------------------------------------

# Conversation intelligibility is weighted most heavily since it's the
# closest proxy to real-world/spontaneous speech difficulty; isolated-word
# intelligibility (closed-set) is the least representative of continuous
# speech recognition difficulty. Adjust these weights if you disagree with
# this reasoning -- there's no single "correct" weighting here.
DEFAULT_WEIGHTS = {"words": 0.2, "sentences": 0.3, "conversation": 0.5}


def compute_severity_index(speaker_scores: dict, weights: dict = None):
    """
    Returns a severity_index in [0, 1]:
        0.0 = no impairment (all sub-scores at max, 8)
        1.0 = maximum impairment (all sub-scores at 0)

    Dimensions with a None value (genuinely untestable, per parse_score) are
    excluded from the weighted average, and the remaining weights are
    renormalized -- so a speaker missing one dimension isn't penalized or
    guessed at, just scored on what's actually available.

    Returns None if every dimension is missing (nothing to compute from).
    """
    weights = weights or DEFAULT_WEIGHTS
    available = {dim: score for dim, score in speaker_scores.items() if score is not None}
    if not available:
        return None

    used_weights = {dim: weights[dim] for dim in available}
    weighted_sum = sum(available[dim] * w for dim, w in used_weights.items())
    total_weight = sum(used_weights.values())
    normalized_raw = weighted_sum / total_weight  # 0-8 scale, higher = better function
    severity_index = 1.0 - (normalized_raw / 8.0)
    return max(0.0, min(1.0, severity_index))


def build_severity_index_table(csv_path: str, weights: dict = None) -> dict:
    """
    Convenience: speaker_id -> severity_index, for every speaker with at
    least one usable dimension. Speakers whose index computed to None
    (all dimensions missing) are left out and reported separately so they
    don't silently disappear.
    """
    raw_scores = load_severity_scores(csv_path)
    table = {}
    skipped = []
    for speaker_id, scores in raw_scores.items():
        index = compute_severity_index(scores, weights)
        if index is None:
            skipped.append(speaker_id)
        else:
            table[speaker_id] = index
    if skipped:
        print(f"NOTE: no usable scores for {skipped} -- excluded from severity table.")
    return table


# ---------------------------------------------------------------------------
# Step C: interpolate Whisper decode parameters continuously by severity
# ---------------------------------------------------------------------------

@dataclass
class DecodeProfile:
    no_speech_threshold: float
    logprob_threshold: float
    compression_ratio_threshold: float
    temperature: tuple


# The two endpoints of interpolation -- same reasoning as the earlier fixed
# mild/severe buckets in severity_adaptive.py, just now used as continuous
# anchor points rather than discrete categories.
MILD_EXTREME = DecodeProfile(
    no_speech_threshold=0.6, logprob_threshold=-1.0,
    compression_ratio_threshold=2.4, temperature=(0.0, 0.2, 0.4),
)
SEVERE_EXTREME = DecodeProfile(
    no_speech_threshold=0.9, logprob_threshold=-1.6,
    compression_ratio_threshold=2.8, temperature=(0.0, 0.2, 0.4, 0.6, 0.8),
)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def get_decode_profile(severity_index: float) -> DecodeProfile:
    """
    severity_index in [0, 1] -- linearly interpolates decode parameters
    between MILD_EXTREME (index=0) and SEVERE_EXTREME (index=1).
    Temperature schedule length is rounded rather than interpolated, since a
    fractional number of fallback attempts isn't meaningful.
    """
    t = max(0.0, min(1.0, severity_index))
    n_temps = round(_lerp(len(MILD_EXTREME.temperature), len(SEVERE_EXTREME.temperature), t))
    temps = tuple(round(i * 0.2, 1) for i in range(max(1, n_temps)))

    return DecodeProfile(
        no_speech_threshold=_lerp(MILD_EXTREME.no_speech_threshold, SEVERE_EXTREME.no_speech_threshold, t),
        logprob_threshold=_lerp(MILD_EXTREME.logprob_threshold, SEVERE_EXTREME.logprob_threshold, t),
        compression_ratio_threshold=_lerp(
            MILD_EXTREME.compression_ratio_threshold, SEVERE_EXTREME.compression_ratio_threshold, t
        ),
        temperature=temps,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build continuous severity index from FDA scores")
    parser.add_argument("csv_path", help="Path to your filled-in severity_scores CSV")
    args = parser.parse_args()

    table = build_severity_index_table(args.csv_path)
    if not table:
        print("No speakers with filled-in scores found -- check the CSV.")
    for speaker_id, index in sorted(table.items(), key=lambda x: x[1]):
        profile = get_decode_profile(index)
        print(f"{speaker_id}: severity_index={index:.3f}  "
              f"no_speech_threshold={profile.no_speech_threshold:.2f}  "
              f"temps={profile.temperature}")
