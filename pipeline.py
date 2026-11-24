"""
pipeline.py
End-to-end preprocessing + transcription pipeline for dysarthric speech,
combining the three methods:

  1. Voice Activity Detection    -> trim edge silence      (vad_trim.py)
  2. Time-stretch normalization  -> normalize speaking rate (time_stretch_normalize.py)
  3. Severity-adaptive decoding  -> severity-specific decode profile (severity_adaptive.py)

Usage:
    python pipeline.py --wav path/to/utterance.wav --speaker F03 \\
        --transcript "the quick brown fox" [--severity_csv severity_scores.csv]

--target_rate defaults to the mean control-speaker rate computed from
TORGO's control speakers (see build_control_rate_reference()).
"""

import argparse
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import whisper

from vad_trim import load_vad_model, trim_edges_only
from time_stretch_normalize import (normalize_tempo, build_control_rate_reference,
                                    clean_prompt, DEFAULT_CONTROL_ROOT)
from severity_adaptive import transcribe_with_severity_profile, lookup_severity, SEVERITY_PROFILES
from severity_scoring import build_severity_index_table, get_decode_profile

DEFAULT_SEED = 42


def set_deterministic_seed(seed: int = DEFAULT_SEED):
    """
    openai-whisper falls back to TEMPERATURE-BASED SAMPLING (not greedy
    decoding) whenever its first-pass output fails quality checks
    (compression_ratio_threshold / logprob_threshold) -- and without a fixed
    seed, that sampling draws from whatever random state the process happens
    to be in, which differs run to run. Concretely: the exact same audio
    file, transcribed twice with nothing else changed, can legitimately
    produce two different transcriptions and two different WER numbers.

    Call this immediately before EVERY transcribe() call (not just once at
    the top of a script) so each call starts from the same RNG state --
    otherwise the first transcribe() call in a run consumes some of the RNG
    state, shifting what the second call sees even with a seed set earlier.
    This makes pipeline output reproducible, and makes baseline-vs-pipeline
    WER comparisons apples-to-apples rather than partly measuring decoding
    noise.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_pipeline(wav_path: str, speaker_id: str, transcript_for_rate_est: str,
                  target_rate_wps: float, whisper_model_size: str = "small",
                  severity_csv: str = None, seed: int = DEFAULT_SEED,
                  use_vad: bool = True, use_stretch: bool = True, use_severity: bool = True,
                  model=None, vad_model=None, vad_get_speech_timestamps=None) -> str:
    """
    use_vad / use_stretch / use_severity: toggle each of the three methods
    independently -- used for ablation (see eval_compare.py's --ablation
    mode), which needs to isolate each step's individual contribution rather
    than only measuring "all three together vs. nothing." With all three
    False, this reduces to exactly Whisper's own default behavior on the
    untouched file -- i.e. the same thing eval_compare.py's baseline
    measures, so baseline is really just run_pipeline(..., False, False,
    False) rather than a separately maintained code path that could drift
    out of sync with it.

    model / vad_model / vad_get_speech_timestamps: pass already-loaded
    instances to avoid reloading Whisper/Silero from scratch on every call
    -- matters a lot when this is called many times in a loop (e.g. once
    per ablation condition per utterance in eval_compare.py).
    """
    tmp_dir = Path(tempfile.mkdtemp())
    current_path = wav_path

    # Step 1: VAD -- trim edge silence only (internal pauses preserved)
    if use_vad:
        if vad_model is None or vad_get_speech_timestamps is None:
            vad_model, vad_get_speech_timestamps = load_vad_model()
        trimmed_path = tmp_dir / "trimmed.wav"
        trim_edges_only(current_path, str(trimmed_path), vad_model, vad_get_speech_timestamps)
        current_path = str(trimmed_path)

    # Step 2: time-stretch normalization toward a control-speaker reference rate
    if use_stretch:
        stretched_path = tmp_dir / "stretched.wav"
        factor = normalize_tempo(current_path, str(stretched_path),
                                  transcript_for_rate_est, target_rate_wps)
        print(f"Applied tempo stretch factor: {factor:.3f}")
        current_path = str(stretched_path)

    # Step 3: severity-adaptive decoding.
    # Preferred path: continuous severity index from transcribed Frenchay
    # scores (severity_scoring.py). Falls back to the categorical
    # mild/moderate/severe profile (severity_adaptive.py) only if no CSV
    # of transcribed scores is given, or the speaker isn't in it yet.
    # profile=None (use_severity=False) means "use Whisper's own defaults,
    # no override" -- see transcribe_with_severity_profile.
    profile = None
    if use_severity:
        if severity_csv:
            severity_table = build_severity_index_table(severity_csv)
        else:
            severity_table = {}

        if speaker_id in severity_table:
            severity_index = severity_table[speaker_id]
            profile = get_decode_profile(severity_index)
            print(f"Speaker {speaker_id} severity_index={severity_index:.3f} (from {severity_csv})")
        else:
            severity_label = lookup_severity(speaker_id)
            profile = SEVERITY_PROFILES[severity_label]
            print(f"Speaker {speaker_id} -> categorical fallback severity: {severity_label} "
                  f"(no transcribed score found -- see severity_scores.csv)")

    if model is None:
        model = whisper.load_model(whisper_model_size)
    set_deterministic_seed(seed)  # see set_deterministic_seed() docstring -- must be right before the call
    result = transcribe_with_severity_profile(model, current_path, profile)

    return result["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--speaker", required=True, help="TORGO speaker ID, e.g. F03")
    parser.add_argument("--transcript", required=True,
                         help="Ground-truth prompt text, used only for rate estimation")
    parser.add_argument("--target_rate", type=float, default=None,
                         help="Target words/sec. Omit to compute it from TORGO's "
                              "control speakers under --control_root")
    parser.add_argument("--control_root", default=DEFAULT_CONTROL_ROOT,
                         help="TORGO root used to compute --target_rate when omitted")
    parser.add_argument("--model", default="small")
    parser.add_argument("--severity_csv", default=None,
                         help="Path to your filled-in severity_scores.csv "
                              "(omit to use the categorical fallback)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                         help="Random seed for reproducible Whisper decoding (see set_deterministic_seed)")
    parser.add_argument("--methods", default="vad,stretch,severity",
                         help="Comma-separated subset of {vad,stretch,severity} to enable, "
                              "or 'none' for raw Whisper. E.g. --methods vad,stretch")
    args = parser.parse_args()

    enabled = {m.strip() for m in args.methods.split(",") if m.strip()} - {"none"}
    unknown = enabled - {"vad", "stretch", "severity"}
    if unknown:
        parser.error(f"unknown --methods entries: {sorted(unknown)}")

    transcript = clean_prompt(args.transcript)
    if not transcript:
        parser.error(f"--transcript {args.transcript!r} has no spoken words to estimate "
                     f"rate from (instruction, image, or 'xxx' prompt)")

    target_rate = args.target_rate
    if target_rate is None:
        target_rate = build_control_rate_reference(args.control_root)
    print(f"Target rate: {target_rate:.3f} wps")

    text = run_pipeline(args.wav, args.speaker, transcript, target_rate,
                         args.model, args.severity_csv, args.seed,
                         use_vad="vad" in enabled,
                         use_stretch="stretch" in enabled,
                         use_severity="severity" in enabled)
    print("\nFinal transcription:")
    print(text)