"""
eval_compare.py
Quantifies whether the preprocessing pipeline actually improves recognition,
by comparing Word Error Rate (WER) of:
  (a) raw Whisper directly on the untouched TORGO .wav file
  (b) Whisper on the pipeline's preprocessed output
both against the known TORGO prompt transcript.

Requirements: jiwer (pip install jiwer), plus everything pipeline.py needs.

Usage:
    python eval_compare.py --torgo_dir /path/to/TORGO/F03/Session1 \\
        --speaker F03 --model tiny --limit 20 [--severity_csv severity_scores_template.csv]

--target_rate defaults to the mean control-speaker rate computed from
TORGO's control speakers (see build_control_rate_reference()).
"""

import argparse
import statistics
from pathlib import Path

import whisper
import jiwer

from pipeline import run_pipeline, set_deterministic_seed, DEFAULT_SEED
from vad_trim import load_vad_model
from time_stretch_normalize import (build_control_rate_reference, clean_prompt,
                                    DEFAULT_CONTROL_ROOT, MIN_WORDS_FOR_STRETCH)

MIN_RELIABLE_LIMIT = 15  # below this, WER swings are dominated by sample-size noise
VERDICT_EPSILON = 0.5  # percentage points; below this, call it "no change" rather than forcing a verdict


def verdict_label(rel_change_pct: float) -> str:
    """
    rel_change_pct > 0 means the condition improved on baseline; < 0 means
    it got worse. Exact or near-zero ties are common here (WER values of
    1.00, 2.00 etc. recur constantly on TORGO's short references), and
    labeling an exact tie as "regression" (which a naive `> 0 else
    regression` does) is simply wrong -- a tie is neither.
    """
    if rel_change_pct > VERDICT_EPSILON:
        return "improvement"
    elif rel_change_pct < -VERDICT_EPSILON:
        return "regression"
    else:
        return "no change"

# name -> (use_vad, use_stretch, use_severity). "baseline" (all False) is
# exactly Whisper's own default behavior on the untouched file -- see
# run_pipeline()'s docstring for why that's not a separately maintained
# code path.
ABLATION_CONDITIONS = [
    ("baseline",         (False, False, False)),
    ("vad_only",         (True,  False, False)),
    ("stretch_only",     (False, True,  False)),
    ("severity_only",    (False, False, True)),
    ("vad_stretch",      (True,  True,  False)),
    ("vad_severity",     (True,  False, True)),
    ("stretch_severity", (False, True,  True)),
    ("full",             (True,  True,  True)),
]

# Conditions whose pipeline includes the stretch step. For a single-word
# utterance normalize_tempo() skips stretching, so each of these is
# guaranteed identical to its no-stretch counterpart (stretch_only ==
# baseline, vad_stretch == vad_only, stretch_severity == severity_only,
# full == vad_severity). Derived from the flags above so it can't drift
# out of sync if conditions are added or renamed.
STRETCH_CONDITIONS = [name for name, (_, use_stretch, _) in ABLATION_CONDITIONS if use_stretch]
NAME_WIDTH = max(len(name) for name, _ in ABLATION_CONDITIONS)


def load_prompt_transcripts(prompts_dir: str) -> dict:
    """
    Maps utterance filename stem (e.g. '0001') -> cleaned transcript text,
    reading TORGO's per-utterance prompt .txt files. Prompts with no usable
    reference (instructions, picture descriptions, 'xxx') are left out, so
    those utterances are skipped rather than scored against the wrong text
    (see clean_prompt()). Adjust this if your local copy of TORGO is
    organized differently.
    """
    transcripts = {}
    for txt_file in Path(prompts_dir).glob("*.txt"):
        text = clean_prompt(txt_file.read_text())
        if text:
            transcripts[txt_file.stem] = text
    return transcripts


def evaluate(torgo_session_dir: str, speaker_id: str, target_rate: float,
             model_size: str = "tiny", limit: int = 20, severity_csv: str = None,
             seed: int = DEFAULT_SEED, verbose_text: bool = True):
    if limit < MIN_RELIABLE_LIMIT:
        print(f"NOTE: --limit {limit} is small. Whisper's temperature-fallback decoding "
              f"is stochastic (see set_deterministic_seed's docstring in pipeline.py) and "
              f"WER on short references swings heavily on just a few utterances -- treat "
              f"results below {MIN_RELIABLE_LIMIT} utterances as indicative at best, not "
              f"conclusive. Re-run with a larger --limit before trusting a regression/"
              f"improvement verdict.")

    wav_dir = Path(torgo_session_dir) / "wav_arrayMic"
    prompts_dir = Path(torgo_session_dir) / "prompts"
    transcripts = load_prompt_transcripts(str(prompts_dir))

    baseline_model = whisper.load_model(model_size)

    baseline_wers, pipeline_wers = [], []
    rows = []

    # Filter before applying the limit, so --limit N means N scorable utterances
    wav_files = [w for w in sorted(wav_dir.glob("*.wav")) if w.stem in transcripts][:limit]
    for wav_file in wav_files:
        ref = transcripts[wav_file.stem]

        # (a) raw Whisper, no preprocessing. Seeded with the SAME seed used
        # for (b) below, so any WER difference reflects the pipeline's
        # actual effect rather than decoding-randomness noise between the
        # two calls (see set_deterministic_seed's docstring in pipeline.py).
        set_deterministic_seed(seed)
        baseline_result = baseline_model.transcribe(str(wav_file))
        baseline_hyp = baseline_result["text"]
        baseline_wer = jiwer.wer(ref, baseline_hyp)

        # (b) through the full pipeline (seeds internally, same `seed` value)
        pipeline_hyp = run_pipeline(
            str(wav_file), speaker_id, ref, target_rate, model_size, severity_csv, seed
        )
        pipeline_wer = jiwer.wer(ref, pipeline_hyp)

        baseline_wers.append(baseline_wer)
        pipeline_wers.append(pipeline_wer)
        rows.append((wav_file.name, baseline_wer, pipeline_wer, ref, baseline_hyp, pipeline_hyp))

        print(f"{wav_file.name}: baseline WER={baseline_wer:.3f}  "
              f"pipeline WER={pipeline_wer:.3f}")
        if verbose_text:
            # WER alone can't tell you WHETHER a value above 1.0 means "a few
            # wrong words" or "hallucinated/garbled output" -- print the
            # actual text so that distinction is visible, not just implied
            # by the number.
            print(f"    ref:      {ref!r}")
            print(f"    baseline: {baseline_hyp!r}")
            print(f"    pipeline: {pipeline_hyp!r}")

    if baseline_wers:
        avg_baseline = sum(baseline_wers) / len(baseline_wers)
        avg_pipeline = sum(pipeline_wers) / len(pipeline_wers)
        median_baseline = statistics.median(baseline_wers)
        median_pipeline = statistics.median(pipeline_wers)
        print("\n--- Summary ---")
        print(f"Utterances evaluated: {len(baseline_wers)}")
        print(f"Baseline WER: mean={avg_baseline:.3f}  median={median_baseline:.3f}")
        print(f"Pipeline WER: mean={avg_pipeline:.3f}  median={median_pipeline:.3f}")
        if abs(avg_baseline - median_baseline) / max(median_baseline, 1e-6) > 0.25:
            print("NOTE: baseline mean and median differ by >25% -- a few outlier "
                  "utterances (e.g. hallucinated output on a short reference; see WER's "
                  "own mechanics) are likely dominating the mean. Consider reading the "
                  "median as the more representative number.")
        if avg_baseline > 0:
            rel_change_mean = (avg_baseline - avg_pipeline) / avg_baseline * 100
            print(f"Relative change (mean):   {rel_change_mean:+.1f}% ({verdict_label(rel_change_mean)})")
        if median_baseline > 0:
            rel_change_median = (median_baseline - median_pipeline) / median_baseline * 100
            print(f"Relative change (median): {rel_change_median:+.1f}% ({verdict_label(rel_change_median)})")
        if len(baseline_wers) < MIN_RELIABLE_LIMIT:
            print(f"(n={len(baseline_wers)} is below the {MIN_RELIABLE_LIMIT}-utterance "
                  f"reliability guideline -- see the NOTE above.)")
    else:
        print("No matching transcripts found -- check prompts_dir path/format.")

    return rows


def evaluate_ablation(torgo_session_dir: str, speaker_id: str, target_rate: float,
                       model_size: str = "tiny", limit: int = 30, severity_csv: str = None,
                       seed: int = DEFAULT_SEED, verbose_text: bool = True):
    """
    Runs all ABLATION_CONDITIONS (baseline, each method alone, each pair of
    methods, and all three) on every utterance, so each method's individual
    contribution AND any interaction between methods is visible, instead of
    only a single bundled "pipeline" number that can't distinguish "VAD
    helped but stretch hurt" from "nothing did anything." Comparing a pair
    against its members (e.g. vad_stretch vs. vad_only and stretch_only)
    shows whether the two methods help, hurt, or cancel each other.
    """
    if limit < MIN_RELIABLE_LIMIT:
        print(f"NOTE: --limit {limit} is small -- see evaluate()'s reliability note. "
              f"This applies doubly here, since ablation compares "
              f"{len(ABLATION_CONDITIONS)} conditions at once.")

    wav_dir = Path(torgo_session_dir) / "wav_arrayMic"
    prompts_dir = Path(torgo_session_dir) / "prompts"
    transcripts = load_prompt_transcripts(str(prompts_dir))

    # Load Whisper and the VAD model ONCE and reuse across all conditions
    # x every utterance -- reloading either from scratch per call would be
    # very slow, and is unnecessary since none of the conditions modify
    # these objects.
    model = whisper.load_model(model_size)
    vad_model, vad_get_speech_timestamps = load_vad_model()

    per_condition_wers = {name: [] for name, _ in ABLATION_CONDITIONS}
    stretch_applicable_wers = {name: [] for name, _ in ABLATION_CONDITIONS}
    rows = []
    n_stretch_applicable = 0

    wav_files = [w for w in sorted(wav_dir.glob("*.wav")) if w.stem in transcripts][:limit]
    for wav_file in wav_files:
        ref = transcripts[wav_file.stem]
        row = {"file": wav_file.name, "ref": ref}

        # normalize_tempo() skips stretching entirely below MIN_WORDS_FOR_STRETCH
        # words (see time_stretch_normalize.py) -- for those utterances, every
        # condition in STRETCH_CONDITIONS is guaranteed identical to its
        # no-stretch counterpart, and including them dilutes those averages
        # into mostly re-measuring a condition that doesn't use stretch at
        # all. Tracked separately below so that dilution is visible rather
        # than silent.
        is_stretch_applicable = len(ref.split()) >= MIN_WORDS_FOR_STRETCH
        if is_stretch_applicable:
            n_stretch_applicable += 1

        for name, (use_vad, use_stretch, use_severity) in ABLATION_CONDITIONS:
            hyp = run_pipeline(
                str(wav_file), speaker_id, ref, target_rate, model_size, severity_csv, seed,
                use_vad=use_vad, use_stretch=use_stretch, use_severity=use_severity,
                model=model, vad_model=vad_model, vad_get_speech_timestamps=vad_get_speech_timestamps,
            )
            wer = jiwer.wer(ref, hyp)
            per_condition_wers[name].append(wer)
            if is_stretch_applicable:
                stretch_applicable_wers[name].append(wer)
            row[name] = (wer, hyp)

        wer_summary = "  ".join(f"{name}={row[name][0]:.2f}" for name, _ in ABLATION_CONDITIONS)
        stretch_tag = "" if is_stretch_applicable else "  [stretch skipped: <2 words]"
        print(f"{wav_file.name}: {wer_summary}{stretch_tag}")
        if verbose_text:
            print(f"    ref: {ref!r}")
            for name, _ in ABLATION_CONDITIONS:
                print(f"    {name:{NAME_WIDTH}s}: {row[name][1]!r}")

        rows.append(row)

    if rows:
        print("\n--- Ablation Summary ---")
        stretch_list = ", ".join(STRETCH_CONDITIONS)
        print(f"Utterances evaluated: {len(rows)}  "
              f"({n_stretch_applicable} with >= {MIN_WORDS_FOR_STRETCH} words, where "
              f"stretching actually engages; {len(rows) - n_stretch_applicable} single-word, "
              f"where every stretch condition [{stretch_list}] is identical to its "
              f"no-stretch counterpart)")

        baseline_mean = sum(per_condition_wers["baseline"]) / len(rows)
        baseline_median = statistics.median(per_condition_wers["baseline"])
        print(f"\n{'condition':{NAME_WIDTH}s} {'mean':>8s} {'median':>8s}   vs. baseline (mean / median)")
        for name, _ in ABLATION_CONDITIONS:
            vals = per_condition_wers[name]
            mean_v = sum(vals) / len(vals)
            median_v = statistics.median(vals)
            if name == "baseline":
                print(f"{name:{NAME_WIDTH}s} {mean_v:8.3f} {median_v:8.3f}   --")
            else:
                rel_mean = (baseline_mean - mean_v) / baseline_mean * 100 if baseline_mean > 0 else 0.0
                rel_median = (baseline_median - median_v) / baseline_median * 100 if baseline_median > 0 else 0.0
                print(f"{name:{NAME_WIDTH}s} {mean_v:8.3f} {median_v:8.3f}   "
                      f"{rel_mean:+.1f}% ({verdict_label(rel_mean)}) / "
                      f"{rel_median:+.1f}% ({verdict_label(rel_median)})")

        # Every condition, RESTRICTED to utterances where stretching was
        # actually applicable -- shown for all conditions (not just the
        # stretch ones) so each stretch condition can be read against its
        # no-stretch counterpart on the SAME utterances (e.g. vad_stretch vs.
        # vad_only). That like-for-like comparison is what isolates the
        # stretch step's effect, separate from the diluted all-utterances
        # table above.
        if n_stretch_applicable > 0:
            print(f"\n--- all conditions, restricted to the {n_stretch_applicable} "
                  f"stretch-applicable utterance(s) only ---")
            for name, _ in ABLATION_CONDITIONS:
                vals = stretch_applicable_wers[name]
                mean_v = sum(vals) / len(vals)
                median_v = statistics.median(vals)
                marker = "  <- uses stretch" if name in STRETCH_CONDITIONS else ""
                print(f"{name:{NAME_WIDTH}s} mean={mean_v:.3f}  median={median_v:.3f}  "
                      f"(n={len(vals)}){marker}")
            if n_stretch_applicable < MIN_RELIABLE_LIMIT:
                print(f"(n={n_stretch_applicable} is well below the {MIN_RELIABLE_LIMIT}-utterance "
                      f"reliability guideline -- this subset is almost certainly too small to "
                      f"draw a conclusion from; it's shown to make the dilution visible, not as "
                      f"a trustworthy standalone result.)")
        else:
            print(f"\nNo stretch-applicable utterances (>= {MIN_WORDS_FOR_STRETCH} words) in this "
                  f"sample -- [{stretch_list}] above are identical to their no-stretch "
                  f"counterparts for every single utterance, and tell you nothing about the "
                  f"stretch step.")

        if len(rows) < MIN_RELIABLE_LIMIT:
            print(f"\n(n={len(rows)} overall is below the {MIN_RELIABLE_LIMIT}-utterance "
                  f"reliability guideline -- treat this breakdown as indicative, not conclusive.)")
    else:
        print("No matching transcripts found -- check prompts_dir path/format.")

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--torgo_dir", required=True,
                         help="Path to a TORGO speaker/session dir, e.g. .../F03/Session1")
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--target_rate", type=float, default=None,
                         help="Target words/sec. Omit to compute it from TORGO's "
                              "control speakers under --control_root")
    parser.add_argument("--control_root", default=DEFAULT_CONTROL_ROOT,
                         help="TORGO root used to compute --target_rate when omitted")
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--limit", type=int, default=30,
                         help=f"Max number of utterances to evaluate. Kept low while just "
                              f"testing that things run, but results aren't reliable below "
                              f"~{MIN_RELIABLE_LIMIT} due to Whisper's decoding randomness "
                              f"and small-sample WER noise -- use a larger value for anything "
                              f"you intend to draw a conclusion from.")
    parser.add_argument("--severity_csv", default=None,
                         help="Path to your filled-in severity_scores_template.csv "
                              "(omit to use the categorical fallback)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                         help="Random seed applied before every transcribe() call, "
                              "for reproducible and fairly-compared baseline/pipeline runs")
    parser.add_argument("--quiet_text", action="store_true",
                         help="Suppress printing ref/baseline/pipeline text per utterance "
                              "(only WER numbers are shown)")
    parser.add_argument("--ablation", action="store_true",
                         help=f"Run all {len(ABLATION_CONDITIONS)} conditions "
                              f"({', '.join(n for n, _ in ABLATION_CONDITIONS)}) per utterance "
                              f"instead of just baseline vs. full, to isolate each method's "
                              f"individual effect and the pairwise interactions. Slower "
                              f"({len(ABLATION_CONDITIONS)}x the transcribe calls per utterance).")
    args = parser.parse_args()

    target_rate = args.target_rate
    if target_rate is None:
        target_rate = build_control_rate_reference(args.control_root)
    print(f"Target rate: {target_rate:.3f} wps")

    if args.ablation:
        evaluate_ablation(args.torgo_dir, args.speaker, target_rate, args.model, args.limit,
                           args.severity_csv, args.seed, verbose_text=not args.quiet_text)
    else:
        evaluate(args.torgo_dir, args.speaker, target_rate, args.model, args.limit,
                 args.severity_csv, args.seed, verbose_text=not args.quiet_text)