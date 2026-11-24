"""
time_stretch_normalize.py
Speaking-rate normalization for dysarthric speech, using time-stretching to
bring tempo closer to typical/control speech before audio reaches Whisper's
encoder. Whisper's positional encoding and attention patterns were learned
overwhelmingly from typical-rate speech, so aligning dysarthric audio's tempo
with that distribution can help.

IMPORTANT: dysarthria subtypes differ in direction. Most dysarthric speech is
SLOWER than typical (spastic, ataxic, flaccid types), but some subtypes (e.g.
hypokinetic/Parkinsonian, sometimes with festinating speech) can be FASTER or
irregular. Always measure per-utterance rate rather than assuming a fixed
direction or fixed factor.

Requirements: librosa, soundfile, numpy
    pip install librosa soundfile numpy
"""

import librosa
import soundfile as sf
import numpy as np
import re
from pathlib import Path

SAMPLE_RATE = 16000
MIN_STRETCH_FACTOR = 0.5   # bounds prevent extreme phase-vocoder artifacts
MAX_STRETCH_FACTOR = 2.0


def estimate_speaking_rate(wav_path: str, transcript: str) -> float:
    """
    Rough words-per-second estimate: word_count / audio_duration.
    A crude proxy that doesn't require forced alignment. For higher
    precision, replace with a phoneme-per-second estimate using forced
    alignment (e.g. Montreal Forced Aligner) against the transcript.
    """
    # Header-only read: duration doesn't need the samples decoded, which
    # matters when build_control_rate_reference() scans thousands of files.
    duration_sec = sf.info(wav_path).duration
    word_count = len(transcript.strip().split())
    if duration_sec == 0:
        return 0.0
    return word_count / duration_sec


def _trimmed_speaking_rate(wav_path: str, transcript: str, top_db: float = 30.0) -> float:
    """
    Like estimate_speaking_rate(), but first strips leading/trailing
    near-silence from the audio using librosa's energy-based trim before
    measuring duration.

    Why this exists as a separate function: estimate_speaking_rate() reads
    duration from the file header only (fast, no decoding), which is fine
    for per-utterance use inside normalize_tempo() -- by the time that's
    called in pipeline.py, the file has already been through vad_trim.py.
    But build_control_rate_reference() scans RAW, untrimmed TORGO control
    files directly, and many TORGO prompts (especially isolated single
    words from the intelligibility word lists) have substantial silence
    padding around them. Measuring words/RAW_duration on those systematically
    underestimates true speaking rate -- this is why an earlier run of this
    reference computation returned an implausible 0.821 wps (typical speech
    is roughly 2-3 wps). Trimming first fixes that, at the cost of actually
    decoding the audio (slower, but this only runs once to build the
    reference, not per pipeline run).
    """
    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE)
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    duration_sec = len(y_trimmed) / sr
    word_count = len(transcript.strip().split())
    if duration_sec <= 0:
        return 0.0
    return word_count / duration_sec


def compute_stretch_factor(utterance_rate: float, target_rate: float) -> float:
    """
    factor > 1.0 speeds up / compresses time  -- use when utterance is
                  slower than target (the common dysarthria case)
    factor < 1.0 slows down                   -- use when utterance is
                  faster than target (e.g. some hypokinetic/festinating cases)

    This matches librosa.effects.time_stretch's `rate` convention directly,
    so the returned factor can be passed straight into it.
    """
    if utterance_rate <= 0:
        return 1.0
    factor = utterance_rate / target_rate
    return float(np.clip(factor, MIN_STRETCH_FACTOR, MAX_STRETCH_FACTOR))


MIN_WORDS_FOR_STRETCH = 2  # a single word has no internal "pace" to normalize


def normalize_tempo(wav_path: str, out_path: str, transcript: str, target_rate_wps: float):
    """
    target_rate_wps: target words-per-second, typically the mean speaking
    rate of TORGO's matched control speakers on the SAME prompts
    (see build_control_rate_reference() below).

    Single-word utterances are passed through UNCHANGED (factor 1.0):
    "speaking rate" describes pacing across multiple words, so a one-word
    recording has no internal tempo to normalize against a target -- the
    words_count/duration ratio for an isolated word mostly just measures how
    much silence padding happens to surround it, not how fast the person
    talks. Stretching on that basis was a real bug: it pushed nearly every
    isolated-word utterance to MAX_STRETCH_FACTOR regardless of the
    speaker's actual rate, and measurably hurt Whisper's output on those
    files (see project notes on the F03 ablation run).
    """
    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE)
    word_count = len(transcript.strip().split())

    if word_count < MIN_WORDS_FOR_STRETCH:
        sf.write(out_path, y, sr)
        return 1.0

    utt_rate = estimate_speaking_rate(wav_path, transcript)
    factor = compute_stretch_factor(utt_rate, target_rate_wps)

    if abs(factor - 1.0) < 0.05:
        # Close enough to target -- skip stretching to avoid unnecessary
        # phase-vocoder artifacts on already-typical-rate speech.
        y_stretched = y
    else:
        y_stretched = librosa.effects.time_stretch(y, rate=factor)

    sf.write(out_path, y_stretched, sr)
    return factor


def stretch_single_file(wav_path: str, out_dir: str, transcript: str = None,
                        target_rate_wps: float = None,
                        control_root: str = None) -> tuple:
    """
    Convenience wrapper around normalize_tempo() for one-off single-file use:
    takes an input audio file and an OUTPUT FOLDER (rather than a specific
    output file path, which normalize_tempo() itself requires), creates the
    folder if needed, and writes the result there under the same filename.

    transcript: if omitted, looks for a sibling TORGO prompts/<stem>.txt file
    next to wav_path (same convention _find_sibling_transcript() uses
    elsewhere in this module) -- so a file at .../F03/Session1/wav_headMic/
    0005.wav automatically picks up .../F03/Session1/prompts/0005.txt. Pass
    transcript explicitly for a file that isn't inside a TORGO session layout
    (a sibling prompts/ folder won't exist for it).

    target_rate_wps: if omitted, computed via build_control_rate_reference()
    using control_root. This rescans TORGO's control speakers from disk, so
    it's slow (seconds to tens of seconds) -- pass target_rate_wps explicitly
    if calling this many times in a loop, rather than recomputing it per call.

    Returns (stretch_factor, output_path_str).
    """
    wav_path_p = Path(wav_path)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_path = out_dir_p / wav_path_p.name

    if transcript is None:
        transcript = _find_sibling_transcript(wav_path_p)
        if transcript is None:
            raise ValueError(
                f"No transcript given, and no usable sibling prompts/{wav_path_p.stem}.txt "
                f"found next to {wav_path}. Pass transcript explicitly for files outside "
                f"TORGO's folder layout (.../<speaker>/<Session>/wav_*Mic/<file>.wav)."
            )

    if target_rate_wps is None:
        target_rate_wps = build_control_rate_reference(control_root or DEFAULT_CONTROL_ROOT)

    factor = normalize_tempo(str(wav_path_p), str(out_path), transcript, target_rate_wps)
    return factor, str(out_path)


_IMAGE_PROMPT_PATTERN = re.compile(r"\.(jpg|jpeg|png|bmp|gif)$", re.IGNORECASE)


def clean_prompt(text: str) -> str:
    """
    Turns a raw TORGO prompt into the words actually spoken, or None if the
    prompt has no usable reference transcript. Skipped:
      - empty prompts, and "xxx" (TORGO's marker for a spurious recording)
      - picture-description tasks, e.g. "input/images/kitchen.jpg" -- the
        speech is spontaneous, so the prompt text isn't what was said
      - fully bracketed instructions, e.g. "[relax your mouth in its normal
        position]" or "[say 'Ah' for 5 seconds]" -- non-word/non-speech tasks
    Disambiguation notes are stripped rather than skipped, since only the
    head word is spoken: 'tear [as in "tear in my eye"]' -> 'tear'.
    """
    if text is None:
        return None
    text = text.strip()
    if not text or text.lower() == "xxx":
        return None
    if "/" in text or "\\" in text or _IMAGE_PROMPT_PATTERN.search(text):
        return None
    if text.startswith("[") and text.endswith("]"):
        return None
    text = re.sub(r"\[.*?\]", "", text).strip()
    return text or None


def _find_sibling_transcript(wav_path: Path) -> str:
    """
    Given a TORGO wav path like .../FC01/Session1/wav_headMic/0001.wav,
    locates the matching prompt file at .../FC01/Session1/prompts/0001.txt
    (same stem, sibling 'prompts' folder one level up from the mic folder)
    and returns its cleaned text (see clean_prompt()). Returns None if the
    prompt file is missing or has no usable reference transcript.
    """
    session_dir = wav_path.parent.parent  # .../FC01/Session1
    prompt_path = session_dir / "prompts" / (wav_path.stem + ".txt")
    if not prompt_path.exists():
        return None
    return clean_prompt(prompt_path.read_text())


_CONTROL_SPEAKER_PATTERN = re.compile(r"^[FM]C\d+$", re.IGNORECASE)


def _is_under_control_speaker(wav_path: Path) -> bool:
    """
    TORGO's control speakers are named FC01-FC03 (female) and MC01-MC04
    (male) -- an F or M followed by C and digits. Dysarthric speakers
    (F01, F03, F04, M01-M05) don't have that C, so this distinguishes them
    even if control_root points at TORGO's whole top-level folder rather
    than a folder containing only controls.
    """
    return any(_CONTROL_SPEAKER_PATTERN.match(part) for part in wav_path.parts)


DEFAULT_CONTROL_ROOT = str(Path(__file__).resolve().parent / "data")

# Plausible range for a genuine speaking rate (typical adult conversational
# speech is roughly 2-3 words/sec). Outside this range almost certainly
# means a measurement artifact (silence padding, wrong prompt matched,
# corrupt audio), not a real rate -- this is what caught the 0.821 wps and
# 0.641 wps miscalibrations seen in earlier runs of this project.
MIN_PLAUSIBLE_RATE = 1.5
MAX_PLAUSIBLE_RATE = 4.0

# Sentence-level prompts only, for the reference target: a single word's
# words/duration ratio isn't a "speaking rate" at all (see MIN_WORDS_FOR_STRETCH
# in normalize_tempo) -- mixing hundreds of TORGO's isolated single-word
# prompts into this average is what made the reference implausibly slow in
# the first place, not just silence padding alone.
MIN_WORDS_FOR_RATE_REFERENCE = 4


def build_control_rate_reference(control_root: str = DEFAULT_CONTROL_ROOT,
                                 mic_folder: str = "wav_headMic",
                                 stat: str = "median",
                                 min_words: int = MIN_WORDS_FOR_RATE_REFERENCE) -> float:
    """
    Computes a target words-per-second rate across TORGO's control speakers,
    to use as normalize_tempo()'s target_rate_wps -- no manually built
    transcripts dict required, since each utterance's transcript is read
    directly from its own sibling prompts/ file.

    control_root: point this at EITHER
        (a) a folder containing only TORGO's control speakers, or
        (b) TORGO's whole top-level folder (dysarthric + control mixed) --
            either way, only directories matching TORGO's control-speaker
            naming pattern (FC01-FC03, MC01-MC04) are included.

    mic_folder: "wav_headMic" (default) or "wav_arrayMic". Only one mic's
        recordings are used -- including both would count each utterance's
        rate twice, since both mics captured the same speech simultaneously.

    stat: "median" (default) or "mean". Median is more robust to the
        occasional mis-transcribed or oddly-short utterance than mean --
        prefer it unless you have a specific reason not to.

    min_words: prompts with fewer words than this are excluded from the
        reference entirely (see MIN_WORDS_FOR_RATE_REFERENCE above) --
        TORGO includes hundreds of single-word intelligibility prompts,
        and "words per second" isn't a meaningful concept for one word.

    Rate is computed on SILENCE-TRIMMED duration (see _trimmed_speaking_rate),
    not raw file duration -- TORGO's many single-word prompts include
    generous silence padding that otherwise drags the average down to an
    implausibly slow rate.
    """
    control_root_p = Path(control_root)
    rates = []
    skipped_short = 0
    for wav_path in control_root_p.rglob(f"{mic_folder}/*.wav"):
        if not _is_under_control_speaker(wav_path):
            continue
        transcript = _find_sibling_transcript(wav_path)
        if not transcript:
            continue
        if len(transcript.strip().split()) < min_words:
            skipped_short += 1
            continue
        rate = _trimmed_speaking_rate(str(wav_path), transcript)
        if rate > 0:
            rates.append(rate)

    if not rates:
        print(f"WARNING: no control utterances with matching transcripts (>={min_words} words) "
              f"found under '{control_root}' (mic_folder='{mic_folder}'). Check the path and "
              f"TORGO's folder layout. Falling back to 2.5 wps.")
        return 2.5

    rates_arr = np.array(rates)
    mean_rate, median_rate = float(rates_arr.mean()), float(np.median(rates_arr))
    print(f"Computed control rate from {len(rates)} utterances across control speakers "
          f"(mean={mean_rate:.3f} wps, median={median_rate:.3f} wps); "
          f"skipped {skipped_short} prompts under {min_words} words.")
    if abs(mean_rate - median_rate) / max(median_rate, 1e-6) > 0.25:
        print("NOTE: mean and median differ by >25% -- likely some outlier utterances "
              "(very short prompts, mis-transcribed prompts). Using median.")

    target = median_rate if stat == "median" else mean_rate

    if not (MIN_PLAUSIBLE_RATE <= target <= MAX_PLAUSIBLE_RATE):
        print(f"WARNING: computed target rate {target:.3f} wps falls outside the plausible "
              f"range for genuine speaking rate ({MIN_PLAUSIBLE_RATE}-{MAX_PLAUSIBLE_RATE} wps). "
              f"This almost always means a measurement artifact -- silence padding not fully "
              f"trimmed, transcript/audio mismatch, or corrupt files -- rather than a real rate. "
              f"Do not trust this value for time-stretching until you've investigated; consider "
              f"raising --min_words, checking a few of the matched (wav, transcript) pairs by "
              f"hand, or verifying mic_folder points at the recordings you expect.")

    return target


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Tempo-normalize a single audio file into an output folder. "
                     "Transcript and target rate are auto-detected when possible "
                     "(see stretch_single_file())."
    )
    parser.add_argument("wav_path", help="Path to the input audio file")
    parser.add_argument("out_dir", help="Folder to write the stretched file into "
                                        "(created if it doesn't exist; same filename as input)")
    parser.add_argument("--transcript", default=None,
                         help="Ground-truth prompt text. Omit to auto-read from a sibling "
                              "TORGO prompts/<stem>.txt file next to wav_path.")
    parser.add_argument("--target_rate", type=float, default=None,
                         help="Target words/sec. Omit to compute it from TORGO's control "
                              "speakers under --control_root (slower, rescans disk).")
    parser.add_argument("--control_root", default=DEFAULT_CONTROL_ROOT,
                         help="TORGO root used to compute --target_rate when it's omitted")
    args = parser.parse_args()

    stretch_factor, out_path = stretch_single_file(
        args.wav_path, args.out_dir, args.transcript, args.target_rate, args.control_root
    )
    print(f"Applied stretch factor: {stretch_factor:.3f}")
    print(f"Written to: {out_path}")