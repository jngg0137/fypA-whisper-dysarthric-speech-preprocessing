# Dysarthric Speech ASR Pipeline (Whisper + TORGO)

Starter implementation of three preprocessing/adaptation methods for
improving `openai/whisper` on dysarthric speech, targeting the TORGO
dataset: https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html

## Files

- `vad_trim.py` — Voice Activity Detection (Silero VAD) to trim leading/
  trailing silence before Whisper. Internal pauses are preserved by default,
  since pause patterns can be clinically meaningful in dysarthric speech.
- `time_stretch_normalize.py` — estimates per-utterance speaking rate and
  time-stretches audio toward a target rate (e.g. TORGO control speakers'
  average rate on the same prompts).
- `severity_adaptive.py` — Tier 0: severity-specific Whisper decoding
  options (no training required). Tier 1: a sketch for LoRA-adapter-per-
  severity fine-tuning (requires `transformers` + `peft`; not runnable as-is,
  since it needs your own training loop and TORGO-formatted dataset).
- `pipeline.py` — chains all three steps and runs Whisper transcription.

## Install

```bash
pip install openai-whisper torch torchaudio librosa soundfile numpy
# Optional, for Tier 1 severity adapters:
pip install transformers peft datasets
```

## Before running

1. **Fill in `TORGO_SEVERITY_MAP`** in `severity_adaptive.py` with the actual
   clinician-rated severity levels documented in TORGO's speaker materials
   (the Rudzicz et al. 2012 TORGO paper / dataset README). The placeholder
   values in this repo are illustrative only and are NOT verified labels —
   using them as-is will misclassify severity.
2. **Build a control-rate reference** for `time_stretch_normalize.py` by
   running `build_control_rate_reference()` over TORGO's matched control
   speakers (function is included in that file) rather than using the
   default 2.5 words/sec fallback.
3. First run of `vad_trim.py` downloads the Silero VAD model via
   `torch.hub` — requires internet access once.

## Run

```bash
python pipeline.py \
    --wav /path/to/TORGO/F03/Session1/wav_arrayMic/0001.wav \
    --speaker F03 \
    --transcript "the birch canoe slid on the smooth planks" \
    --target_rate 2.5 \
    --model small
```

## Notes on scope

- `openai/whisper` (the linked repo) is **inference-only** — Tier 0 (decode
  option tuning) works directly with it. Tier 1 (LoRA adapters) requires
  switching to HuggingFace's `transformers` Whisper implementation, since
  fine-tuning isn't supported in the reference repo at all.
- Time-stretching direction is estimated per-utterance rather than assumed,
  since dysarthria subtypes differ (most are slower than typical speech, but
  hypokinetic/Parkinsonian speech can be faster or irregular).
- VAD here trims silence at utterance edges only, by design — aggressive
  internal silence removal risks deleting information that's diagnostically
  relevant to severity, not just "noise."
