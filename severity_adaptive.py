"""
severity_adaptive.py
Severity-adaptive recognition for dysarthric speech with Whisper.

Two tiers, in increasing order of effort:

  Tier 0 (no training, works directly with openai/whisper):
    - severity-specific DecodingOptions (thresholds, temperature schedule)

  Tier 1 (requires fine-tuning; needs HuggingFace `transformers` + `peft`,
  since the openai/whisper reference repo is inference-only):
    - separate LoRA adapters fine-tuned per severity bucket, routed to at
      inference time -- a modern, parameter-efficient version of the
      "severity-dependent initial model" idea from Kim, Yoo & Kim
      (Interspeech 2013).

IMPORTANT: fill in TORGO_SEVERITY_MAP below using the clinician severity
ratings documented in TORGO's own materials (speaker demographics / the
Rudzicz et al. 2012 TORGO paper) -- the values below are placeholders only,
not verified severity labels.

UPDATE: TORGO doesn't actually publish categorical mild/moderate/severe
labels anywhere (confirmed against the paper and the official site) -- see
severity_scoring.py for the recommended approach instead, which derives a
continuous severity index from transcribed Frenchay intelligibility
sub-scores. TORGO_SEVERITY_MAP / lookup_severity() / SEVERITY_PROFILES below
are kept only as a simple categorical fallback for quick testing before
real scores are transcribed -- prefer severity_scoring.py for anything
beyond that.

Requirements: openai-whisper
    pip install openai-whisper
"""

from dataclasses import dataclass
import whisper  # openai/whisper
from severity_scoring import build_severity_index_table, get_decode_profile

# ---------------------------------------------------------------------------
# Tier 0a: severity lookup / classification
# ---------------------------------------------------------------------------

# Fill this in from TORGO's documented per-speaker clinical severity ratings.
# Structure shown for illustration only -- values are PLACEHOLDERS.
TORGO_SEVERITY_MAP = {
    # "F01": "severe",
    # "F03": "moderate",
    # "F04": "mild",
    # "M01": "severe",
    # ...
}


def lookup_severity(speaker_id: str) -> str:
    """Look up a known TORGO speaker's documented severity level."""
    return TORGO_SEVERITY_MAP.get(speaker_id, "unknown")


def classify_severity_acoustically(feature_vector, classifier):
    """
    Fallback for a NEW speaker with no documented label: classify severity
    from acoustic features (e.g. the F0/RMS/formant/MFCC/CPP/jitter/shimmer/
    HNR feature set used in acoustic profiling work on this dataset).
    `classifier` is any pre-trained sklearn-style classifier (e.g. an SVM
    trained on TORGO speakers with known severity labels).
    """
    return classifier.predict([feature_vector])[0]


# ---------------------------------------------------------------------------
# Tier 0b: severity-specific decoding options (no training required)
# ---------------------------------------------------------------------------

@dataclass
class SeverityDecodeProfile:
    no_speech_threshold: float
    logprob_threshold: float
    compression_ratio_threshold: float
    temperature: tuple
    initial_prompt: str


# Rationale for the differences below:
# - More severe speakers often have longer/irregular pauses and effortful,
#   breathy phonation that a default no_speech_threshold may misclassify as
#   silence -- raise the threshold so Whisper is less quick to drop segments.
# - More severe speakers' output is more likely to need multiple temperature
#   fallback attempts before Whisper accepts a hypothesis -- widen the
#   temperature schedule.
# - initial_prompt lightly biases the decoder's language-model prior; kept
#   domain-neutral here (don't inject expected answers).
# These starting values are reasonable defaults to tune, not validated
# optimal settings -- treat them as a starting point for experimentation.
SEVERITY_PROFILES = {
    "mild": SeverityDecodeProfile(
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=(0.0, 0.2, 0.4),
        initial_prompt="",
    ),
    "moderate": SeverityDecodeProfile(
        no_speech_threshold=0.75,
        logprob_threshold=-1.3,
        compression_ratio_threshold=2.6,
        temperature=(0.0, 0.2, 0.4, 0.6),
        initial_prompt="",
    ),
    "severe": SeverityDecodeProfile(
        no_speech_threshold=0.9,
        logprob_threshold=-1.6,
        compression_ratio_threshold=2.8,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8),
        initial_prompt="",
    ),
    "unknown": SeverityDecodeProfile(
        no_speech_threshold=0.6, logprob_threshold=-1.0,
        compression_ratio_threshold=2.4, temperature=(0.0, 0.2, 0.4),
        initial_prompt="",
    ),
}


def transcribe_with_severity_profile(model, wav_path: str, profile) -> dict:
    """
    Accepts either severity_adaptive.SeverityDecodeProfile (categorical,
    defined in this file) or severity_scoring.DecodeProfile (continuous,
    the currently recommended source -- see severity_scoring.py). Both
    share the same core fields; initial_prompt is optional and only
    present on the categorical version, hence getattr with a default.

    profile=None means "use Whisper's own built-in defaults, no override at
    all" -- this is what makes run_pipeline(..., use_severity=False) behave
    identically to calling model.transcribe(wav_path) directly (important
    for ablation: severity_only's counterpart conditions need genuinely
    unmodified decode behavior, not our own approximation of "default").
    """
    if profile is None:
        return model.transcribe(wav_path)

    result = model.transcribe(
        wav_path,
        no_speech_threshold=profile.no_speech_threshold,
        logprob_threshold=profile.logprob_threshold,
        compression_ratio_threshold=profile.compression_ratio_threshold,
        temperature=profile.temperature,
        initial_prompt=getattr(profile, "initial_prompt", None) or None,
    )
    return result


# ---------------------------------------------------------------------------
# Tier 1: severity-specific LoRA adapters (sketch only -- requires
# transformers + peft, and a training loop not included here)
# ---------------------------------------------------------------------------
TIER1_SKETCH = '''
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
processor = WhisperProcessor.from_pretrained("openai/whisper-small")

ADAPTER_PATHS = {
    "mild": "checkpoints/whisper-lora-mild",
    "moderate": "checkpoints/whisper-lora-moderate",
    "severe": "checkpoints/whisper-lora-severe",
}

def load_severity_model(severity: str):
    return PeftModel.from_pretrained(base_model, ADAPTER_PATHS[severity])

# At inference: pick the adapter matching the speaker's severity, then run
# processor + model.generate() as usual with HF's Whisper API.

# Each adapter would be trained (via peft's LoraConfig + HF Seq2SeqTrainer)
# only on TORGO utterances from speakers in that severity bucket -- directly
# mirroring the "severity-dependent initial model" concept from Kim et al.
# (2013), using LoRA adapters instead of separate GMM-HMM models.
'''

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Severity-adaptive Whisper transcription (categorical fallback -- "
                     "prefer severity_scoring.py's continuous approach when available)"
    )
    parser.add_argument("wav_path")
    parser.add_argument("speaker_id")
    parser.add_argument("--model", default="small")
    args = parser.parse_args()

    severity = lookup_severity(args.speaker_id)
    print(f"Speaker {args.speaker_id} -> severity: {severity}")

    model = whisper.load_model(args.model)
    #profile = SEVERITY_PROFILES[severity]
    severity_table = build_severity_index_table("severity_scores.csv")
    severity_index = severity_table.get(args.speaker_id, 0.5)  # fallback: mid-range if untranscribed
    profile = get_decode_profile(severity_index)
    result = transcribe_with_severity_profile(model, args.wav_path, profile)
    print(result["text"])