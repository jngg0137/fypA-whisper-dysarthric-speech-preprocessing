"""
vad_trim.py
Voice Activity Detection front-end for dysarthric speech ASR with Whisper.

Purpose: classify each short audio frame as speech / non-speech, then use
those decisions to trim leading/trailing silence before the audio reaches
Whisper. This matters more for dysarthric speech than typical speech because
dysarthric speakers often have irregular, longer, and sometimes clinically
meaningful pauses -- so this trims only the EDGES by default and does not
delete internal pauses (see "inappropriate silences" as a documented
perceptual severity dimension in the dysarthria literature).

Uses Silero VAD (via torch.hub) for the actual speech/non-speech detection.

IMPORTANT AUDIO I/O NOTE: this deliberately does NOT use torchaudio.load()/
save(), and does NOT use Silero VAD's own read_audio()/save_audio() helpers.
As of torchaudio 2.8 those were deprecated, and in 2.9 they were removed --
torchaudio.load()/save() now require a separate `torchcodec` package (with
its own FFmpeg dependency) to do anything at all. Silero's own read_audio()
helper calls torchaudio.load() internally, so it hits the exact same error
even if you never import torchaudio yourself. Loading/saving here is done
with soundfile + librosa instead (already dependencies elsewhere in this
project), and torch is used only for the tensor the VAD model itself needs.

Requirements: torch, soundfile, librosa, numpy
    pip install torch soundfile librosa numpy
(First run downloads the Silero VAD model via torch.hub -- requires internet.)
"""

import torch
import soundfile as sf
import librosa
import numpy as np
from pathlib import Path

SAMPLE_RATE = 16000  # Whisper expects 16kHz mono audio


def load_vad_model():
    """Load the Silero VAD model + its get_speech_timestamps utility
    (cached locally by torch.hub after the first run). We deliberately
    ignore the read_audio/save_audio utilities that come back in `utils` --
    see the module docstring for why."""
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
    )
    (get_speech_timestamps, *_rest) = utils
    return model, get_speech_timestamps


def load_audio_as_tensor(wav_path: str, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """
    Loads a wav file as a mono float32 torch tensor at target_sr, using
    soundfile + librosa rather than torchaudio.load() (see module docstring).
    """
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)  # downmix to mono if the file is stereo
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return torch.from_numpy(np.ascontiguousarray(wav))


def save_tensor_as_audio(tensor, out_path: str, sr: int = SAMPLE_RATE):
    """
    Saves a mono tensor (or plain numpy array) to disk using soundfile
    rather than torchaudio.save() (see module docstring).
    """
    array = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
    sf.write(out_path, array, sr)


def get_speech_segments(wav_path: str, model, get_speech_timestamps,
                         min_speech_ms: int = 250, min_silence_ms: int = 300):
    """
    Returns a list of (start_sample, end_sample) tuples marking speech
    regions, plus the loaded waveform tensor.

    min_speech_ms:  ignore speech bursts shorter than this (likely noise/clicks)
    min_silence_ms: minimum silence gap required to treat two regions as
                     separate segments -- kept fairly generous so normal
                     within-utterance hesitations aren't fragmented.
    """
    wav = load_audio_as_tensor(wav_path)
    timestamps = get_speech_timestamps(
        wav, model,
        sampling_rate=SAMPLE_RATE,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
    )
    return [(t["start"], t["end"]) for t in timestamps], wav


def trim_edges_only(wav_path: str, out_path: str, model, get_speech_timestamps,
                     pad_ms: int = 150):
    """
    Conservative default: trim only leading/trailing silence, keep all
    internal audio (including internal pauses) untouched.
    """
    segments, wav = get_speech_segments(wav_path, model, get_speech_timestamps)
    if not segments:
        print(f"WARNING: no speech detected in {wav_path}; leaving file untouched.")
        save_tensor_as_audio(wav, out_path, SAMPLE_RATE)
        return

    pad_samples = int(pad_ms / 1000 * SAMPLE_RATE)
    start = max(0, segments[0][0] - pad_samples)
    end = min(len(wav), segments[-1][1] + pad_samples)
    trimmed = wav[start:end]
    save_tensor_as_audio(trimmed, out_path, SAMPLE_RATE)


def batch_trim_directory(in_dir: str, out_dir: str):
    """Trim edge silence for every .wav file in in_dir, writing results to out_dir."""
    model, get_speech_timestamps = load_vad_model()
    in_dir_p, out_dir_p = Path(in_dir), Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    for wav_file in sorted(in_dir_p.glob("*.wav")):
        out_path = out_dir_p / wav_file.name
        trim_edges_only(str(wav_file), str(out_path), model, get_speech_timestamps)
        print(f"Trimmed: {wav_file.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VAD-based edge-silence trimming for TORGO audio")
    parser.add_argument("in_dir", help="Directory of raw TORGO .wav files")
    parser.add_argument("out_dir", help="Directory to write trimmed .wav files")
    args = parser.parse_args()
    batch_trim_directory(args.in_dir, args.out_dir)