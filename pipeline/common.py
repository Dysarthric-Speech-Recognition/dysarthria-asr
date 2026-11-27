"""Shared helpers: paths, text normalisation, audio loading, model loading, batch transcription."""
import os
import re
import unicodedata

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")       # hide harmless generate() warnings
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import librosa
import numpy as np
import torch

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEAKER_DIR = os.path.join(ROOT, "data", "speaker")
AUDIO_DIR = os.path.join(SPEAKER_DIR, "audio")
MANIFEST = os.path.join(SPEAKER_DIR, "manifest.csv")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

SR = 16000
LANGUAGE = "de"
DEFAULT_BASE = "openai/whisper-large-v3-turbo"


# Text
def clean_target(text):
    """Training target: keep words and casing, drop punctuation.

    Session 1 has no punctuation, session 2 has it. Training on a mix teaches the
    model to put punctuation at random, so both are reduced to the same style.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[.,!?;:\"„“”»«]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_eval(text):
    """For WER only: lowercase, no punctuation, single spaces."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sentence_key(text):
    """Groups all takes of the same sentence (used for leak-free splits)."""
    return norm_eval(text)


# Audio
def normalize_loudness(audio, target_db=-23.0, max_peak=0.95):
    """Bring every clip to the same RMS level (peak-limited).

    Session 1 sits around -19 dBFS (and is often clipped), session 2 around -38 dBFS.
    Without this the model would also learn "loud = old sentences, quiet = new ones".
    Use the same function at inference time.
    """
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    if rms < 1e-6:
        return audio
    gain = 10 ** (target_db / 20) / rms
    peak = float(np.max(np.abs(audio))) * gain
    if peak > max_peak:
        gain *= max_peak / peak
    return (audio * gain).astype(np.float32)


def trim_silence(audio, top_db=35, pad=0.2):
    """Cut silence at start/end, keep `pad` seconds of margin.

    Session 2 takes start with ~1 s of silence on average (Space pressed, then speaking),
    session 1 with ~0.3 s. Only the edges are cut, everything quieter than peak-35 dB.
    Short noises (chair creak) louder than that stay in - that is fine, the live
    microphone will hear them too and the model should learn to ignore them.
    """
    if len(audio) < SR // 2:
        return audio
    _, (start, end) = librosa.effects.trim(audio, top_db=top_db, frame_length=1024, hop_length=256)
    p = int(pad * SR)
    return audio[max(0, start - p):min(len(audio), end + p)]


def load_audio(path, normalize=False, trim=False):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = audio.astype(np.float32)
    if trim:
        audio = trim_silence(audio)
    return normalize_loudness(audio) if normalize else audio


# Model
def load_model(name_or_dir, dtype=torch.float16, device="cuda"):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(name_or_dir, language="german", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(name_or_dir, dtype=dtype).to(device)
    model.eval()
    return model, processor


@torch.no_grad()
def transcribe_batch(model, processor, audios, num_beams=1, max_new_tokens=128):
    feats = processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
    feats = feats.to(model.device, dtype=model.dtype)
    ids = model.generate(feats, language=LANGUAGE, task="transcribe",
                         num_beams=num_beams, max_new_tokens=max_new_tokens)
    return [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]


def wer(refs, hyps):
    import jiwer

    refs = [norm_eval(r) for r in refs]
    hyps = [norm_eval(h) for h in hyps]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return float("nan")
    return jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])
