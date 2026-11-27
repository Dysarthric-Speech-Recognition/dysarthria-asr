"""Recognition engine used by the app: model wrapper, long-file splitting, live speech segmenter.

Pre-processing is the same as in training (trim edges + loudness normalisation).
"""
import os
import re

import librosa
import numpy as np
import torch

from common import MODELS_DIR, SR, LANGUAGE, normalize_loudness, trim_silence

MAX_SEG = 25.0          # Whisper sees at most 30 s; keep a margin
FILE_CHUNK = 25.0       # long files: pieces up to this length (tested 5/8/12/25 s: longest wins, context helps)


def list_models():
    """Model folders under models/, newest first."""
    out = []
    for name in os.listdir(MODELS_DIR):
        d = os.path.join(MODELS_DIR, name)
        if os.path.exists(os.path.join(d, "config.json")) and any(
                f.endswith(".safetensors") for f in os.listdir(d)):
            out.append((os.path.getmtime(os.path.join(d, "config.json")), d))
    return [d for _, d in sorted(out, reverse=True)]


def clean_repeats(text):
    """Cut runaway loops like 'du du du du du' -> 'du' (a typical Whisper failure)."""
    text = re.sub(r"\b(\w+)(?:[\s,]+\1\b){3,}", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"(.{6,}?)(?:\s*\1){2,}", r"\1", text)
    return text.strip()


def to_16k(audio, rate):
    if rate == SR:
        return audio.astype(np.float32)
    return librosa.resample(audio.astype(np.float32), orig_sr=rate, target_sr=SR)


class Recognizer:
    """model_dir: a model folder.  shared=(SharedWhisper, personal: bool) uses one shared model instead."""

    def __init__(self, model_dir, beams=1, language=LANGUAGE, shared=None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.beams = beams
        self.language = language
        self.name = os.path.basename(os.path.normpath(model_dir))
        self.shared = shared
        if shared:
            self.processor, self.model = shared[0].processor, shared[0].model
            return
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=dtype).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def transcribe(self, audio):
        """audio: float32 mono 16 kHz, up to ~25 s."""
        audio = normalize_loudness(trim_silence(audio))
        if len(audio) < 0.2 * SR:
            return ""
        max_new = int(min(200, 8 * len(audio) / SR + 10))      # limits hallucination loops
        if self.shared:
            self.shared[0].set_personal(self.shared[1])
        feats = self.processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, dtype=self.model.dtype)
        ids = self.model.generate(feats, language=self.language, task="transcribe",
                                  num_beams=self.beams, max_new_tokens=max_new)
        return clean_repeats(self.processor.batch_decode(ids, skip_special_tokens=True)[0])

    def transcribe_long(self, audio, max_len=FILE_CHUNK):
        """Any length: recordings longer than max_len are split at pauses, the texts joined."""
        if len(audio) <= max_len * SR:
            return self.transcribe(audio)
        return " ".join(t for t in (self.transcribe(audio[s:e]) for s, e in split_at_pauses(audio, max_len)) if t)

    def transcribe_file(self, path, on_segment=None, max_len=FILE_CHUNK):
        """Long files are split at pauses into pieces of about max_len seconds."""
        audio, _ = librosa.load(path, sr=SR, mono=True)
        results = []
        for start, end in split_at_pauses(audio, max_len):
            text = self.transcribe(audio[start:end])
            if text:
                seg = (start / SR, end / SR, text)
                results.append(seg)
                if on_segment:
                    on_segment(*seg)
        return results


class SharedWhisper:
    """One Whisper in GPU memory for two jobs (6 GB laptop GPU next to TouchDesigner):

    - personal off: the stock base model (interviewer, English);
    - personal on:  the speaker's model.
    A personal model differs from the base only in some encoder weights (LoRA, merged). Each changed
    Linear weight is stored as a low-rank delta U @ V (SVD; singular values above the fp16 rounding noise),
    added by a forward hook while personal is on: ~60 MB instead of a second 1.6 GB model.
    Weights that do not compress well (e.g. full fine-tuning) are swapped in and out as dense copies.
    Not thread-safe: the caller serialises transcribe() calls (the app holds a GPU lock).
    """

    def __init__(self, model_dir, base=None, max_rank=192, noise_mult=4.0, max_err=0.02):
        import glob
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from common import DEFAULT_BASE

        base = base or DEFAULT_BASE
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype).to(self.device).eval()
        params = dict(self.model.named_parameters())
        modules = dict(self.model.named_modules())
        self.lowrank, self.dense, self.personal, self.hooks = {}, {}, False, []
        ranks = []
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        stamp = [base, max_rank, noise_mult, max_err] + [(os.path.basename(f), os.path.getmtime(f)) for f in files]
        cache = os.path.join(model_dir, "shared_deltas.pt")
        cached = torch.load(cache, map_location="cpu", weights_only=False) if os.path.exists(cache) else None
        if cached and cached["stamp"] == stamp:              # the SVDs take ~1 min, do them once per model
            mine = {}
            for k, (U, V) in cached["lowrank"].items():
                self.lowrank[k] = (U.to(self.device, dtype), V.to(self.device, dtype))
                ranks.append(U.shape[1])
            for k, m in cached["dense"].items():
                self.dense[k] = (params[k].detach().clone(), m.to(self.device, dtype))
        else:
            mine = {}
            for f in files:
                mine.update(load_file(f))
        for k, v in mine.items():
            if k not in params:
                continue
            p = params[k]
            new = v.to(self.device, torch.float32)
            delta = new - p.detach().float()
            if not delta.abs().max() > 0:
                continue
            mod_name, leaf = k.rsplit(".", 1)
            mod = modules.get(mod_name)
            if leaf == "weight" and isinstance(mod, torch.nn.Linear):
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r = int((S > noise_mult * S.median()).sum().clamp(1, max_rank))
                err = float((delta - (U[:, :r] * S[:r]) @ Vh[:r]).norm() / delta.norm())
                if err <= max_err or r == max_rank and err <= 2 * max_err:
                    self.lowrank[mod_name] = ((U[:, :r] * S[:r]).to(dtype).contiguous(), Vh[:r].to(dtype).contiguous())
                    ranks.append(r)
                    continue
            self.dense[k] = (p.detach().clone(), new.to(dtype))
        if not cached or cached["stamp"] != stamp:
            try:
                torch.save({"stamp": stamp,
                            "lowrank": {k: (U.cpu(), V.cpu()) for k, (U, V) in self.lowrank.items()},
                            "dense": {k: m.cpu() for k, (b, m) in self.dense.items()}}, cache)
            except OSError:
                pass
        for name, (Ub, Vb) in self.lowrank.items():
            self.hooks.append(modules[name].register_forward_hook(self._hook(Ub, Vb)))
        self.info = (f"{len(self.lowrank)} low-rank deltas (rank {min(ranks, default=0)}-{max(ranks, default=0)}), "
                     f"{len(self.dense)} dense")

    def _hook(self, U, V):
        def hook(mod, inp, out):
            if self.personal:
                return out + (inp[0].to(V.dtype) @ V.t()) @ U.t()
        return hook

    @torch.no_grad()
    def set_personal(self, on):
        on = bool(on)
        if on == self.personal:
            return
        params = dict(self.model.named_parameters())
        for k, (b, m) in self.dense.items():
            params[k].copy_(m if on else b)
        self.personal = on


def split_at_pauses(audio, max_len=FILE_CHUNK, top_db=35, pad=0.3):
    """Speech regions (sample ranges) merged into chunks of <= max_len seconds.

    A new chunk starts at a pause once the current one would get too long.
    """
    if len(audio) <= max_len * SR:
        return [(0, len(audio))]
    limit = int(max_len * SR)
    regions = librosa.effects.split(audio, top_db=top_db, frame_length=1024, hop_length=256)
    chunks, cur = [], None
    for s, e in regions:
        if cur and (e - cur[0]) <= limit:
            cur[1] = e
        else:
            if cur:
                chunks.append(cur)
            cur = [s, e]
        while cur[1] - cur[0] > MAX_SEG * SR:                    # one very long region: hard cut
            chunks.append([cur[0], cur[0] + int(MAX_SEG * SR)])
            cur[0] += int(MAX_SEG * SR)
    if cur:
        chunks.append(cur)
    p = int(pad * SR)
    return [(max(0, s - p), min(len(audio), e + p)) for s, e in chunks]


class Segmenter:
    """Energy-based voice activity detection for the live microphone.

    Learns the room's noise floor, starts a segment when the level rises clearly above it,
    ends it after `pause` seconds of quiet. Very short bursts (chair creak, click) are dropped.
    """

    def __init__(self, rate, sensitivity=3.0, pause=1.3, min_speech=0.35, preroll=0.3):
        self.rate = rate
        self.sensitivity, self.pause, self.min_speech = sensitivity, pause, min_speech
        self.frame = int(0.03 * rate)
        self.preroll_frames = int(preroll / 0.03)
        self.noise = None
        self.buf = np.zeros(0, np.float32)
        self.pre, self.seg = [], []
        self.active, self.quiet, self.voiced = False, 0, 0
        self.level = 0.0

    def feed(self, block):
        """Feed raw samples; returns a list of finished segments (at device rate)."""
        self.buf = np.concatenate([self.buf, block.astype(np.float32)])
        done = []
        while len(self.buf) >= self.frame:
            f, self.buf = self.buf[:self.frame], self.buf[self.frame:]
            rms = float(np.sqrt(np.mean(f ** 2))) + 1e-7
            self.level = rms
            if self.noise is None:
                self.noise = rms
            thr_on = max(self.noise * self.sensitivity, 0.003)
            thr_off = thr_on * 0.6
            if not self.active:
                self.noise = 0.97 * self.noise + 0.03 * min(rms, self.noise * 2)   # slow adapt
                self.pre = (self.pre + [f])[-self.preroll_frames:]
                if rms > thr_on:
                    self.active, self.seg, self.quiet, self.voiced = True, list(self.pre), 0, 0
            if self.active:
                self.seg.append(f)
                if rms > thr_off:
                    self.voiced += 1
                    self.quiet = 0
                else:
                    self.quiet += 1
                dur = len(self.seg) * 0.03
                if self.quiet * 0.03 >= self.pause or dur >= MAX_SEG:
                    if self.voiced * 0.03 >= self.min_speech:
                        done.append(np.concatenate(self.seg))
                    self.active, self.seg, self.pre = False, [], []
        return done

    def flush(self):
        """Close the running segment now (e.g. push-to-talk released). Returns it or None."""
        seg = None
        if self.active and self.voiced * 0.03 >= self.min_speech:
            seg = np.concatenate(self.seg)
        self.active, self.seg, self.pre, self.quiet, self.voiced = False, [], [], 0, 0
        return seg

    @property
    def speaking(self):
        return self.active
