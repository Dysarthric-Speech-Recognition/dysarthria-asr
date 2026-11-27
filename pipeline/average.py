"""Build a plain fp16 Whisper from one or several saved training states (checkpoint averaging).

    venv\\Scripts\\python.exe pipeline\\average.py models\\v4_fullenc --top 3

Averaging the weights of the best few epochs smooths out the epoch-to-epoch noise of a
small validation set (the SAP Challenge 2025 winner used checkpoint averaging).
LoRA epochs are averaged in weight space (mean of scale * B @ A), not A and B separately,
because B @ A is not linear in (A, B).
Output: <run>_avg<K>, loads like any other model folder.
"""
import argparse
import glob
import json
import os

import torch


def build_model(base, states, alpha_over_rank=None):
    """Fresh fp32 base model with the mean of `states` applied. Returns the model (fp32, CPU)."""
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
    sd = model.state_dict()
    lora_prefixes = sorted({k[:-2] for k in states[0] if k.endswith(".A")})
    with torch.no_grad():
        if lora_prefixes:
            for p in lora_prefixes:
                delta = sum(s[p + ".B"].float() @ s[p + ".A"].float() for s in states) / len(states)
                sd[p + ".weight"] += delta * alpha_over_rank
        else:
            for k in states[0]:
                sd[k].copy_(sum(s[k].float() for s in states) / len(states))
    return model


def epoch_files(run_dir):
    """[(val_wer, epoch, path)] for every epoch state saved by train.py."""
    out = []
    for f in glob.glob(os.path.join(run_dir, "epochs", "epoch_*.pt")):
        meta = torch.load(f, map_location="cpu", weights_only=False)["meta"]
        out.append((meta["wer_val"], meta["epoch"], f))
    return sorted(out)


def average_run(run_dir, top=3, out_dir=None):
    from transformers import WhisperProcessor

    files = epoch_files(run_dir)[:top]
    if not files:
        raise SystemExit(f"no epoch states in {run_dir}/epochs")
    first = torch.load(files[0][2], map_location="cpu", weights_only=False)
    args = first["args"]
    states = [first["state"]] + [torch.load(f, map_location="cpu", weights_only=False)["state"] for _, _, f in files[1:]]
    model = build_model(args["base"], states, args["alpha"] / args["rank"])
    out_dir = out_dir or f"{os.path.normpath(run_dir)}_avg{top}"
    model.to(torch.float16).save_pretrained(out_dir)
    WhisperProcessor.from_pretrained(args["base"], language="german", task="transcribe").save_pretrained(out_dir)
    with open(os.path.join(out_dir, "averaged_from.json"), "w", encoding="utf-8") as f:
        json.dump([{"epoch": e, "val_wer": w} for w, e, _ in files], f, indent=1)
    print(f"Averaged epochs {[e for _, e, _ in files]} (val WER {[round(w * 100, 1) for w, _, _ in files]}) -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--top", type=int, default=3, help="average the K epochs with the best val WER")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    average_run(a.run_dir, a.top, a.out)
