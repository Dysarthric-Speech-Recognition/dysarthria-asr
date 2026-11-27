"""Evaluate one or more models on the held-out sentences (same test set for every model).

    venv\\Scripts\\python.exe pipeline\\evaluate.py --model models\\v2_lora
    venv\\Scripts\\python.exe pipeline\\evaluate.py --model openai/whisper-large-v3-turbo models\\v1

Writes results/<tag>_predictions.csv and appends WERs to results/summary.csv.
"""
import argparse
import csv
import os
import time
from collections import defaultdict

import torch

from common import MANIFEST, RESULTS_DIR, SPEAKER_DIR, load_audio, load_model, transcribe_batch, wer


def read_manifest(splits):
    with open(MANIFEST, encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["split"] in splits]


def run_eval(model, processor, rows, batch=8, beams=1, normalize=True):
    """Transcribe rows, return (predictions, {group: wer}). Groups: split/session and split overall."""
    preds = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        audios = [load_audio(os.path.join(SPEAKER_DIR, r["path"]), normalize=normalize, trim=True) for r in chunk]
        preds += transcribe_batch(model, processor, audios, num_beams=beams)
    groups = defaultdict(lambda: ([], []))
    for r, p in zip(rows, preds):
        for g in (r["split"], f'{r["split"]}/{r["session"]}'):
            groups[g][0].append(r["text"])
            groups[g][1].append(p)
    return preds, {g: wer(refs, hyps) for g, (refs, hyps) in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="model folder(s) or HF names")
    ap.add_argument("--splits", nargs="+", default=["test", "free"])
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-normalize", action="store_true", help="skip loudness normalisation")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = read_manifest(set(args.splits))
    print(f"{len(rows)} utterances from splits {args.splits}\n")

    for name in args.model:
        tag = os.path.basename(os.path.normpath(name))
        print(f"=== {name}")
        t0 = time.time()
        model, processor = load_model(name)
        preds, scores = run_eval(model, processor, rows, args.batch, args.beams, not args.no_normalize)
        secs = time.time() - t0

        with open(os.path.join(RESULTS_DIR, f"{tag}_predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "split", "session", "reference", "prediction"])
            for r, p in zip(rows, preds):
                w.writerow([r["path"], r["split"], r["session"], r["text"], p])

        new_file = not os.path.exists(os.path.join(RESULTS_DIR, "summary.csv"))
        with open(os.path.join(RESULTS_DIR, "summary.csv"), "a", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "model", "group", "wer", "beams", "normalized"])
            for g, v in scores.items():
                w.writerow([time.strftime("%Y-%m-%d %H:%M"), tag, g, f"{v:.4f}", args.beams,
                            not args.no_normalize])

        for g, v in scores.items():
            print(f"  WER {g:<12} {v * 100:6.1f} %")
        print(f"  ({secs:.0f} s)\n  examples:")
        for r, p in list(zip(rows, preds))[:: max(1, len(rows) // 6)]:
            print(f"    REF: {r['text']}\n    HYP: {p}")
        print()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
