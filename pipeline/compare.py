"""Compare models on the test set with bootstrap confidence intervals.

    venv\\Scripts\\python.exe pipeline\\compare.py v3_vilora v4_fullenc v4_fullenc_avg3

Reads results/<model>_predictions.csv (written by evaluate.py). The first model is the reference.
Resampling is done over *sentences* (all takes of a sentence together), because takes of the same
sentence are not independent. "P(better)" = share of resamples in which the model beats the reference.
"""
import argparse
import collections
import csv
import os
import re
import sys

import jiwer
import numpy as np

from common import RESULTS_DIR, norm_eval


def group_of(r):
    if r["session"] == "s2":
        n = int(re.search(r"s(\d+)_", r["path"]).group(1))
        return "s2 new (291+)" if n > 290 else "s2 old"
    return r["session"]


def load(model):
    path = os.path.join(RESULTS_DIR, f"{model}_predictions.csv")
    with open(path, encoding="utf-8-sig") as f:
        return {r["path"]: r for r in csv.DictReader(f) if r["split"] == "test"}


def errors(r):
    ref, hyp = norm_eval(r["reference"]), norm_eval(r["prediction"])
    o = jiwer.process_words(ref, hyp if hyp else "<empty>")
    return o.substitutions + o.deletions + o.insertions, len(ref.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()

    data = [load(m) for m in args.models]
    paths = sorted(set.intersection(*[set(d) for d in data]))
    E = np.array([[errors(d[p]) for p in paths] for d in data])          # model x take x (err, words)
    groups = [group_of(data[0][p]) for p in paths]
    sent = collections.defaultdict(list)
    for i, p in enumerate(paths):
        sent[norm_eval(data[0][p]["reference"])].append(i)
    S = list(sent.values())
    rng = np.random.default_rng(0)
    boots = [np.concatenate([S[j] for j in rng.integers(0, len(S), len(S))]) for _ in range(args.n)]

    def wer(m, idx):
        e = E[m, idx].sum(0)
        return e[0] / e[1]

    print(f"test: {len(paths)} takes, {len(S)} sentences, {E[0, :, 1].sum()} words; reference = {args.models[0]}\n")
    print(f"{'model':32} {'WER':>6} {'95% CI':>15} {'vs ref':>8} {'diff 95% CI':>16} {'P(better)':>9}")
    all_idx = np.arange(len(paths))
    for m, name in enumerate(args.models):
        w = np.array([wer(m, b) for b in boots]) * 100
        line = f"{name:32} {wer(m, all_idx) * 100:5.1f}% [{np.percentile(w, 2.5):5.1f}, {np.percentile(w, 97.5):5.1f}]"
        if m:
            d = np.array([wer(0, b) - wer(m, b) for b in boots]) * 100
            line += f" {(wer(0, all_idx) - wer(m, all_idx)) * 100:+7.1f}  [{np.percentile(d, 2.5):+5.1f}, {np.percentile(d, 97.5):+5.1f}] {np.mean(d > 0):9.2f}"
        print(line)

    print("\nper group (WER %):")
    names = sorted(set(groups))
    print(f"{'model':32} " + " ".join(f"{g:>14}" for g in names))
    for m, name in enumerate(args.models):
        cells = []
        for g in names:
            idx = np.array([i for i, x in enumerate(groups) if x == g])
            cells.append(f"{wer(m, idx) * 100:13.1f}%")
        print(f"{name:32} " + " ".join(cells))


if __name__ == "__main__":
    sys.exit(main())
