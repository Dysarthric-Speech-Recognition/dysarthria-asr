"""Build one manifest for all of one speaker's recordings with a leak-free train/val/test split.

    venv\\Scripts\\python.exe pipeline\\prepare_data.py

- All takes of the same sentence land in the same split, so the test set only
  contains sentences the model never heard during training.
- Splits are sticky: sentences already in manifest.csv keep their split, so adding
  a new recording session later does not reshuffle the test set (--reshuffle to override).
- Free-speech clips in test_audios/ become split "free" (never trained on).
- Live takes from asr_app.py with a typed correction are added as session "live".

Output: data/speaker/manifest.csv
"""
import argparse
import csv
import os
import random
from collections import defaultdict

import numpy as np
import soundfile as sf

from common import AUDIO_DIR, MANIFEST, SPEAKER_DIR, clean_target, load_audio, sentence_key

SOURCES = [
    # (csv file, session name)
    ("transcripts.csv", "s1"),
    ("session2_recorded.csv", "s2"),
]
FREE_DIR = os.path.join(SPEAKER_DIR, "test_audios")
FREE_PREFIX = "test1 - "
FREE_TEXT_FIX = {"also mal erlich": "also mal ehrlich"}

TEST_FRAC, VAL_FRAC = 0.15, 0.10
SEED = 1234


def subset_of(filename, session):
    if session == "s1":
        return "s1_long" if filename.startswith("t") else "s1_short"
    return session


def audio_stats(path):
    a = load_audio(path)
    peak = float(np.max(np.abs(a))) if len(a) else 0.0
    rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
    rms_db = 20 * np.log10(rms + 1e-9)
    flags = []
    if peak >= 0.99:
        flags.append("clipped")
    if rms_db < -45:
        flags.append("quiet")
    dur = sf.info(path).duration
    if dur > 30:
        flags.append("too_long")
    return dur, peak, rms_db, ";".join(flags)


def read_rows():
    rows = []
    for fname, session in SOURCES:
        with open(os.path.join(SPEAKER_DIR, fname), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                fn, text = r["filename"].strip(), r["transcript"].strip()
                if not text:
                    continue
                rows.append({"path": os.path.join("audio", fn), "text": text, "session": session,
                             "subset": subset_of(fn, session)})
    # live takes from asr_app.py that someone corrected (double-click in the list)
    live_root = os.path.join(SPEAKER_DIR, "live")
    for day in sorted(os.listdir(live_root)) if os.path.isdir(live_root) else []:
        log = os.path.join(live_root, day, "log.csv")
        if os.path.exists(log):
            with open(log, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["corrected"].strip():
                        rows.append({"path": os.path.join("live", day, r["filename"]),
                                     "text": r["corrected"].strip(), "session": "live", "subset": "live"})
    for fn in sorted(os.listdir(FREE_DIR)):
        if fn.lower().endswith(".wav") and fn.startswith(FREE_PREFIX):
            text = os.path.splitext(fn[len(FREE_PREFIX):])[0].strip()
            text = FREE_TEXT_FIX.get(text, text)
            rows.append({"path": os.path.join("test_audios", fn), "text": text, "session": "free",
                         "subset": "free"})
    return rows


def assign_splits(rows, old_splits):
    groups = defaultdict(list)
    for r in rows:
        r["sentence_key"] = sentence_key(r["text"])
        groups[r["sentence_key"]].append(r)

    split_of = {}
    by_stratum = defaultdict(list)
    for key, rs in groups.items():
        if any(r["session"] == "free" for r in rs):
            # the free clips were recorded in May; the same sentences were later scripted in
            # session 2, so those takes must stay out of training too
            split_of[key] = "test"
        elif key in old_splits:
            split_of[key] = old_splits[key]
        else:
            by_stratum[rs[0]["subset"]].append(key)

    rng = random.Random(SEED)
    for stratum, keys in sorted(by_stratum.items()):
        keys.sort()
        rng.shuffle(keys)
        n_test = round(len(keys) * TEST_FRAC)
        n_val = round(len(keys) * VAL_FRAC)
        for i, k in enumerate(keys):
            split_of[k] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    for r in rows:
        r["split"] = "free" if r["session"] == "free" else split_of[r["sentence_key"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reshuffle", action="store_true", help="ignore splits from an existing manifest")
    args = ap.parse_args()

    old_splits = {}
    if os.path.exists(MANIFEST) and not args.reshuffle:
        with open(MANIFEST, encoding="utf-8-sig") as f:
            old_splits = {r["sentence_key"]: r["split"] for r in csv.DictReader(f) if r["split"] != "free"}

    rows = read_rows()
    missing = [r["path"] for r in rows if not os.path.exists(os.path.join(SPEAKER_DIR, r["path"]))]
    if missing:
        print(f"WARNING: {len(missing)} audio files missing, skipped: {missing[:5]}")
        rows = [r for r in rows if r["path"] not in missing]

    print(f"Checking {len(rows)} audio files ...")
    for r in rows:
        r["target"] = clean_target(r["text"])
        dur, peak, rms_db, flags = audio_stats(os.path.join(SPEAKER_DIR, r["path"]))
        r.update(duration=round(dur, 2), peak=round(peak, 3), rms_db=round(rms_db, 1), flags=flags)

    assign_splits(rows, old_splits)

    cols = ["path", "text", "target", "session", "subset", "sentence_key", "split",
            "duration", "peak", "rms_db", "flags"]
    with open(MANIFEST, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Summary
    print(f"\nWrote {MANIFEST}\n")
    print(f"{'split':<6} {'session':<8} {'takes':>6} {'sentences':>10} {'minutes':>8}")
    agg = defaultdict(lambda: [0, set(), 0.0])
    for r in rows:
        a = agg[(r["split"], r["session"])]
        a[0] += 1
        a[1].add(r["sentence_key"])
        a[2] += r["duration"]
    for (split, session), (n, keys, secs) in sorted(agg.items()):
        print(f"{split:<6} {session:<8} {n:>6} {len(keys):>10} {secs / 60:>8.1f}")

    print("\nLoudness per session (mean RMS dBFS / mean peak):")
    for s in sorted({r["session"] for r in rows}):
        rs = [r for r in rows if r["session"] == s]
        print(f"  {s:<6} {np.mean([r['rms_db'] for r in rs]):6.1f} dB   peak {np.mean([r['peak'] for r in rs]):.2f}")
    flagged = [r for r in rows if r["flags"]]
    if flagged:
        print(f"\nFlagged takes ({len(flagged)}): " +
              ", ".join(f"{os.path.basename(r['path'])}[{r['flags']}]" for r in flagged[:15]) +
              (" ..." if len(flagged) > 15 else ""))


if __name__ == "__main__":
    main()
