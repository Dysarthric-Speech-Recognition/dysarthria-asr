"""Personal Whisper fine-tune for one speaker: LoRA (or VI LoRA) on the encoder, decoder frozen.

    venv\\Scripts\\python.exe pipeline\\train.py                      # LoRA, encoder only
    venv\\Scripts\\python.exe pipeline\\train.py --method vilora      # variational LoRA
    venv\\Scripts\\python.exe pipeline\\train.py --method fullenc --layers 8 --batch 2 --accum 4
                                                                  # full fine-tune of the lower encoder layers
    venv\\Scripts\\python.exe pipeline\\train.py --max-steps 5        # smoke test

Every epoch's weights are kept in <out>/epochs/; at the end the best epoch is merged into <out>
and the --avg-top best epochs are averaged into <out>_avg<K> (see average.py).

Why this setup:
- Dysarthria changes the *sound*, which the encoder models; the decoder is a German
  language model that already works. Freezing the decoder (as in DYSTINCT, KONVENS 2026)
  stops it from memorising the training sentences.
- LoRA fits into 6 GB VRAM and forgets less than full fine-tuning on ~1 h of data
  (Pokel et al. 2025); VI LoRA forgets even less.
- Labels start after <|startoftranscript|> (the model adds it itself; our first
  notebook version had it twice).

Output folder (default models/v2_<method>): adapter_best.pt, train_log.jsonl and,
at the end, a merged fp16 Whisper model that loads like any other.
"""
import argparse
import csv
import json
import math
import os
import random
import time

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import (DEFAULT_BASE, MANIFEST, MODELS_DIR, SPEAKER_DIR, SR, load_audio,
                    normalize_loudness)
from average import average_run, build_model
from evaluate import run_eval
from lora import inject_lora, kl_loss, sigma_ratio, trainable_state


# Data
def augment(audio, rng):
    f = rng.choice([0.9, 1.0, 1.0, 1.1])                       # speed perturbation
    if f != 1.0:
        audio = librosa.resample(audio, orig_sr=SR, target_sr=int(SR / f))
    audio = normalize_loudness(audio)
    audio = audio * 10 ** (rng.uniform(-4, 4) / 20)             # small level change
    if rng.random() < 0.3:                                      # background noise, SNR 15-35 dB
        snr = rng.uniform(15, 35)
        p = np.mean(audio ** 2) / 10 ** (snr / 10)
        audio = audio + np.random.default_rng(rng.randrange(1 << 30)).normal(0, math.sqrt(p), len(audio))
    return np.clip(audio, -1, 1).astype(np.float32)


class SpeakerSet(Dataset):
    def __init__(self, rows, processor, train):
        self.rows, self.proc, self.train = rows, processor, train
        self.start = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        self.rng = random.Random()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        audio = load_audio(os.path.join(SPEAKER_DIR, r["path"]), trim=True)
        audio = augment(audio, self.rng) if self.train else normalize_loudness(audio)
        feats = self.proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features[0]
        ids = self.proc.tokenizer(r["target"]).input_ids
        if ids[0] == self.start:
            ids = ids[1:]
        return feats, torch.tensor(ids)


def collate(batch):
    feats = torch.stack([b[0] for b in batch])
    n = max(len(b[1]) for b in batch)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, (_, ids) in enumerate(batch):
        labels[i, :len(ids)] = ids
    return feats, labels


def resume_state(model, opt, sched, out, ckpt_path, merge_only):
    """Restore an interrupted run. Uses checkpoint_last.pt (saved after every epoch) if present;
    otherwise falls back to adapter_best.pt + train_log.jsonl (fresh optimizer state)."""
    if merge_only:
        return float("nan"), 0, 0, 1
    if os.path.exists(ckpt_path):
        c = torch.load(ckpt_path)
        model.load_state_dict(c["adapter"], strict=False)
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        return c["best"], c["bad_epochs"], c["step"], c["epoch"] + 1
    with open(os.path.join(out, "train_log.jsonl"), encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    last_start = max(i for i, r in enumerate(lines) if "start" in r)
    epochs = [r for r in lines[last_start:] if "epoch" in r]
    if not epochs:
        raise SystemExit("Nothing to resume: no finished epoch in train_log.jsonl")
    best_rec = min(epochs, key=lambda r: r["wer_val"])
    model.load_state_dict(torch.load(os.path.join(out, "adapter_best.pt"))["adapter"], strict=False)
    for _ in range(epochs[-1]["step"]):
        sched.step()
    return best_rec["wer_val"], epochs[-1]["epoch"] - best_rec["epoch"], epochs[-1]["step"], epochs[-1]["epoch"] + 1


# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--method", choices=["lora", "vilora", "fullenc"], default="lora",
                    help="fullenc = fully fine-tune conv front-end + the lowest --layers encoder layers "
                         "(Project Euphonia recipe), no LoRA")
    ap.add_argument("--layers", type=int, default=8, help="fullenc: number of lower encoder layers to train")
    ap.add_argument("--part", choices=["encoder", "both"], default="encoder",
                    help="where adapters go; 'both' also adapts the decoder (more memorising risk)")
    ap.add_argument("--mlp", action="store_true", help="also adapt fc1/fc2 (more capacity)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 for LoRA, 1e-5 for fullenc")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="effective batch = batch * accum")
    ap.add_argument("--kl-weight", type=float, default=0.1)
    ap.add_argument("--sigma-frac", type=float, default=0.1,
                    help="vilora: initial sigma as a fraction of the prior sigma (0 = old behaviour, sigma 1.2e-4)")
    ap.add_argument("--rho-lr-mult", type=float, default=10.0, help="vilora: learning-rate multiplier for sigma")
    ap.add_argument("--avg-top", type=int, default=3, help="also save the average of the K best epochs (0 = off)")
    ap.add_argument("--patience", type=int, default=3, help="stop after N epochs without val improvement")
    ap.add_argument("--max-steps", type=int, default=0, help=">0: stop early (smoke test)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out (same other arguments as the first run)")
    ap.add_argument("--merge-only", action="store_true", help="skip training, just merge adapter_best.pt")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-5 if args.method == "fullenc" else 1e-4

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = args.out or os.path.join(MODELS_DIR, f"v2_{args.method}")
    os.makedirs(out, exist_ok=True)

    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train {len(train_rows)} takes / val {len(val_rows)} takes")

    processor = WhisperProcessor.from_pretrained(args.base, language="german", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base, dtype=torch.bfloat16).to("cuda")
    model.config.apply_spec_augment = True
    model.config.mask_time_prob, model.config.mask_time_length = 0.05, 10
    model.config.mask_feature_prob, model.config.mask_feature_length = 0.05, 10
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False

    wrapped = []
    if args.method == "fullenc":
        enc = model.model.encoder
        for m in [enc.conv1, enc.conv2] + list(enc.layers[:args.layers]):
            m.float()                                   # fp32 master weights for the trained part
            for p in m.parameters():
                p.requires_grad = True
    else:
        targets = ("q_proj", "k_proj", "v_proj", "out_proj") + (("fc1", "fc2") if args.mlp else ())
        kw = dict(r=args.rank, alpha=args.alpha, variational=args.method == "vilora", targets=targets,
                  sigma_frac=(args.sigma_frac or None) if args.method == "vilora" else None)
        wrapped = inject_lora(model, "encoder", **kw)
        if args.part == "both":
            wrapped += inject_lora(model, "decoder", **kw)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{args.method}: {len(wrapped)} adapted layers, {sum(p.numel() for p in trainable) / 1e6:.1f}M trainable params")

    train_dl = DataLoader(SpeakerSet(train_rows, processor, True), batch_size=args.batch, shuffle=True,
                          collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0)
    steps_per_epoch = math.ceil(len(train_dl) / args.accum)
    total = steps_per_epoch * args.epochs
    rho = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("_rho")]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith("_rho")]
    groups = [{"params": rest, "lr": args.lr}]
    if rho:
        groups.append({"params": rho, "lr": args.lr * args.rho_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total), total)

    best, bad_epochs, step, start_epoch, t0 = float("inf"), 0, 0, 1, time.time()
    ckpt_path = os.path.join(out, "checkpoint_last.pt")
    if args.resume or args.merge_only:
        best, bad_epochs, step, start_epoch = resume_state(model, opt, sched, out, ckpt_path, args.merge_only)
        print(f"Resuming at epoch {start_epoch} (step {step}, best val WER {best * 100:.1f}%)")
    if args.merge_only:
        start_epoch = args.epochs + 1

    log = open(os.path.join(out, "train_log.jsonl"), "a", encoding="utf-8")
    if not args.merge_only:
        log.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M"), **vars(args)}) + "\n")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        run_loss, run_kl, n = 0.0, 0.0, 0
        for i, (feats, labels) in enumerate(train_dl):
            feats, labels = feats.to("cuda", torch.bfloat16), labels.to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=feats, labels=labels).loss
            kl = kl_loss(wrapped)
            total_loss = loss
            if kl is not None:
                warm = min(1.0, step / max(1, steps_per_epoch))           # KL warm-up over epoch 1
                total_loss = loss + args.kl_weight * warm * kl
                run_kl += kl.item()
            (total_loss / args.accum).backward()
            run_loss += loss.item()
            n += 1
            if (i + 1) % args.accum == 0 or i + 1 == len(train_dl):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    msg = f"ep {epoch} step {step}/{total} loss {run_loss / n:.3f}"
                    msg += f" kl {run_kl / n:.3f}" if kl is not None else ""
                    print(msg + f"  lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s"
                          f"  gpu {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break

        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):      # fullenc mixes fp32 and bf16 layers
            _, scores = run_eval(model, processor, val_rows, batch=8)
        val_wer = scores["val"]
        rec = {"epoch": epoch, "step": step, "train_loss": run_loss / max(n, 1), **{f"wer_{k}": v for k, v in scores.items()}}
        sr = sigma_ratio(wrapped)
        if sr is not None:
            rec["sigma_ratio"] = sr
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"== epoch {epoch}: val WER {val_wer * 100:.1f}%  " +
              "  ".join(f"{k} {v * 100:.1f}%" for k, v in scores.items() if "/" in k) +
              (f"  sigma/prior {sr:.3f}" if sr is not None else ""), flush=True)

        os.makedirs(os.path.join(out, "epochs"), exist_ok=True)
        torch.save({"state": trainable_state(model, torch.float16), "args": vars(args),
                    "meta": {"epoch": epoch, "wer_val": val_wer}},
                   os.path.join(out, "epochs", f"epoch_{epoch:02d}.pt"))
        if val_wer < best:
            best, bad_epochs = val_wer, 0
            torch.save({"adapter": trainable_state(model), "args": vars(args)}, os.path.join(out, "adapter_best.pt"))
            print("   saved best weights")
        else:
            bad_epochs += 1
        torch.save({"adapter": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "bad_epochs": bad_epochs}, ckpt_path)
        if (args.max_steps and step >= args.max_steps) or bad_epochs >= args.patience:
            break

    # best epoch -> plain fp16 Whisper; plus the average of the best K epochs
    # (training ran on bf16 base weights; applying the result to a fresh fp32 copy keeps full precision)
    del model, opt
    torch.cuda.empty_cache()
    state = torch.load(os.path.join(out, "adapter_best.pt"))["adapter"]
    model = build_model(args.base, [state], args.alpha / args.rank)
    model.to(torch.float16).save_pretrained(out)
    processor.save_pretrained(out)
    print(f"\nBest val WER {best * 100:.1f}%. Merged model saved to {out}")
    if args.avg_top > 1 and len(os.listdir(os.path.join(out, "epochs"))) >= args.avg_top:
        del model
        average_run(out, args.avg_top)
    print("Next: venv\\Scripts\\python.exe pipeline\\evaluate.py --model", out)


if __name__ == "__main__":
    main()
