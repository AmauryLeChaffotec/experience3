"""Fine-tuning supervise (SFT) : transforme le modele de base en modele instruct.

Part du checkpoint de pre-entrainement et continue l'entrainement sur les
conversations preparees par prepare_sft.py, avec la loss appliquee uniquement
sur les reponses de l'assistant (reference : InstructGPT, Post-training/).

Usage :
    python llm/train_sft.py
    python llm/train_sft.py --init_from llm/out/pretrain/ckpt_best.pt --epochs 2
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from model import GPT, ModelConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="llm/data")
    p.add_argument("--name", default="sft", help="nom du run -> llm/out/<name>")
    p.add_argument("--out_dir", default="", help="dossier de sortie (prioritaire sur --name)")
    p.add_argument("--init_from", default="llm/out/small/ckpt_best.pt",
                   help="checkpoint du modele de base a affiner")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true", help="torch.compile (necessite triton)")
    return p.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA indisponible"
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    out_dir = args.out_dir or os.path.join("llm/out", args.name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(args.data_dir, "sft_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    block_size = meta["block_size"]
    row_len = block_size + 1

    def load_split(split):
        x = np.memmap(os.path.join(args.data_dir, f"sft_{split}.bin"), dtype=np.uint16, mode="r")
        m = np.memmap(os.path.join(args.data_dir, f"sft_{split}_mask.bin"), dtype=np.uint8, mode="r")
        n = meta[f"n_{split}_rows"]
        return x.reshape(n, row_len), m.reshape(n, row_len)

    train_x, train_m = load_split("train")
    val_x, val_m = load_split("val")

    def make_batch(xs, ms, idx):
        rows = torch.from_numpy(xs[idx].astype(np.int64))
        mask = torch.from_numpy(ms[idx].astype(np.int64))
        x = rows[:, :-1]
        y = rows[:, 1:].clone()
        y[mask[:, 1:] == 0] = -100  # loss uniquement sur les reponses de l'assistant
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    # --- modele initialise depuis le pre-entrainement ---
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_args"])
    assert cfg.block_size == block_size, (
        f"block_size du modele ({cfg.block_size}) != donnees SFT ({block_size})"
    )
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Initialise depuis {args.init_from} (step {ckpt.get('step', '?')}, "
          f"val loss {ckpt.get('val_loss', float('nan')):.4f})")

    optimizer = model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.95), "cuda")
    raw_model = model
    if args.compile:
        model = torch.compile(model)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    rows_per_step = args.micro_batch_size * args.grad_accum
    steps_per_epoch = len(train_x) // rows_per_step
    max_steps = steps_per_epoch * args.epochs
    warmup = max(10, int(max_steps * args.warmup_frac))
    print(f"{len(train_x)} lignes | {steps_per_epoch} steps/epoque | {max_steps} steps au total")

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        ratio = (step - warmup) / max(1, max_steps - warmup)
        return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))) * (args.lr - args.min_lr)

    @torch.no_grad()
    def estimate_val_loss():
        model.eval()
        losses = []
        for start in range(0, min(len(val_x), 512), args.micro_batch_size):
            idx = np.arange(start, min(start + args.micro_batch_size, len(val_x)))
            x, y = make_batch(val_x, val_m, idx)
            with autocast:
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return float(np.mean(losses))

    def save_ckpt(path, step, val_loss):
        torch.save(
            {
                "model": raw_model.state_dict(),
                "model_args": asdict(cfg),
                "step": step,
                "val_loss": val_loss,
                "train_args": vars(args),
            },
            path,
        )

    def write_info(step, val_loss):
        info = {
            "name": args.name, "type": "instruct",
            "n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
            "block_size": cfg.block_size,
            "params_m": round(raw_model.num_params() / 1e6, 1),
            "steps": step, "epochs": args.epochs,
            "init_from": args.init_from,
            "val_loss": round(val_loss, 4),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

    best_val = float("inf")
    step = 0
    model.train()
    t0 = time.time()
    running_loss, n_loss = 0.0, 0

    for epoch in range(args.epochs):
        perm = np.random.permutation(len(train_x))
        for s in range(steps_per_epoch):
            lr = get_lr(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            base = s * rows_per_step
            for micro in range(args.grad_accum):
                lo = base + micro * args.micro_batch_size
                idx = np.sort(perm[lo : lo + args.micro_batch_size])
                x, y = make_batch(train_x, train_m, idx)
                with autocast:
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()
                running_loss += loss.item()
                n_loss += 1

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_interval == 0:
                torch.cuda.synchronize()
                dt = time.time() - t0
                print(f"epoque {epoch + 1} | step {step}/{max_steps} | "
                      f"loss {running_loss / n_loss:.4f} | lr {lr:.2e} | "
                      f"{args.log_interval * rows_per_step / dt:.0f} lignes/s", flush=True)
                running_loss, n_loss = 0.0, 0
                t0 = time.time()

            if step % args.eval_interval == 0 or step == max_steps:
                val_loss = estimate_val_loss()
                print(f"  eval step {step} | val {val_loss:.4f}", flush=True)
                save_ckpt(os.path.join(out_dir, "ckpt.pt"), step, val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    save_ckpt(os.path.join(out_dir, "ckpt_best.pt"), step, val_loss)
                    print(f"  nouveau meilleur checkpoint (val {best_val:.4f})", flush=True)
                write_info(step, val_loss)
                t0 = time.time()

    print(f"SFT termine ({out_dir}). Teste-le : python llm/serve.py")


if __name__ == "__main__":
    main()
