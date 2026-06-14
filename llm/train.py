"""Pre-entrainement du modele (prediction du token suivant) sur train.bin.

Boucle de type nanoGPT, concue pour l'iteration rapide :
  - budget en TEMPS (--minutes) plutot qu'en steps : tu fixes 15 min, ca s'arrete
    a 15 min et sauvegarde un modele testable.
  - presets de taille (--preset nano|micro|small|base) pour scaler les parametres.
  - chaque run ecrit dans son propre dossier (llm/out/<name>) avec un info.json,
    pour que le frontend liste et compare les modeles.

Exemples :
    python llm/train.py                                  # preset small, 15 min
    python llm/train.py --preset micro --minutes 5 --name test1
    python llm/train.py --preset base --minutes 0 --max_steps 5000 --name grand
    python llm/train.py --name small --resume            # reprendre un run

References : LLaMA / Scaling Laws / Chinchilla (dossier Pretraining/).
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

# Tailles de modele. n_head doit diviser n_embd (head_dim = 64 partout).
PRESETS = {
    "nano":  dict(n_layer=4,  n_head=4,  n_embd=256),   # ~7M params, sanity check
    "micro": dict(n_layer=6,  n_head=8,  n_embd=512),   # ~25M, rapide, francais lisible
    "small": dict(n_layer=8,  n_head=10, n_embd=640),   # ~50M, bon compromis 15 min
    "base":  dict(n_layer=12, n_head=12, n_embd=768),   # ~110M, qualite max (lent)
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="llm/data")
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--name", default="", help="nom du run -> llm/out/<name> (defaut: le preset)")
    p.add_argument("--out_dir", default="", help="dossier de sortie (prioritaire sur --name)")
    p.add_argument("--resume", action="store_true")
    # budget : temps OU steps
    p.add_argument("--minutes", type=float, default=15.0, help="duree max d'entrainement (0 = illimite)")
    p.add_argument("--max_steps", type=int, default=0, help="nb de steps (0 = auto depuis --minutes)")
    # surcharges d'architecture (sinon prises du preset)
    p.add_argument("--n_layer", type=int, default=0)
    p.add_argument("--n_head", type=int, default=0)
    p.add_argument("--n_embd", type=int, default=0)
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.0)
    # optimisation
    p.add_argument("--micro_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=8)  # 16*1024*8 = 131k tokens/step
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup_steps", type=int, default=60)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # divers
    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--eval_iters", type=int, default=40)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--compile", action="store_true", help="torch.compile (necessite triton)")
    return p.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA indisponible"
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    out_dir = args.out_dir or os.path.join("llm/out", args.name or args.preset)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(args.data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]

    train_path = os.path.join(args.data_dir, "train.bin")
    val_path = os.path.join(args.data_dir, "val.bin")

    def get_batch(split):
        data = np.memmap(train_path if split == "train" else val_path, dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - args.block_size - 1, (args.micro_batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + args.block_size].astype(np.int64)) for i in ix])
        return (
            x.pin_memory().to(device, non_blocking=True),
            y.pin_memory().to(device, non_blocking=True),
        )

    arch = dict(PRESETS[args.preset])
    if args.n_layer: arch["n_layer"] = args.n_layer
    if args.n_head:  arch["n_head"] = args.n_head
    if args.n_embd:  arch["n_embd"] = args.n_embd
    cfg = ModelConfig(
        vocab_size=vocab_size, block_size=args.block_size, dropout=args.dropout, **arch
    )
    model = GPT(cfg).to(device)
    params_m = model.num_params() / 1e6
    print(f"Preset '{args.preset}' -> {params_m:.1f}M parametres (hors embeddings) | {cfg}")

    optimizer = model.configure_optimizers(
        args.weight_decay, args.lr, (args.beta1, args.beta2), "cuda"
    )

    start_step = 0
    best_val = float("inf")
    tokens_seen = 0
    if args.resume:
        ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val = ckpt.get("best_val", float("inf"))
        tokens_seen = ckpt.get("tokens_seen", 0)
        print(f"Reprise au step {start_step} (best val loss : {best_val:.4f})")

    raw_model = model
    if args.compile:
        model = torch.compile(model)

    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    tokens_per_step = args.micro_batch_size * args.block_size * args.grad_accum
    budget_s = args.minutes * 60 if args.minutes > 0 else None

    # Horizon du schedule cosinus : soit fixe (--max_steps), soit calibre en direct
    # depuis le debit mesure pour finir l'annealing pile a la fin du budget temps.
    if args.max_steps > 0:
        lr_decay_steps = args.max_steps
        hard_max_steps = args.max_steps
    else:
        lr_decay_steps = None
        hard_max_steps = 10_000_000  # borne de securite ; c'est le temps qui arrete

    warmup = args.warmup_steps

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        if lr_decay_steps is None:
            return args.lr  # pas encore calibre (on est forcement en warmup)
        if step >= lr_decay_steps:
            return args.min_lr
        ratio = (step - warmup) / max(1, lr_decay_steps - warmup)
        return args.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (args.lr - args.min_lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                with autocast:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def save_ckpt(path, step, val_loss):
        torch.save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_args": asdict(cfg),
                "step": step,
                "val_loss": val_loss,
                "best_val": best_val,
                "tokens_seen": tokens_seen,
                "train_args": vars(args),
            },
            path,
        )

    def write_info(step, val_loss):
        info = {
            "name": args.name or args.preset,
            "type": "base",
            "preset": args.preset,
            "n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
            "block_size": cfg.block_size,
            "params_m": round(params_m, 1),
            "steps": step + 1,
            "tokens_seen": tokens_seen,
            "minutes": args.minutes,
            "val_loss": round(val_loss, 4),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

    if budget_s:
        print(f"Budget : {args.minutes:.0f} min | {tokens_per_step:,} tokens/step | "
              f"sortie -> {out_dir}")
    else:
        print(f"Budget : {hard_max_steps if args.max_steps else '?'} steps | "
              f"{tokens_per_step * (args.max_steps or 0) / 1e9:.2f} Md tokens | sortie -> {out_dir}")

    model.train()
    x, y = get_batch("train")
    t0 = time.time()
    running_loss = 0.0
    t_budget0 = None          # debut du chrono budget (apres compile)
    calib_t = calib_s = None  # points de calibration du debit
    last_val = float("inf")
    stop = False

    try:
        for step in range(start_step, hard_max_steps):
            lr = get_lr(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            for micro in range(args.grad_accum):
                with autocast:
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                x, y = get_batch("train")  # prefetch pendant le backward
                loss.backward()
                running_loss += loss.item()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tokens_seen += tokens_per_step

            if t_budget0 is None:
                torch.cuda.synchronize()
                t_budget0 = time.time()  # exclut la compilation du budget

            # calibration du debit -> fixe l'horizon du cosinus
            if budget_s and lr_decay_steps is None:
                if step == start_step + 10:
                    torch.cuda.synchronize()
                    calib_t, calib_s = time.time(), step
                elif step == start_step + 30:
                    torch.cuda.synchronize()
                    tok_s = tokens_per_step * (step - calib_s) / (time.time() - calib_t)
                    remaining = budget_s - (time.time() - t_budget0)
                    lr_decay_steps = step + max(1, int(remaining * tok_s / tokens_per_step))
                    print(f"  calibrage : {tok_s / 1e3:.0f}k tok/s -> ~{lr_decay_steps} steps dans le budget", flush=True)

            if (step + 1) % args.log_interval == 0:
                torch.cuda.synchronize()
                dt = time.time() - t0
                tok_s = tokens_per_step * args.log_interval / dt
                avg_loss = running_loss / args.log_interval
                if budget_s:
                    left = max(0.0, budget_s - (time.time() - t_budget0)) / 60
                    prog = f"{left:.1f} min restantes"
                else:
                    eta_h = (hard_max_steps - step - 1) * tokens_per_step / tok_s / 3600
                    prog = f"ETA {eta_h:.1f}h"
                print(f"step {step + 1:5d} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                      f"{tok_s / 1e3:.0f}k tok/s | {prog}", flush=True)
                running_loss = 0.0
                t0 = time.time()

            if budget_s and time.time() - t_budget0 >= budget_s:
                stop = True

            if (step + 1) % args.eval_interval == 0 or stop or step + 1 == hard_max_steps:
                losses = estimate_loss()
                last_val = losses["val"]
                print(f"  eval step {step + 1} | train {losses['train']:.4f} | val {losses['val']:.4f}", flush=True)
                save_ckpt(os.path.join(out_dir, "ckpt.pt"), step, losses["val"])
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    save_ckpt(os.path.join(out_dir, "ckpt_best.pt"), step, losses["val"])
                    print(f"  nouveau meilleur checkpoint (val {best_val:.4f})", flush=True)
                write_info(step, losses["val"])
                t0 = time.time()

            if stop:
                print(f"Budget temps atteint au step {step + 1}.")
                break
    except KeyboardInterrupt:
        print("\nInterruption manuelle : sauvegarde du checkpoint...")
        losses = estimate_loss()
        save_ckpt(os.path.join(out_dir, "ckpt.pt"), step, losses["val"])
        if losses["val"] < best_val:
            save_ckpt(os.path.join(out_dir, "ckpt_best.pt"), step, losses["val"])
        write_info(step, losses["val"])

    print(f"Termine. Modele dans {out_dir} (best val {best_val:.4f}). "
          f"Teste-le : python llm/serve.py")


if __name__ == "__main__":
    main()
