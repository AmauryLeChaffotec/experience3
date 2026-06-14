"""Generation de texte avec un checkpoint (modele de base : continuation de texte).

Usage :
    python llm/generate.py --prompt "La France est"
    python llm/generate.py --ckpt llm/out/pretrain/ckpt_best.pt --num_samples 3
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from tokenizers import Tokenizer

from model import GPT, ModelConfig

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_args"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="llm/out/pretrain/ckpt_best.pt")
    p.add_argument("--tokenizer", default="llm/tokenizer/tokenizer.json")
    p.add_argument("--prompt", default="Il etait une fois")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=-1, help="-1 = aleatoire")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.seed >= 0:
        torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    model, ckpt = load_model(args.ckpt, device)
    print(f"Checkpoint : step {ckpt.get('step', '?')}, val loss {ckpt.get('val_loss', float('nan')):.4f}\n")

    ids = tok.encode(args.prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for i in range(args.num_samples):
        with torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            out = model.generate(
                x, args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                stop_ids={eot},
            )
        text = tok.decode(out[0].tolist())
        print(f"--- echantillon {i + 1} ---")
        print(text)
        print()


if __name__ == "__main__":
    main()
