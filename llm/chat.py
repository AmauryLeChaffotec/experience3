"""Interface de discussion avec le modele instruct (apres SFT).

Usage :
    python llm/chat.py
    python llm/chat.py --ckpt llm/out/sft/ckpt_best.pt --temperature 0.7

Commandes : /reset (vider l'historique), /quit (quitter).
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


def build_prompt_ids(history, tok, ids_special):
    """Historique -> ids ChatML, termine par l'en-tete assistant (pret a generer)."""
    im_start, im_end = ids_special["im_start"], ids_special["im_end"]
    nl = tok.encode("\n").ids
    ids = []
    for msg in history:
        ids += [im_start] + tok.encode(msg["role"] + "\n").ids
        ids += tok.encode(msg["content"]).ids
        ids += [im_end] + nl
    ids += [im_start] + tok.encode("assistant\n").ids
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="llm/out/sft/ckpt_best.pt")
    p.add_argument("--tokenizer", default="llm/tokenizer/tokenizer.json")
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=0.95)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(args.tokenizer)
    ids_special = {
        "eot": tok.token_to_id("<|endoftext|>"),
        "im_start": tok.token_to_id("<|im_start|>"),
        "im_end": tok.token_to_id("<|im_end|>"),
    }
    stop_ids = {ids_special["eot"], ids_special["im_end"]}

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_args"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Modele charge ({model.num_params() / 1e6:.0f}M params, val loss {ckpt.get('val_loss', float('nan')):.4f})")
    print("Tape ta question (/reset pour vider l'historique, /quit pour quitter)\n")

    history = []
    while True:
        try:
            user = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = []
            print("(historique vide)\n")
            continue

        history.append({"role": "user", "content": user})
        ids = build_prompt_ids(history, tok, ids_special)
        # tronque l'historique au contexte du modele (garde de la place pour la reponse)
        max_prompt = cfg.block_size - args.max_new_tokens
        if len(ids) > max_prompt:
            while len(history) > 1 and len(ids) > max_prompt:
                history.pop(0)
                ids = build_prompt_ids(history, tok, ids_special)
            ids = ids[-max_prompt:]

        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            out = model.generate(
                x, args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                stop_ids=stop_ids,
            )
        new_ids = out[0, len(ids):].tolist()
        new_ids = [t for t in new_ids if t not in stop_ids]
        answer = tok.decode(new_ids).strip()
        print(f"\nModele > {answer}\n")
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
