"""Tokenise le corpus complet en fichiers binaires train.bin / val.bin (uint16).

Chaque document est suivi d'un token <|endoftext|> (style GPT). Les fichiers .bin
sont lus en memmap pendant l'entrainement : aucune limite de RAM.

Usage :
    python llm/prepare_data.py --corpus corpus/fineweb2_fr_1M.txt
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from tokenizers import Tokenizer

from corpus import iter_docs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus/fineweb2_fr_1M.txt")
    p.add_argument("--tokenizer", default="llm/tokenizer/tokenizer.json")
    p.add_argument("--out_dir", default="llm/data")
    p.add_argument("--val_every", type=int, default=200, help="1 doc sur N part en validation")
    p.add_argument("--batch_docs", type=int, default=2048, help="docs par lot d'encodage")
    p.add_argument("--max_docs", type=int, default=0, help="limite pour les tests (0 = tout)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    vocab_size = tok.get_vocab_size()
    assert vocab_size <= 65536, "vocab > 65536 : uint16 insuffisant"

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    f_train = open(train_path, "wb")
    f_val = open(val_path, "wb")

    counts = {"train": 0, "val": 0}
    n_docs = 0
    t0 = time.time()

    def flush(batch, is_val_flags):
        encodings = tok.encode_batch(batch)
        for enc, is_val in zip(encodings, is_val_flags):
            arr = np.array(enc.ids + [eot], dtype=np.uint16)
            if is_val:
                f_val.write(arr.tobytes())
                counts["val"] += len(arr)
            else:
                f_train.write(arr.tobytes())
                counts["train"] += len(arr)

    batch, flags = [], []
    for i, text in enumerate(iter_docs(args.corpus)):
        batch.append(text)
        flags.append(i % args.val_every == args.val_every - 1)
        if len(batch) >= args.batch_docs:
            flush(batch, flags)
            batch, flags = [], []
        n_docs = i + 1
        if n_docs % 50_000 == 0:
            dt = time.time() - t0
            total = counts["train"] + counts["val"]
            print(f"  {n_docs} docs | {total / 1e6:.0f}M tokens | {n_docs / dt:.0f} docs/s", flush=True)
        if args.max_docs and n_docs >= args.max_docs:
            break
    if batch:
        flush(batch, flags)

    f_train.close()
    f_val.close()

    meta = {
        "vocab_size": vocab_size,
        "eot_id": eot,
        "n_docs": n_docs,
        "train_tokens": counts["train"],
        "val_tokens": counts["val"],
        "tokenizer": args.tokenizer,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    dt = time.time() - t0
    print(f"\nTermine en {dt / 60:.1f} min :")
    print(f"  train : {counts['train']:,} tokens ({os.path.getsize(train_path) / 1e9:.2f} Go)")
    print(f"  val   : {counts['val']:,} tokens")
    print(f"  {n_docs:,} documents")


if __name__ == "__main__":
    main()
