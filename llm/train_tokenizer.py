"""Entraine un tokenizer BPE byte-level (vocab 32k) sur un echantillon du corpus.

Usage :
    python llm/train_tokenizer.py --corpus corpus/fineweb2_fr_1M.txt
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from corpus import iter_docs

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]


def sample_texts(path, max_chars, stride):
    """Echantillonne 1 document sur `stride`, jusqu'a `max_chars` caracteres."""
    total = 0
    n = 0
    for i, text in enumerate(iter_docs(path)):
        if i % stride != 0:
            continue
        yield text
        total += len(text)
        n += 1
        if n % 10000 == 0:
            print(f"  ... {n} docs echantillonnes, {total / 1e6:.0f}M caracteres", flush=True)
        if total >= max_chars:
            return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus/fineweb2_fr_1M.txt")
    p.add_argument("--out_dir", default="llm/tokenizer")
    p.add_argument("--vocab_size", type=int, default=32768)
    p.add_argument("--max_chars", type=int, default=200_000_000)
    p.add_argument("--stride", type=int, default=20)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    t0 = time.time()
    print(f"Entrainement du tokenizer (vocab={args.vocab_size}) sur ~{args.max_chars / 1e6:.0f}M caracteres...", flush=True)
    tokenizer.train_from_iterator(sample_texts(args.corpus, args.max_chars, args.stride), trainer=trainer)

    out_path = os.path.join(args.out_dir, "tokenizer.json")
    tokenizer.save(out_path)
    print(f"Tokenizer sauvegarde dans {out_path} ({time.time() - t0:.0f}s)")

    # Verification rapide
    phrase = "Bonjour, je suis un modele de langage entraine sur un corpus francais."
    enc = tokenizer.encode(phrase)
    print(f"Test : {len(phrase)} caracteres -> {len(enc.ids)} tokens ({len(phrase) / len(enc.ids):.2f} car/token)")
    print(f"Round-trip OK : {tokenizer.decode(enc.ids) == phrase}")
    for t in SPECIAL_TOKENS:
        print(f"  {t} -> id {tokenizer.token_to_id(t)}")


if __name__ == "__main__":
    main()
