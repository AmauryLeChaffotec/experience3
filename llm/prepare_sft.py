"""Prepare les donnees d'instruction (SFT) au format ChatML, avec masque de loss.

Telecharge un dataset d'instructions en francais depuis Hugging Face, formate
chaque exemple en conversation ChatML :

    <|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{reponse}<|im_end|>

et n'applique la loss QUE sur les tokens de la reponse de l'assistant
(reference : InstructGPT, dossier Post-training/).

Les conversations sont concatenees ("packing") dans des lignes de block_size+1
tokens, completees par <|pad|>. Sorties : sft_train.bin / sft_train_mask.bin
(+ val) et sft_meta.json.

Usage :
    python llm/prepare_sft.py
    python llm/prepare_sft.py --dataset jpacifico/French-Alpaca-dataset-Instruct-110K
    python llm/prepare_sft.py --jsonl mes_instructions.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from tokenizers import Tokenizer

CANDIDATE_DATASETS = [
    "jpacifico/French-Alpaca-dataset-Instruct-110K",
    "angeluriot/french_instruct",
    "CohereLabs/aya_dataset",
]

FRENCH_TAGS = {"french", "fra", "fr", "fra_latn"}
ROLE_MAP = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant", "bot": "assistant"}


def to_messages(ex):
    """Convertit un exemple (formats varies) en [{role, content}, ...] ou None."""
    for key in ("messages", "conversations", "conversation"):
        if key in ex and isinstance(ex[key], list):
            msgs = []
            for m in ex[key]:
                if not isinstance(m, dict):
                    return None
                role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).lower())
                content = m.get("content", m.get("value", ""))
                if role is None or not content:
                    return None
                msgs.append({"role": role, "content": str(content).strip()})
            return msgs if msgs else None
    if "instruction" in ex:
        user = str(ex["instruction"]).strip()
        extra = str(ex.get("input", "") or ex.get("context", "") or "").strip()
        if extra:
            user = user + "\n\n" + extra
        answer = str(ex.get("output", "") or ex.get("response", "") or ex.get("answer", "")).strip()
        if user and answer:
            return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        return None
    if "inputs" in ex and "targets" in ex:
        lang = str(ex.get("language", "")).lower()
        if lang and lang not in FRENCH_TAGS:
            return None
        user, answer = str(ex["inputs"]).strip(), str(ex["targets"]).strip()
        if user and answer:
            return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        return None
    if "question" in ex and "answer" in ex:
        user, answer = str(ex["question"]).strip(), str(ex["answer"]).strip()
        if user and answer:
            return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return None


def encode_conversation(msgs, tok, ids_special):
    """Tokenise une conversation ChatML. Retourne (ids, mask) ; mask=1 -> loss active."""
    im_start, im_end, eot = ids_special["im_start"], ids_special["im_end"], ids_special["eot"]
    nl = tok.encode("\n").ids
    ids, mask = [], []

    def add(token_ids, m):
        ids.extend(token_ids)
        mask.extend([m] * len(token_ids))

    for msg in msgs:
        header = tok.encode(msg["role"] + "\n").ids
        if msg["role"] == "assistant":
            add([im_start], 0)
            add(header, 0)
            add(tok.encode(msg["content"]).ids, 1)
            add([im_end], 1)  # le modele doit apprendre a terminer son tour
            add(nl, 0)
        else:
            add([im_start], 0)
            add(header, 0)
            add(tok.encode(msg["content"]).ids, 0)
            add([im_end], 0)
            add(nl, 0)
    add([eot], 1)
    return ids, mask


def pack_rows(convs, row_len, pad_id):
    """Concatene les conversations dans des lignes de longueur fixe row_len."""
    rows_x, rows_m = [], []
    cur_x, cur_m = [], []
    for ids, mask in convs:
        if len(ids) > row_len:
            continue  # conversation trop longue pour le contexte : ignoree
        if len(cur_x) + len(ids) > row_len:
            cur_x += [pad_id] * (row_len - len(cur_x))
            cur_m += [0] * (row_len - len(cur_m))
            rows_x.append(cur_x)
            rows_m.append(cur_m)
            cur_x, cur_m = [], []
        cur_x += ids
        cur_m += mask
    if cur_x:
        cur_x += [pad_id] * (row_len - len(cur_x))
        cur_m += [0] * (row_len - len(cur_m))
        rows_x.append(cur_x)
        rows_m.append(cur_m)
    return rows_x, rows_m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="", help="dataset HF (sinon : essaie une liste de candidats)")
    p.add_argument("--jsonl", default="", help="fichier local jsonl (prioritaire sur --dataset)")
    p.add_argument("--tokenizer", default="llm/tokenizer/tokenizer.json")
    p.add_argument("--out_dir", default="llm/data")
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--val_every", type=int, default=50)
    p.add_argument("--max_examples", type=int, default=0, help="limite pour les tests (0 = tout)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    ids_special = {
        "eot": tok.token_to_id("<|endoftext|>"),
        "im_start": tok.token_to_id("<|im_start|>"),
        "im_end": tok.token_to_id("<|im_end|>"),
        "pad": tok.token_to_id("<|pad|>"),
    }

    # --- chargement des exemples ---
    examples = None
    source = ""
    if args.jsonl:
        examples = []
        with open(args.jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
        source = args.jsonl
    else:
        from datasets import load_dataset

        candidates = [args.dataset] if args.dataset else CANDIDATE_DATASETS
        for name in candidates:
            try:
                print(f"Telechargement de {name} ...", flush=True)
                ds = load_dataset(name, split="train")
                examples = ds
                source = name
                break
            except Exception as e:
                print(f"  echec : {e}")
        if examples is None:
            sys.exit("Aucun dataset accessible. Utilise --jsonl avec un fichier local.")

    # --- conversion + tokenisation ---
    row_len = args.block_size + 1  # +1 : decalage x/y au moment de l'entrainement
    convs_train, convs_val = [], []
    n_ok = n_skip = n_long = 0
    for i, ex in enumerate(examples):
        if args.max_examples and n_ok >= args.max_examples:
            break
        msgs = to_messages(ex)
        if msgs is None or msgs[-1]["role"] != "assistant":
            n_skip += 1
            continue
        ids, mask = encode_conversation(msgs, tok, ids_special)
        if len(ids) > row_len:
            n_long += 1
            continue
        if i % args.val_every == args.val_every - 1:
            convs_val.append((ids, mask))
        else:
            convs_train.append((ids, mask))
        n_ok += 1
        if n_ok % 10_000 == 0:
            print(f"  {n_ok} conversations tokenisees", flush=True)

    print(f"{n_ok} conversations gardees | {n_skip} format inconnu | {n_long} trop longues (> {row_len} tokens)")

    # --- packing + ecriture ---
    meta = {"block_size": args.block_size, "pad_id": ids_special["pad"], "source": source}
    for split, convs in (("train", convs_train), ("val", convs_val)):
        rows_x, rows_m = pack_rows(convs, row_len, ids_special["pad"])
        x = np.array(rows_x, dtype=np.uint16)
        m = np.array(rows_m, dtype=np.uint8)
        x.tofile(os.path.join(args.out_dir, f"sft_{split}.bin"))
        m.tofile(os.path.join(args.out_dir, f"sft_{split}_mask.bin"))
        meta[f"n_{split}_rows"] = len(rows_x)
        print(f"  {split} : {len(rows_x)} lignes de {row_len} tokens")

    with open(os.path.join(args.out_dir, "sft_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Donnees SFT pretes.")


if __name__ == "__main__":
    main()
