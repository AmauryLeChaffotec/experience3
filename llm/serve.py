"""Serveur web type ChatGPT pour tester tes modeles.

Lance une interface dans le navigateur ou tu choisis un de tes modeles entraines
(dans llm/out/*) et tu discutes avec en streaming. Marche pour les modeles de
base (continuation de texte) et instruct (apres SFT).

Usage :
    python llm/serve.py
    python llm/serve.py --port 8000
puis ouvre http://127.0.0.1:8000

Le selecteur de modele se met a jour tout seul ; un modele en cours
d'entrainement est rechargé automatiquement quand un nouveau checkpoint apparait.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

from model import GPT, ModelConfig

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(HERE, "out")
TOKENIZER_PATH = os.path.join(HERE, "tokenizer", "tokenizer.json")

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer.from_file(TOKENIZER_PATH)
SPECIAL = {
    "eot": tok.token_to_id("<|endoftext|>"),
    "im_start": tok.token_to_id("<|im_start|>"),
    "im_end": tok.token_to_id("<|im_end|>"),
}

app = FastAPI()
_cache = {}  # model_id -> {"model", "mtime", "info", "cfg"}


def list_models():
    """Scanne llm/out/* pour les dossiers contenant un checkpoint."""
    models = []
    if not os.path.isdir(OUT_ROOT):
        return models
    for name in sorted(os.listdir(OUT_ROOT)):
        d = os.path.join(OUT_ROOT, name)
        ckpt = os.path.join(d, "ckpt_best.pt")
        if not os.path.exists(ckpt):
            ckpt = os.path.join(d, "ckpt.pt")
        if not os.path.exists(ckpt):
            continue
        info = {}
        info_path = os.path.join(d, "info.json")
        if os.path.exists(info_path):
            try:
                with open(info_path, encoding="utf-8") as f:
                    info = json.load(f)
            except Exception:
                pass
        label = name
        if info:
            label = (f"{name} · {info.get('params_m', '?')}M · "
                     f"val {info.get('val_loss', '?')} · {info.get('type', 'base')}")
        models.append({
            "id": name,
            "label": label,
            "type": info.get("type", "base"),
            "ckpt": ckpt,
        })
    return models


def load_model(model_id):
    """Charge (ou recharge si le checkpoint a change) un modele en cache."""
    entry = next((m for m in list_models() if m["id"] == model_id), None)
    if entry is None:
        raise ValueError(f"modele inconnu : {model_id}")
    ckpt_path = entry["ckpt"]
    mtime = os.path.getmtime(ckpt_path)
    cached = _cache.get(model_id)
    if cached and cached["mtime"] == mtime:
        return cached
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_args"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    info_path = os.path.join(os.path.dirname(ckpt_path), "info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
    cached = {"model": model, "mtime": mtime, "info": info, "cfg": cfg, "type": entry["type"]}
    _cache[model_id] = cached
    print(f"[charge] {model_id} (step {ckpt.get('step', '?')}, val {ckpt.get('val_loss', '?')})")
    return cached


def build_input_ids(messages, model_type, cfg, max_new_tokens):
    """Construit la sequence d'entree selon le type de modele."""
    if model_type == "instruct":
        nl = tok.encode("\n").ids
        ids = []
        for m in messages:
            ids += [SPECIAL["im_start"]] + tok.encode(m["role"] + "\n").ids
            ids += tok.encode(m["content"]).ids
            ids += [SPECIAL["im_end"]] + nl
        ids += [SPECIAL["im_start"]] + tok.encode("assistant\n").ids
        stop_ids = {SPECIAL["eot"], SPECIAL["im_end"]}
    else:
        # modele de base : on continue simplement le dernier message (le prompt)
        ids = tok.encode(messages[-1]["content"]).ids
        stop_ids = {SPECIAL["eot"]}
    max_prompt = cfg.block_size - max_new_tokens
    if len(ids) > max_prompt:
        ids = ids[-max_prompt:]
    return ids, stop_ids


class ChatRequest(BaseModel):
    model: str
    messages: list
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    max_new_tokens: int = 300


@app.get("/api/models")
def api_models():
    return {"models": list_models()}


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    cached = load_model(req.model)
    model, cfg = cached["model"], cached["cfg"]
    ids, stop_ids = build_input_ids(req.messages, cached["type"], cfg, req.max_new_tokens)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    def stream():
        emitted = []
        autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if device == "cuda" else torch.no_grad())
        with autocast:
            for tid in model.generate_stream(
                x, req.max_new_tokens,
                temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                stop_ids=stop_ids,
            ):
                emitted.append(tid)
                # on redecode tout pour gerer le byte-level (UTF-8 multi-octets)
                full = tok.decode(emitted)
                delta = full[len(stream.sent):]
                if delta:
                    stream.sent = full
                    yield f"data: {json.dumps({'delta': delta})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"
    stream.sent = ""

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "web", "index.html"))


def main():
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    print(f"Modeles disponibles : {[m['id'] for m in list_models()]}")
    print(f"Ouvre http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
