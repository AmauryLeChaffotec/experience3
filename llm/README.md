# Mon LLM français — pipeline complet

Entraînement d'un modèle de langage français à partir de zéro sur le corpus
FineWeb2-HQ (1M documents, ~1,04 Md de tokens), sur une RTX 4080 (16 Go).

Deux étapes, comme pour les vrais LLM :
1. **Pré-entraînement** : le modèle apprend à prédire le mot suivant (modèle de base)
2. **SFT** (fine-tuning supervisé) : le modèle apprend à répondre aux questions (modèle instruct)

Le projet est pensé pour **l'itération rapide** : tu entraînes 15 min, tu testes
dans une interface web type ChatGPT, puis tu augmentes la durée ou la taille du
modèle et tu compares l'évolution de la qualité.

## Démarrage rapide

```powershell
llm\pretrain.bat --preset small --minutes 15 --name small   # entraîne 15 min
llm\serve.bat                                                # ouvre l'interface web
```
Puis ouvre **http://127.0.0.1:8000**, choisis ton modèle à gauche et écris.

Pour voir l'évolution, relance avec plus de temps ou un preset plus gros sous un
**autre nom**, et compare les deux dans le sélecteur :
```powershell
llm\pretrain.bat --preset small --minutes 45 --name small_45
llm\pretrain.bat --preset base  --minutes 60 --name base_1h
```

## Les presets (taille du modèle)

| Preset | Couches / dim | Params | Pour quoi |
|---|---|---|---|
| `nano`  | 4 / 256  | ~7M   | test ultra-rapide, vérifier que ça tourne |
| `micro` | 6 / 512  | ~25M  | français lisible en quelques minutes |
| `small` | 8 / 640  | ~50M  | **bon compromis pour 15 min** (défaut) |
| `base`  | 12 / 768 | ~110M | qualité max, demande plus de temps |

Règle simple : **plus de minutes ou un preset plus gros = meilleures réponses**.
Commence par `small` 15 min, puis monte.

## Comment ça marche (le budget en temps)

`--minutes N` arrête l'entraînement après N minutes (la compilation ne compte
pas dans le budget) et sauvegarde un modèle testable. Le programme mesure ton
débit GPU au démarrage (« calibrage ») pour terminer le schedule du learning
rate pile à la fin du budget. Tu peux toujours raisonner en steps à la place
avec `--minutes 0 --max_steps 5000`.

Chaque run écrit dans `llm/out/<name>/` :
- `ckpt_best.pt` / `ckpt.pt` — les poids (meilleur et dernier)
- `info.json` — taille, steps, val loss… (lu par l'interface web pour le label)

Reprendre un run interrompu (Ctrl+C sauvegarde aussi) :
```powershell
llm\pretrain.bat --name small --resume
```

## L'interface web (serve.py)

`llm\serve.bat` lance un serveur local type ChatGPT :
- **sélecteur de modèle** à gauche : liste tout ce qu'il y a dans `llm/out/*`
- **streaming** des réponses, réglages `temp / top_k / top_p / max` en haut
- un modèle **de base** continue ton texte ; un modèle **instruct** (après SFT)
  répond à tes questions
- la liste se rafraîchit toute seule : un modèle en cours d'entraînement apparaît
  et s'améliore au fil des checkpoints (re-sélectionne-le pour recharger)

## Architecture

Décodeur transformer de type **LLaMA**, choix appuyés sur tes papiers :

| Choix | Papier de référence (dans tes dossiers) |
|---|---|
| Transformer décodeur, prédiction du token suivant | *Attention Is All You Need*, *Improving Language Understanding* (GPT) |
| RMSNorm en pré-normalisation, SwiGLU, pas de biais | *LLaMA* |
| Positions encodées par rotation (RoPE) | *RoFormer (RoPE)* |
| Attention fusée via `F.scaled_dot_product_attention` | *FlashAttention* |
| Taille modèle vs corpus, schedule du LR | *Compute-Optimal LLM* (Chinchilla), *Scaling Laws* |
| Loss seulement sur les réponses de l'assistant en SFT | *Training LMs to follow instructions* (InstructGPT) |

Contexte 1024, vocab 32 768 (BPE byte-level entraîné sur ton corpus, ~4,7 car/token).

## Le pipeline complet (déjà préparé)

Depuis `C:\Users\Amaury\Documents\experience3` :

| Étape | Commande | État |
|---|---|---|
| 0. Tokenizer | `python llm/train_tokenizer.py` | ✅ fait (19 s) — `llm/tokenizer/tokenizer.json` |
| 1. Tokeniser le corpus | `python llm/prepare_data.py` | ✅ fait (6,5 min) — `llm/data/train.bin`, 1,04 Md tokens |
| 2. Pré-entraînement | `llm\pretrain.bat --preset small --minutes 15` | ⏳ à lancer |
| 3. Données d'instruction | `python llm/prepare_sft.py` | ✅ fait — 110k conversations |
| 4. SFT (modèle instruct) | `llm\sft.bat --init_from llm/out/small/ckpt_best.pt --name small_instruct` | après l'étape 2 |
| 5. Tester | `llm\serve.bat` → http://127.0.0.1:8000 | quand un modèle existe |

### Étape 4 — SFT en détail
Transforme un modèle de base en modèle qui répond aux questions (~15-30 min) :
```powershell
llm\sft.bat --init_from llm/out/small/ckpt_best.pt --name small_instruct
```
Part du modèle de base choisi, 2 époques, LR réduit (1e-4 → 1e-5). Le résultat
apparaît dans l'interface web comme modèle « instruct ».

## À quoi s'attendre

- Loss de départ ~10,4 (= ln 32768, hasard) → descend vite.
- En 15 min (`small`), val loss ~4,5-5 : français grammatical par fragments,
  pas encore cohérent sur la longueur. Normal.
- Plus de temps / `base` : val loss ~3,5-4, phrases plus tenues.
- À cette échelle (≤110M params) le modèle reste **limité en connaissances** :
  l'objectif est qu'il parle français correctement, pas qu'il soit savant.

## Réglages utiles

| Option (train.py) | Défaut | Note |
|---|---|---|
| `--preset` | small | taille du modèle (voir tableau) |
| `--minutes` | 15 | budget temps (0 = illimité, utilise `--max_steps`) |
| `--name` | = preset | dossier de sortie `llm/out/<name>` |
| `--micro_batch_size` | 16 | **ne pas dépasser 16** : au-delà, la VRAM déborde en RAM (÷15 en vitesse) |
| `--grad_accum` | 8 | 16×1024×8 = 131k tokens/step |
| `--lr` | 6e-4 | cosinus → 6e-5, warmup 60 steps |

`torch.compile` (×3 de vitesse) est activé par les `.bat` : il a besoin de
`triton-windows` + l'environnement Visual Studio (que le `.bat` charge). En cas
de souci, lance directement `python llm/train.py …` (mode eager, plus lent).

Note : `triton-windows` doit suivre la version de PyTorch (torch 2.9 →
`pip install "triton-windows<3.6"`).

## Idées pour la suite (papiers correspondants)

- **DPO** (*Direct Preference Optimization*) : aligner le modèle instruct sur des préférences, plus simple que PPO/RLHF
- **LoRA** (*Systems/LoRA.pdf*) : fine-tunings spécialisés à coût quasi nul
- **Chain-of-Thought / GSM8K** (*Reasoning/*) : ajouter du raisonnement au SFT
- Modèle plus gros / contexte plus long (RoPE extrapole bien)
