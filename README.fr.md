> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — segmentation sémantique des plans d'eau sur imagerie de télédétection grand format

Stage d'intégration ④ : segmentation sémantique des plans d'eau sur GLH-water (250 images 12800×12800 à 0.3 m, environ 40,96 milliards de pixels annotés),
plus une expérience témoin demandant si la sortie zero-shot d'un grand modèle multimodal peut remplacer la segmentation supervisée.

La contribution principale est le **pipeline d'ingénierie** : entraînement par tuiles → inférence glissante sans raccords (moyenne des recouvrements + TTA) → métriques pleine image et de contours → analyse des échecs.

## Résultats (jeu de test : 25 images entières, tile 512 / stride 256 / TTA 4 directions / thresh 0.5)

| Modèle | IoU (les 25) | IoU (21 avec eau, moyenne / médiane) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (modèle principal) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | voir `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 tuiles de validation 512²) | 0.1673 | — | — | 0.2866 | — |

Quatre images de test ont des annotations entièrement nulles (terre seule, 202/204/22/68) ; le modèle y prédit de l'eau partout et elles comptent pour IoU=0,
ce qui fait passer la moyenne « les 25 » de 0.713 à 0.599 — le mode d'échec le plus digne d'être rapporté de cette tâche.

Augmenter la tuile d'inférence des mêmes poids SegFormer-B0 à **1024** (stride 512, sans TTA, sans réentraînement) donne une moyenne de **0.6419** sur 25 images
(différence appariée, IC 95 % [+0.0002,+0.0244], significative) ; UNet passe de même de 0.5966 à **0.6088** (IC [+0.0039,+0.0205]).
1536 donne 0.6464 mais l'IC apparié traverse 0 (les images difficiles progressent, les faciles régressent). Le multi-échelle (0.75/1.0/1.25) dégrade.
Détails dans `docs/report.html` §3.7.8 et `runs/compare/`.

## Installation

```bash
python -m venv .venv && . .venv/Scripts/activate
# Les RTX de la série 50 (sm_120) exigent PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Ordre d'exécution (les commandes réellement exécutées sur cette machine)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) auto-test du pipeline : données synthétiques → tuiles → entraînement → inférence glissante → assertions de métriques (environ 2 min sur CPU)
$PY smoke_test.py

# 1) contrôle du jeu de données → affiche appariement/tailles/valeurs de masque/part d'eau
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) découpage en tuiles (512², stride 512, conserver 25 % des tuiles négatives / 30 % en validation)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) entraînement : deux étapes (3 époques pour des poids utilisables, puis démarrage à chaud pour 6 de plus)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) évaluation pleine image (--save-prob enregistre les cartes de probabilité, les ablations suivantes n'ont plus à réinférer)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) ablations et figures
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) témoin multimodal zero-shot (créer un .venv-mm séparé, voir requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/data.py` | E/S grand format, appariement, `tile_one` (échantillonnage négatif), `TileDataset`, données synthétiques |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (nécessite smp) ; BCE + soft Dice |
| `src/metrics.py` | IoU/Dice/P/R/mF1 par pixel + **IoU de contour** (dilatation 5 px) |
| `src/train.py` | Partition groupée, OneCycle, AMP, validation par époque, démarrage à chaud `--init`, enregistre `best.pt` et `log.csv` |
| `src/infer_full.py` | Moyenne des recouvrements en fenêtre glissante, TTA, batching (`--batch`), multi-échelle (`--scales`), masques/superpositions pleine image, métriques pleine image |
| `scripts/make_tiles.py` | Export des tuiles (images jpg q95 + masques png) |
| `scripts/check_dataset.py` | Contrôle du jeu de données, produit une fiche de données pour le rapport |
| `scripts/eval_full.py` | Évaluation pleine image (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Synthèse de plusieurs `eval_full.csv` : moyenne, IC 95 %, différence appariée (`runs/compare/`) |
| `scripts/postprocess.py` | Ablation seuil × aire connexe minimale (lit les cartes de probabilité) |
| `scripts/sweep_thresh.py` | Balayage de seuil au niveau des tuiles |
| `scripts/zero_shot_clip.py` | Témoin zero-shot CLIP |
| `scripts/zero_shot_sam2.py` | Segmentation guidée par prompts SAM2 : `--mode oracle` (borne supérieure par points) / `grid` (grille + CLIP) / `pred` (localisation grossière du modèle puis tracé du contour) |
| `scripts/baseline_index.py` | Référence par indices RGB classiques (sans `--weights`) et balayage fenêtre glissante tile×stride (avec `--weights`) |
| `scripts/gate.py` | Filtrage au niveau image : `--mode fit` extrait les caractéristiques + régression logistique + 5 plis, `--mode eval` évaluation pleine image ; `--feats all/model/color` |
| `scripts/make_figures.py` | Figures du rapport (triptyque d'exemple + erreur, courbes d'entraînement, superposition pleine image) |
| `smoke_test.py` | Auto-test de bout en bout (réussi si l'IoU synthétique ≈ 0.8) |

## Reproduire les expériences complémentaires

```bash
# référence par indices classiques (seuil oracle par image) et balayage des paramètres de fenêtre glissante
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# filtrage au niveau image (calculer d'abord la table de caractéristiques, puis --reuse-feats évite de réinférer)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 avec trois modes de prompt (environnement .venv-mm, requiert HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Trois points d'attention

- `Meter.update(..., from_logits=True)` suppose des logits par défaut ; pour une carte de probabilité déjà passée par sigmoid il faut écrire
  `from_logits=False`, sinon le second sigmoid fait que « tout est prédit comme de l'eau ».
- Les tuiles de bord ne s'alignent pas sur le stride : `predict_full` découpe la dernière ligne/colonne avec `dst[:, y:y+h]` et calcule le nombre de tuiles par
  `ceil((H-tile)/stride)+1` ; 12800 / 512 / 256 tombe juste, donc aucun débordement.
- `torch.load` ne charge que des checkpoints entraînés par ce script (pickle), jamais des poids d'une source externe.
