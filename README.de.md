> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — semantische Segmentierung von Wasserflächen in großformatigen Fernerkundungsbildern

Praxissemester ④: semantische Segmentierung von Wasserflächen auf GLH-water (250 Bilder mit 12800×12800 bei 0.3 m, rund 40,96 Milliarden annotierte Pixel),
dazu ein Kontrollexperiment zur Frage, ob die Zero-Shot-Ausgabe eines großen multimodalen Modells überwachte Segmentierung ersetzen kann.

Der Hauptbeitrag liegt in der **Engineering-Pipeline**: Training auf Kacheln → nahtlose Sliding-Window-Inferenz (Mittelung der Überlappungen + TTA) → Metriken für ganze Bilder und Ränder → Fehleranalyse.

## Ergebnisse (Testset: 25 ganze Bilder, tile 512 / stride 256 / TTA in 4 Richtungen / thresh 0.5)

| Modell | IoU (alle 25) | IoU (21 mit Wasser, Mittel / Median) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (Hauptmodell) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | siehe `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 Zero-Shot (40 Validierungskacheln 512²) | 0.1673 | — | — | 0.2866 | — |

Vier Testbilder haben durchweg Null-Labels (reines Land, 202/204/22/68); das Modell sagt in allen Wasser voraus, sie zählen als IoU=0
und ziehen den Mittelwert „alle 25“ von 0.713 auf 0.599 — der berichtenswerteste Fehlermodus dieser Aufgabe.

Ein größeres Inferenz-tile von **1024** bei gleichen SegFormer-B0-Gewichten (stride 512, kein TTA, kein Neutraining) ergibt über 25 Bilder **0.6419**
(gepaarte Differenz, 95%-KI [+0.0002,+0.0244], signifikant); UNet steigt ebenso von 0.5966 auf **0.6088** (KI [+0.0039,+0.0205]).
1536 ergibt 0.6464, aber das gepaarte KI schließt 0 ein (schwere Bilder besser, leichte schlechter). Multiskalig (0.75/1.0/1.25) verschlechtert es.
Details in `docs/report.html` §3.7.8 und `runs/compare/`.

## Installation

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX der 50er-Serie (sm_120) benötigen PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Ablauf (die auf dieser Maschine tatsächlich ausgeführten Befehle)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) Selbsttest der Pipeline: synthetische Daten → Kacheln → Training → Sliding-Window-Inferenz → Metrik-Assertions (ca. 2 min auf CPU)
$PY smoke_test.py

# 1) Datenprüfung → gibt Paarung/Größen/Maskenwerte/Wasseranteil aus
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) Kacheln (512², stride 512, 25% der Negativkacheln behalten / 30% bei Validierung)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) Training: zwei Stufen (3 Epochen für brauchbare Gewichte, dann Warmstart für 6 weitere)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) Auswertung ganzer Bilder (--save-prob speichert Wahrscheinlichkeitskarten, spätere Ablationen brauchen keine neue Inferenz)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) Ablationen und Abbildungen
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) multimodale Zero-Shot-Kontrolle (separate .venv-mm, siehe requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Dateien

| Datei | Zweck |
|---|---|
| `src/data.py` | Großformat-I/O, Paarung, `tile_one` (Negativ-Sampling), `TileDataset`, synthetische Daten |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (braucht smp); BCE + soft Dice |
| `src/metrics.py` | Pixel-IoU/Dice/P/R/mF1 + **Rand-IoU** (Dilatation 5 px) |
| `src/train.py` | Gruppierte Aufteilung, OneCycle, AMP, Validierung pro Epoche, `--init`-Warmstart, speichert `best.pt` und `log.csv` |
| `src/infer_full.py` | Sliding-Window-Mittelung, TTA, Batching (`--batch`), Multiskala (`--scales`), Masken/Overlays ganzer Bilder, Metriken ganzer Bilder |
| `scripts/make_tiles.py` | Kachel-Export (Bilder jpg q95 + Masken png) |
| `scripts/check_dataset.py` | Datenprüfung, erzeugt eine Datenkarte für den Bericht |
| `scripts/eval_full.py` | Auswertung ganzer Bilder (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Fasst mehrere `eval_full.csv` zusammen: Mittel, 95%-KI, gepaarte Differenz (`runs/compare/`) |
| `scripts/postprocess.py` | Ablation Schwellwert × minimale zusammenhängende Fläche (liest Wahrscheinlichkeitskarten) |
| `scripts/sweep_thresh.py` | Schwellwert-Sweep auf Kachelebene |
| `scripts/zero_shot_clip.py` | Zero-Shot-Kontrolle mit CLIP |
| `scripts/zero_shot_sam2.py` | SAM2 mit Prompts: `--mode oracle` (Punkt-Obergrenze) / `grid` (Raster + CLIP) / `pred` (grobe Modelllokalisierung, dann Umriss) |
| `scripts/baseline_index.py` | Klassische RGB-Index-Baseline (ohne `--weights`) und Sliding-Window-Sweep tile×stride (mit `--weights`) |
| `scripts/gate.py` | Gating auf Bildebene: `--mode fit` Merkmale + logistische Regression + 5-fach, `--mode eval` Auswertung ganzer Bilder; `--feats all/model/color` |
| `scripts/make_figures.py` | Abbildungen für den Bericht (Beispiel-Triptychon + Fehler, Trainingskurven, Overlay ganzer Bilder) |
| `smoke_test.py` | Ende-zu-Ende-Selbsttest (bestanden bei synthetischem IoU ≈ 0.8) |

## Zusatzexperimente reproduzieren

```bash
# klassische Index-Baseline (Oracle-Schwellwert pro Bild) und Parameter-Sweep des Sliding Window
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# Gating auf Bildebene (erst Merkmalstabelle berechnen, mit --reuse-feats danach ohne neue Inferenz)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 mit drei Prompt-Arten (.venv-mm-Umgebung, benötigt HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Drei Hinweise

- `Meter.update(..., from_logits=True)` geht standardmäßig von Logits aus; bei bereits sigmoidierten Wahrscheinlichkeitskarten muss
  `from_logits=False` stehen, sonst macht das zweite Sigmoid aus dem Ergebnis „alles ist Wasser“.
- Randkacheln passen nicht zum stride: `predict_full` schneidet die letzte Zeile/Spalte mit `dst[:, y:y+h]` zu und berechnet die Kachelzahl als
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 geht glatt auf, also kein Überlauf.
- `torch.load` lädt nur Checkpoints, die dieses Skript trainiert hat (pickle), keine Gewichte aus externen Quellen.
