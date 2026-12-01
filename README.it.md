> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — segmentazione semantica dei corpi idrici su immagini telerilevate di grande formato

Tirocinio integrato ④: segmentazione semantica dei corpi idrici su GLH-water (250 immagini 12800×12800 a 0.3 m, circa 40,96 miliardi di pixel annotati),
più un esperimento di controllo che chiede se l'output zero-shot di un grande modello multimodale possa sostituire la segmentazione supervisionata.

Il contributo principale è la **pipeline ingegneristica**: addestramento a tasselli → inferenza a finestra scorrevole senza giunture (media delle sovrapposizioni + TTA) → metriche su immagine intera e sui bordi → analisi degli errori.

## Risultati (set di test: 25 immagini intere, tile 512 / stride 256 / TTA a 4 direzioni / thresh 0.5)

| Modello | IoU (tutte le 25) | IoU (21 con acqua, media / mediana) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (modello principale) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | vedi `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 tasselli 512² di validazione) | 0.1673 | — | — | 0.2866 | — |

Quattro immagini di test hanno etichette tutte nulle (solo terra, 202/204/22/68); il modello predice acqua in tutte e contano come IoU=0,
portando la media «tutte le 25» da 0.713 a 0.599 — la modalità di errore più degna di nota di questo lavoro.

Alzando il tile di inferenza degli stessi pesi SegFormer-B0 a **1024** (stride 512, senza TTA, senza riaddestramento) la media sulle 25 immagini è **0.6419**
(differenza appaiata, IC 95% [+0.0002,+0.0244], significativa); anche UNet passa da 0.5966 a **0.6088** (IC [+0.0039,+0.0205]).
1536 dà 0.6464 ma l'IC appaiato attraversa 0 (le immagini difficili migliorano, le facili peggiorano). La multiscala (0.75/1.0/1.25) peggiora.
Dettagli in `docs/report.html` §3.7.8 e `runs/compare/`.

## Installazione

```bash
python -m venv .venv && . .venv/Scripts/activate
# Le RTX della serie 50 (sm_120) richiedono PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Ordine di esecuzione (i comandi realmente eseguiti su questa macchina)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) autoverifica della pipeline: dati sintetici → tasselli → addestramento → inferenza a finestra scorrevole → asserzioni sulle metriche (circa 2 min su CPU)
$PY smoke_test.py

# 1) controllo del dataset → stampa accoppiamento/dimensioni/valori delle maschere/frazione d'acqua
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) suddivisione in tasselli (512², stride 512, conserva il 25% dei tasselli negativi / 30% in validazione)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) addestramento: due fasi (3 epoche per pesi utilizzabili, poi warm start per altre 6)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) valutazione su immagine intera (--save-prob salva le mappe di probabilità, evitando nuova inferenza nelle ablazioni successive)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) ablazioni e figure
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) controllo multimodale zero-shot (creare un .venv-mm separato, vedi requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## File

| File | Funzione |
|---|---|
| `src/data.py` | I/O di grande formato, accoppiamento, `tile_one` (campionamento dei negativi), `TileDataset`, dati sintetici |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (richiede smp); BCE + soft Dice |
| `src/metrics.py` | IoU/Dice/P/R/mF1 per pixel + **IoU di bordo** (dilatazione 5 px) |
| `src/train.py` | Suddivisione raggruppata, OneCycle, AMP, validazione per epoca, warm start `--init`, salva `best.pt` e `log.csv` |
| `src/infer_full.py` | Media delle sovrapposizioni a finestra scorrevole, TTA, batching (`--batch`), multiscala (`--scales`), maschere/sovrapposizioni su immagine intera, metriche su immagine intera |
| `scripts/make_tiles.py` | Esportazione dei tasselli (immagini jpg q95 + maschere png) |
| `scripts/check_dataset.py` | Controllo del dataset, produce una scheda dati per la relazione |
| `scripts/eval_full.py` | Valutazione su immagine intera (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Riepiloga più `eval_full.csv`: media, IC 95%, differenza appaiata (`runs/compare/`) |
| `scripts/postprocess.py` | Ablazione soglia × area connessa minima (legge le mappe di probabilità) |
| `scripts/sweep_thresh.py` | Scansione della soglia a livello di tassello |
| `scripts/zero_shot_clip.py` | Controllo zero-shot con CLIP |
| `scripts/zero_shot_sam2.py` | Segmentazione con prompt in SAM2: `--mode oracle` (limite superiore a punti) / `grid` (griglia + CLIP) / `pred` (localizzazione grossolana del modello, poi traccia del contorno) |
| `scripts/baseline_index.py` | Baseline con indici RGB classici (senza `--weights`) e scansione tile×stride a finestra scorrevole (con `--weights`) |
| `scripts/gate.py` | Gating a livello di immagine: `--mode fit` estrae feature + regressione logistica + 5 fold, `--mode eval` valuta l'immagine intera; `--feats all/model/color` |
| `scripts/make_figures.py` | Figure per la relazione (trittico di esempio + errore, curve di addestramento, sovrapposizione su immagine intera) |
| `smoke_test.py` | Autoverifica end-to-end (superata con IoU sintetico ≈ 0.8) |

## Riprodurre gli esperimenti aggiuntivi

```bash
# baseline con indici classici (soglia oracle per immagine) e scansione dei parametri della finestra scorrevole
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# gating a livello di immagine (calcola prima la tabella delle feature; poi --reuse-feats evita di rifare l'inferenza)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 con tre modalità di prompt (ambiente .venv-mm, richiede HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Tre avvertenze

- `Meter.update(..., from_logits=True)` tratta l'input come logits per impostazione predefinita; con una mappa di probabilità già passata per sigmoid va scritto
  `from_logits=False`, altrimenti la seconda sigmoid fa sì che «tutto venga predetto come acqua».
- I tasselli di bordo non sono allineati allo stride: `predict_full` ritaglia l'ultima riga/colonna con `dst[:, y:y+h]` e calcola il numero di tasselli come
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 è divisibile esatto, quindi non si esce mai dai limiti.
- `torch.load` carica solo checkpoint addestrati da questo script (pickle), mai pesi di provenienza esterna.
