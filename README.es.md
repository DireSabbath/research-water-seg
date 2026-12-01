> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — segmentación semántica de masas de agua en imágenes de teledetección de gran formato

Práctica integral ④: segmentación semántica de masas de agua sobre GLH-water (250 imágenes de 12800×12800 a 0.3 m, unos 40.960 millones de píxeles anotados),
más un experimento de control que pregunta si la salida zero-shot de un modelo multimodal grande puede sustituir a la segmentación supervisada.

La contribución principal es la **tubería de ingeniería**: entrenamiento por teselas → inferencia deslizante sin costuras (promediado de solapes + TTA) → métricas de imagen completa y de borde → análisis de fallos.

## Resultados (conjunto de prueba: 25 imágenes completas, tile 512 / stride 256 / TTA de 4 direcciones / thresh 0.5)

| Modelo | IoU (las 25) | IoU (21 con agua, media / mediana) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (modelo principal) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | véase `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 teselas 512² de validación) | 0.1673 | — | — | 0.2866 | — |

Cuatro imágenes de prueba tienen la etiqueta completamente a cero (tierra pura, 202/204/22/68); el modelo predice agua en todas ellas y cuentan como IoU=0,
lo que arrastra la media de «las 25» de 0.713 a 0.599: el modo de fallo más digno de reportar de esta tarea.

Subir el tile de inferencia de los mismos pesos SegFormer-B0 a **1024** (stride 512, sin TTA, sin reentrenar) da una media de **0.6419** en las 25 imágenes
(diferencia pareada, IC 95% [+0.0002,+0.0244], significativa); UNet pasa igualmente de 0.5966 a **0.6088** (IC [+0.0039,+0.0205]).
1536 da 0.6464 pero el IC pareado cruza 0 (las difíciles mejoran, las fáciles empeoran). La multiescala (0.75/1.0/1.25) empeora.
Detalles en `docs/report.html` §3.7.8 y `runs/compare/`.

## Instalación

```bash
python -m venv .venv && . .venv/Scripts/activate
# Las RTX de la serie 50 (sm_120) exigen PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Orden de ejecución (los comandos realmente ejecutados en esta máquina)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) autocomprobación de la tubería: datos sintéticos → teselas → entrenamiento → inferencia deslizante → aserciones de métricas (unos 2 min en CPU)
$PY smoke_test.py

# 1) revisión del conjunto → imprime emparejamiento/tamaños/valores de máscara/proporción de agua
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) teselado (512², stride 512, conserva el 25% de teselas negativas / 30% en validación)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) entrenamiento: dos etapas (3 épocas para tener pesos utilizables, luego arranque en caliente 6 más)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) evaluación de imagen completa (--save-prob guarda los mapas de probabilidad para no repetir la inferencia en las ablaciones)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) ablaciones y figuras
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) control multimodal zero-shot (crear aparte .venv-mm, ver requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Archivos

| Archivo | Función |
|---|---|
| `src/data.py` | E/S de gran formato, emparejamiento, `tile_one` (muestreo de negativos), `TileDataset`, datos sintéticos |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (requiere smp); BCE + soft Dice |
| `src/metrics.py` | IoU/Dice/P/R/mF1 por píxel + **IoU de borde** (dilatación 5 px) |
| `src/train.py` | Partición agrupada, OneCycle, AMP, validación por época, arranque en caliente con `--init`, guarda `best.pt` y `log.csv` |
| `src/infer_full.py` | Promediado de solapes en ventana deslizante, TTA, batching (`--batch`), multiescala (`--scales`), máscaras/superposiciones completas, métricas de imagen completa |
| `scripts/make_tiles.py` | Exportación de teselas (imágenes jpg q95 + máscaras png) |
| `scripts/check_dataset.py` | Revisión del conjunto, genera una ficha de datos para el informe |
| `scripts/eval_full.py` | Evaluación de imagen completa (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Resume varios `eval_full.csv`: media, IC 95%, diferencia pareada (`runs/compare/`) |
| `scripts/postprocess.py` | Ablación umbral × área conectada mínima (lee mapas de probabilidad) |
| `scripts/sweep_thresh.py` | Barrido de umbral a nivel de tesela |
| `scripts/zero_shot_clip.py` | Control zero-shot con CLIP |
| `scripts/zero_shot_sam2.py` | Segmentación con prompts en SAM2: `--mode oracle` (cota superior con puntos) / `grid` (rejilla + CLIP) / `pred` (localización gruesa del modelo y luego contorno) |
| `scripts/baseline_index.py` | Línea base con índices RGB clásicos (sin `--weights`) y barrido tile×stride en ventana deslizante (con `--weights`) |
| `scripts/gate.py` | Control a nivel de imagen: `--mode fit` extrae características + regresión logística + 5 pliegues, `--mode eval` evalúa imagen completa; `--feats all/model/color` |
| `scripts/make_figures.py` | Figuras del informe (tríptico de muestra + error, curvas de entrenamiento, superposición completa) |
| `smoke_test.py` | Autocomprobación de extremo a extremo (pasa con IoU sintético ≈ 0.8) |

## Reproducir los experimentos adicionales

```bash
# línea base con índices clásicos (umbral oracle por imagen) y barrido de parámetros de ventana deslizante
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# control a nivel de imagen (calcula primero la tabla de características; luego --reuse-feats evita repetir la inferencia)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 con tres modos de prompt (entorno .venv-mm, requiere HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Tres advertencias

- `Meter.update(..., from_logits=True)` asume logits por defecto; al pasar un mapa de probabilidad ya pasado por sigmoid hay que escribir
  `from_logits=False`, o el segundo sigmoid hará que «todo se prediga como agua».
- Las teselas de borde no cuadran con el stride: `predict_full` recorta la última fila/columna con `dst[:, y:y+h]` y calcula el número de teselas como
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 divide exacto, así que nunca se sale del límite.
- `torch.load` solo carga checkpoints entrenados por este script (pickle), no pesos de fuentes externas.
