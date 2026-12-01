> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — segmentação semântica de corpos d'água em imagens de sensoriamento remoto de grande formato

Estágio integrado ④: segmentação semântica de corpos d'água no GLH-water (250 imagens de 12800×12800 a 0.3 m, cerca de 40,96 bilhões de pixels anotados),
mais um experimento de controle perguntando se a saída zero-shot de um modelo multimodal grande pode substituir a segmentação supervisionada.

A contribuição principal está no **pipeline de engenharia**: treino por blocos → inferência por janela deslizante sem emendas (média das sobreposições + TTA) → métricas de imagem inteira e de borda → análise de falhas.

## Resultados (conjunto de teste: 25 imagens inteiras, tile 512 / stride 256 / TTA de 4 direções / thresh 0.5)

| Modelo | IoU (as 25) | IoU (21 com água, média / mediana) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (modelo principal) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | ver `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 blocos 512² de validação) | 0.1673 | — | — | 0.2866 | — |

Quatro imagens de teste têm rótulo totalmente nulo (terra pura, 202/204/22/68); o modelo prevê água em todas e elas contam como IoU=0,
puxando a média de «as 25» de 0.713 para 0.599 — o modo de falha mais digno de relato desta tarefa.

Aumentar o tile de inferência dos mesmos pesos SegFormer-B0 para **1024** (stride 512, sem TTA, sem retreino) dá média de **0.6419** nas 25 imagens
(diferença pareada, IC 95% [+0.0002,+0.0244], significativa); a UNet igualmente vai de 0.5966 para **0.6088** (IC [+0.0039,+0.0205]).
1536 dá 0.6464 mas o IC pareado cruza 0 (as difíceis melhoram, as fáceis pioram). Multiescala (0.75/1.0/1.25) piora.
Detalhes em `docs/report.html` §3.7.8 e `runs/compare/`.

## Instalação

```bash
python -m venv .venv && . .venv/Scripts/activate
# As RTX da série 50 (sm_120) exigem PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Ordem de execução (os comandos realmente executados nesta máquina)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) autoverificação do pipeline: dados sintéticos → blocos → treino → inferência por janela deslizante → asserções de métricas (cerca de 2 min na CPU)
$PY smoke_test.py

# 1) inspeção do conjunto → imprime pareamento/tamanhos/valores de máscara/proporção de água
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) fatiamento em blocos (512², stride 512, manter 25% dos blocos negativos / 30% na validação)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) treino: duas etapas (3 épocas para pesos utilizáveis, depois warm start por mais 6)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) avaliação de imagem inteira (--save-prob guarda os mapas de probabilidade, evitando nova inferência nas ablações)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) ablações e figuras
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) controle multimodal zero-shot (criar um .venv-mm separado, ver requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Arquivos

| Arquivo | Função |
|---|---|
| `src/data.py` | E/S de grande formato, pareamento, `tile_one` (amostragem negativa), `TileDataset`, dados sintéticos |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (requer smp); BCE + soft Dice |
| `src/metrics.py` | IoU/Dice/P/R/mF1 por pixel + **IoU de borda** (dilatação de 5 px) |
| `src/train.py` | Divisão agrupada, OneCycle, AMP, validação por época, warm start com `--init`, salva `best.pt` e `log.csv` |
| `src/infer_full.py` | Média de sobreposições em janela deslizante, TTA, batching (`--batch`), multiescala (`--scales`), máscaras/sobreposições de imagem inteira, métricas de imagem inteira |
| `scripts/make_tiles.py` | Exportação de blocos (imagens jpg q95 + máscaras png) |
| `scripts/check_dataset.py` | Inspeção do conjunto, gera uma ficha de dados para o relatório |
| `scripts/eval_full.py` | Avaliação de imagem inteira (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Resume vários `eval_full.csv`: média, IC 95%, diferença pareada (`runs/compare/`) |
| `scripts/postprocess.py` | Ablação limiar × área conectada mínima (lê mapas de probabilidade) |
| `scripts/sweep_thresh.py` | Varredura de limiar no nível do bloco |
| `scripts/zero_shot_clip.py` | Controle zero-shot com CLIP |
| `scripts/zero_shot_sam2.py` | Segmentação com prompts no SAM2: `--mode oracle` (limite superior por pontos) / `grid` (grade + CLIP) / `pred` (localização grosseira do modelo e depois contorno) |
| `scripts/baseline_index.py` | Linha de base com índices RGB clássicos (sem `--weights`) e varredura tile×stride em janela deslizante (com `--weights`) |
| `scripts/gate.py` | Gating no nível da imagem: `--mode fit` extrai características + regressão logística + 5 folds, `--mode eval` avalia imagem inteira; `--feats all/model/color` |
| `scripts/make_figures.py` | Figuras do relatório (tríptico de exemplo + erro, curvas de treino, sobreposição de imagem inteira) |
| `smoke_test.py` | Autoverificação ponta a ponta (passa com IoU sintético ≈ 0.8) |

## Reproduzir os experimentos adicionais

```bash
# linha de base com índices clássicos (limiar oracle por imagem) e varredura de parâmetros da janela deslizante
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# gating no nível da imagem (calcule primeiro a tabela de características; depois --reuse-feats evita reinferência)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 com três modos de prompt (ambiente .venv-mm, requer HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Três observações

- `Meter.update(..., from_logits=True)` assume logits por padrão; ao passar um mapa de probabilidade já sigmoidado é preciso escrever
  `from_logits=False`, senão o segundo sigmoid faz o resultado «tudo é água».
- Os blocos de borda não se alinham ao stride: `predict_full` recorta a última linha/coluna com `dst[:, y:y+h]` e calcula o número de blocos como
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 divide exato, então nunca estoura.
- `torch.load` só carrega checkpoints treinados por este script (pickle), nunca pesos de origem externa.
