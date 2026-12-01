> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — семантическая сегментация водоёмов на крупноформатных снимках дистанционного зондирования

Комплексная практика ④: семантическая сегментация водоёмов на GLH-water (250 снимков 12800×12800 при 0.3 м, около 40,96 млрд размеченных пикселей),
плюс контрольный эксперимент: может ли zero-shot вывод большой мультимодальной модели заменить обученную сегментацию.

Основной вклад — **инженерный конвейер**: обучение по тайлам → бесшовный инференс скользящим окном (усреднение перекрытий + TTA) → метрики полного снимка и границ → анализ ошибок.

## Результаты (тестовая выборка: 25 полных снимков, tile 512 / stride 256 / TTA в 4 направления / thresh 0.5)

| Модель | IoU (все 25) | IoU (21 с водой, среднее / медиана) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (основная модель) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | см. `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 проверочных тайлов 512²) | 0.1673 | — | — | 0.2866 | — |

У четырёх тестовых снимков метки целиком нулевые (чистая суша, 202/204/22/68); модель везде предсказывает воду, они учитываются как IoU=0
и тянут среднее «по всем 25» с 0.713 до 0.599 — самый показательный режим отказа в этой задаче.

Если увеличить tile инференса при тех же весах SegFormer-B0 до **1024** (stride 512, без TTA и без переобучения), среднее по 25 снимкам будет **0.6419**
(парная разность, 95% ДИ [+0.0002,+0.0244], значимо); UNet так же переходит с 0.5966 на **0.6088** (ДИ [+0.0039,+0.0205]).
При 1536 получается 0.6464, но парный ДИ пересекает 0 (сложные снимки лучше, простые хуже). Многомасштабность (0.75/1.0/1.25) только ухудшает.
Подробности в `docs/report.html` §3.7.8 и `runs/compare/`.

## Установка

```bash
python -m venv .venv && . .venv/Scripts/activate
# Серия RTX 50 (sm_120) требует PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Порядок запуска (команды, реально выполненные на этой машине)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) самопроверка конвейера: синтетические данные → тайлы → обучение → инференс скользящим окном → проверки метрик (около 2 мин на CPU)
$PY smoke_test.py

# 1) проверка данных → печатает сопоставление/размеры/значения масок/долю воды
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) нарезка на тайлы (512², stride 512, сохраняется 25% отрицательных тайлов / 30% для валидации)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) обучение: два этапа (3 эпохи до рабочих весов, затем тёплый старт ещё на 6)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) оценка полных снимков (--save-prob сохраняет карты вероятностей, чтобы абляции не требовали повторного инференса)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) абляции и графики
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) мультимодальный zero-shot контроль (отдельное окружение .venv-mm, см. requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Файлы

| Файл | Назначение |
|---|---|
| `src/data.py` | Чтение/запись крупноформатных снимков, сопоставление, `tile_one` (сэмплирование отрицательных тайлов), `TileDataset`, синтетические данные |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (нужен smp); BCE + soft Dice |
| `src/metrics.py` | Пиксельные IoU/Dice/P/R/mF1 + **IoU границ** (дилатация 5 px) |
| `src/train.py` | Групповое разбиение, OneCycle, AMP, валидация по эпохам, тёплый старт `--init`, сохранение `best.pt` и `log.csv` |
| `src/infer_full.py` | Усреднение перекрытий скользящим окном, TTA, батчинг (`--batch`), многомасштабность (`--scales`), маски/наложения полного снимка, метрики полного снимка |
| `scripts/make_tiles.py` | Экспорт тайлов (изображения jpg q95 + маски png) |
| `scripts/check_dataset.py` | Проверка данных, формирует карточку данных для отчёта |
| `scripts/eval_full.py` | Оценка полных снимков (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Сводка по нескольким `eval_full.csv`: среднее, 95% ДИ, парная разность (`runs/compare/`) |
| `scripts/postprocess.py` | Абляция порог × минимальная площадь связной области (читает карты вероятностей) |
| `scripts/sweep_thresh.py` | Перебор порога на уровне тайлов |
| `scripts/zero_shot_clip.py` | Zero-shot контроль на CLIP |
| `scripts/zero_shot_sam2.py` | Сегментация по подсказкам в SAM2: `--mode oracle` (верхняя оценка по точкам) / `grid` (сетка + CLIP) / `pred` (грубая локализация моделью, затем обводка) |
| `scripts/baseline_index.py` | Базовая линия на классических RGB-индексах (без `--weights`) и перебор tile×stride скользящим окном (с `--weights`) |
| `scripts/gate.py` | Отбор на уровне снимка: `--mode fit` извлекает признаки + логистическая регрессия + 5 фолдов, `--mode eval` оценка полного снимка; `--feats all/model/color` |
| `scripts/make_figures.py` | Иллюстрации для отчёта (триптих примеров + ошибка, кривые обучения, наложение полного снимка) |
| `smoke_test.py` | Сквозная самопроверка (проходит при синтетическом IoU ≈ 0.8) |

## Воспроизведение дополнительных экспериментов

```bash
# базовая линия на классических индексах (оракульный порог для каждого снимка) и перебор параметров скользящего окна
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# отбор на уровне снимка (сначала таблица признаков, затем --reuse-feats избавляет от повторного инференса)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 с тремя способами подсказок (окружение .venv-mm, требуется HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Три замечания

- `Meter.update(..., from_logits=True)` по умолчанию считает вход логитами; при передаче уже сигмоидной карты вероятностей нужно писать
  `from_logits=False`, иначе вторая сигмоида даст «всё предсказано как вода».
- Краевые тайлы не совпадают со stride: `predict_full` обрезает последнюю строку/столбец через `dst[:, y:y+h]`, а число тайлов считает как
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 делится нацело, поэтому выхода за границы нет.
- `torch.load` загружает только контрольные точки, обученные этим скриптом (pickle), и не загружает веса из внешних источников.
