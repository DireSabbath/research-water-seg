> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — 대형 원격탐사 영상의 수체 시맨틱 세그멘테이션

종합 실습④: GLH-water(12800×12800 @0.3 m 영상 250장, 약 409.6억 픽셀 라벨)에서 수체 시맨틱 세그멘테이션을 수행하고,
"멀티모달 대형 모델의 제로샷이 지도 학습 세그멘테이션을 대체할 수 있는가"라는 대조 실험을 함께 담았습니다.

핵심 기여는 **엔지니어링 파이프라인**입니다: 타일 학습 → 슬라이딩 윈도 이음새 없는 추론(중첩 평균 + TTA) → 전면/경계 지표 → 실패 분석.

## 결과(테스트 세트 25장 전체, tile 512 / stride 256 / 4방향 TTA / thresh 0.5)

| 모델 | IoU(25장 전체) | IoU(수체 포함 21장, 평균 / 중앙값) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32(주 모델) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | `runs/deeplab512` 참고 | — | — | — | — |
| CLIP ViT-B/32 제로샷(512² 검증 타일 40개) | 0.1673 | — | — | 0.2866 | — |

테스트 세트에는 라벨이 모두 0인 영상이 4장 있습니다(순수 육지, 202/204/22/68). 모델은 모두에서 오검출했고 IoU=0으로 계산되어,
"25장 전체" 평균을 0.713에서 0.599로 끌어내립니다. 이것이 이 과제에서 가장 보고할 만한 실패 모드입니다.

같은 SegFormer-B0 가중치로 추론 tile을 **1024**로 올리면(stride 512, TTA 없음, 재학습 없음) 25장 평균 **0.6419**
(대응 차이 95% CI [+0.0002,+0.0244], 유의); UNet도 0.5966 → **0.6088**(CI [+0.0039,+0.0205])로 같습니다.
1536은 0.6464이지만 대응 CI가 0을 가로지릅니다(어려운 영상은 개선, 쉬운 영상은 악화). 다중 스케일(0.75/1.0/1.25)은 오히려 하락합니다.
자세한 내용은 `docs/report.html` §3.7.8과 `runs/compare/`를 보세요.

## 설치

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX 50 시리즈(sm_120)는 PyTorch ≥ 2.7 필수
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 실행 순서(이 컴퓨터에서 실제로 실행한 명령)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) 파이프라인 자체 점검: 합성 데이터 → 타일링 → 학습 → 슬라이딩 윈도 추론 → 지표 단언(CPU 약 2분)
$PY smoke_test.py

# 1) 데이터 점검 → 짝/크기/마스크 값/수체 비율 출력
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) 타일링(512², stride 512, 음성 타일 25% 유지 / 검증 30%)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) 학습: 2단계(먼저 3 epoch로 쓸 만한 가중치를 얻고, 이어서 웜 스타트로 6 epoch 추가)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) 전면 평가(--save-prob 로 확률 맵을 저장해 이후 소거 실험에서 추론을 다시 돌리지 않음)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) 소거 실험과 그림 생성
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) 멀티모달 제로샷 대조(별도 .venv-mm, requirements-mm.txt 참고)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## 파일

| 파일 | 역할 |
|---|---|
| `src/data.py` | 대형 영상 입출력, 짝 맞추기, `tile_one`(음성 타일 샘플링), `TileDataset`, 합성 데이터 |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer`(smp 필요); BCE + soft Dice |
| `src/metrics.py` | 픽셀 IoU/Dice/P/R/mF1 + **경계 IoU**(5 px 팽창) |
| `src/train.py` | 그룹 분할, OneCycle, AMP, 에폭별 검증, `--init` 웜 스타트, `best.pt`와 `log.csv` 저장 |
| `src/infer_full.py` | 슬라이딩 윈도 중첩 평균, TTA, 배치화(`--batch`), 다중 스케일(`--scales`), 전면 마스크/오버레이, 전면 지표 |
| `scripts/make_tiles.py` | 타일 저장(이미지 jpg q95 + 마스크 png) |
| `scripts/check_dataset.py` | 데이터 점검, 보고서에 쓸 데이터 카드 생성 |
| `scripts/eval_full.py` | 전면 평가(CSV + `--save-prob`) |
| `scripts/compare_runs.py` | 여러 `eval_full.csv` 집계: 평균, 95% CI, 대응 차이(`runs/compare/`) |
| `scripts/postprocess.py` | 임계값 × 최소 연결 면적 소거(확률 맵 읽기) |
| `scripts/sweep_thresh.py` | 타일 수준 임계값 스윕 |
| `scripts/zero_shot_clip.py` | CLIP 제로샷 대조 |
| `scripts/zero_shot_sam2.py` | SAM2 프롬프트식 세그멘테이션: `--mode oracle`(점 상한) / `grid`(격자+CLIP) / `pred`(모델의 대략적 위치 추정 후 윤곽) |
| `scripts/baseline_index.py` | 전통 RGB 지수 베이스라인(`--weights` 없음)과 슬라이딩 윈도 tile×stride 스윕(`--weights` 지정) |
| `scripts/gate.py` | 영상 수준 게이팅: `--mode fit` 특징 추출+로지스틱 회귀+5겹, `--mode eval` 전면 평가; `--feats all/model/color` |
| `scripts/make_figures.py` | 보고서용 그림(샘플 3연 + 오차, 학습 곡선, 전면 오버레이) |
| `smoke_test.py` | 엔드투엔드 자체 점검(합성 데이터 IoU ≈ 0.8 이면 통과) |

## 추가 실험 재현

```bash
# 전통 지수 베이스라인(영상별 oracle 임계값)과 슬라이딩 윈도 파라미터 스윕
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# 영상 수준 게이팅(먼저 특징 표를 계산하고, 이후 --reuse-feats 로 추론을 다시 돌리지 않음)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 세 가지 프롬프트 방식(.venv-mm 환경, HF_ENDPOINT=https://hf-mirror.com 필요)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## 세 가지 주의점

- `Meter.update(..., from_logits=True)`는 기본적으로 logits로 처리합니다. 이미 sigmoid를 거친 확률 맵을 넘길 때는 반드시
  `from_logits=False`를 써야 하며, 그렇지 않으면 두 번째 sigmoid 때문에 "전부 물로 예측"하게 됩니다.
- 가장자리 타일은 stride와 맞지 않습니다: `predict_full`은 마지막 행/열을 `dst[:, y:y+h]`로 잘라내고, 타일 수는
  `ceil((H-tile)/stride)+1`로 계산합니다. 12800 / 512 / 256은 정확히 나누어지므로 범위를 넘지 않습니다.
- `torch.load`는 이 스크립트가 학습한 checkpoint(pickle)만 읽고, 외부 출처 가중치는 읽지 않습니다.
