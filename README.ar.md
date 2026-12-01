> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — التقسيم الدلالي للمسطحات المائية في صور الاستشعار عن بعد كبيرة الحجم

التدريب الشامل ④: تقسيم دلالي للمسطحات المائية على GLH-water (250 صورة بحجم 12800×12800 بدقة 0.3 m، أي نحو 40.96 مليار بكسل موسوم)،
مع تجربة ضابطة تسأل هل يمكن لمخرجات نموذج متعدد الوسائط كبير في وضع Zero-shot أن تحل محل التقسيم المُوجَّه.

الإسهام الأساسي في **خط الأنابيب الهندسي**: تدريب على البلاطات → استدلال بنافذة منزلقة بلا حدود ظاهرة (متوسط التداخل + TTA) → مقاييس الصورة الكاملة والحدود → تحليل الإخفاقات.

## النتائج (مجموعة الاختبار: 25 صورة كاملة، tile 512 / stride 256 / TTA بأربعة اتجاهات / thresh 0.5)

| النموذج | IoU (الـ 25 كلها) | IoU (21 تحتوي ماءً، المتوسط / الوسيط) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (النموذج الرئيسي) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | انظر `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 بنمط Zero-shot (40 بلاطة تحقّق 512²) | 0.1673 | — | — | 0.2866 | — |

ثمة أربع صور اختبار كل وسومها صفر (يابسة محضة، 202/204/22/68)؛ يتنبأ النموذج بالماء في جميعها، وتُحسب IoU=0،
فتسحب متوسط «الـ 25 كلها» من 0.713 إلى 0.599 — وهو أكثر أنماط الفشل استحقاقًا للتقرير في هذه المهمة.

رفع tile الاستدلال للأوزان نفسها من SegFormer-B0 إلى **1024** (stride 512، دون TTA ودون إعادة تدريب) يعطي متوسطًا قدره **0.6419** على 25 صورة
(فرق مزدوج، فترة ثقة 95% [+0.0002,+0.0244]، معنوي)؛ وUNet كذلك من 0.5966 إلى **0.6088** (فترة الثقة [+0.0039,+0.0205]).
القيمة 1536 تعطي 0.6464 لكن فترة الثقة المزدوجة تعبر الصفر (الصور الصعبة تتحسن والسهلة تتراجع). أمّا التعدد المقياسي (0.75/1.0/1.25) فيُسيء النتيجة.
التفاصيل في `docs/report.html` §3.7.8 و`runs/compare/`.

## التثبيت

```bash
python -m venv .venv && . .venv/Scripts/activate
# بطاقات RTX من الفئة 50 (sm_120) تتطلب PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## ترتيب التشغيل (الأوامر المنفَّذة فعليًا على هذا الجهاز)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) فحص ذاتي لخط الأنابيب: بيانات تركيبية → تقطيع → تدريب → استدلال منزلق → تأكيدات المقاييس (نحو دقيقتين على المعالج)
$PY smoke_test.py

# 1) فحص البيانات → يطبع الاقتران/الأحجام/قيم القناع/نسبة الماء
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) التقطيع (512²، stride 512، الإبقاء على 25% من البلاطات السلبية / 30% للتحقق)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) التدريب: مرحلتان (3 عصور لأوزان قابلة للاستخدام، ثم بدء دافئ 6 عصور أخرى)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) تقييم الصورة الكاملة (‏--save-prob يحفظ خرائط الاحتمال كي لا تحتاج الاستئصالاّت اللاحقة إلى إعادة استدلال)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) الاستئصالات والرسوم
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) مقارنة ضابطة متعددة الوسائط بنمط Zero-shot (بيئة .venv-mm منفصلة، انظر requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## الملفات

| الملف | الوظيفة |
|---|---|
| `src/data.py` | قراءة/كتابة الصور الكبيرة، الاقتران، `tile_one` (أخذ عينات سلبية)، `TileDataset`، بيانات تركيبية |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (يحتاج smp)؛ BCE + soft Dice |
| `src/metrics.py` | IoU/Dice/P/R/mF1 لكل بكسل + **IoU للحدود** (تمدد 5 px) |
| `src/train.py` | تقسيم مجموعات، OneCycle، AMP، تحقّق لكل عصر، بدء دافئ بـ`--init`، يحفظ `best.pt` و`log.csv` |
| `src/infer_full.py` | متوسط التداخل بنافذة منزلقة، TTA، تجميع الدفعات (`--batch`)، تعدد المقاييس (`--scales`)، أقنعة/تراكيب الصورة الكاملة، مقاييس الصورة الكاملة |
| `scripts/make_tiles.py` | تصدير البلاطات (صور jpg q95 + أقنعة png) |
| `scripts/check_dataset.py` | فحص البيانات، يُنتج بطاقة بيانات تصلح للتقرير |
| `scripts/eval_full.py` | تقييم الصورة الكاملة (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | تجميع عدة ملفات `eval_full.csv`: المتوسط، فترة ثقة 95%، الفرق المزدوج (`runs/compare/`) |
| `scripts/postprocess.py` | استئصال العتبة × أصغر مساحة متصلة (يقرأ خرائط الاحتمال) |
| `scripts/sweep_thresh.py` | مسح للعتبة على مستوى البلاطة |
| `scripts/zero_shot_clip.py` | مقارنة ضابطة بنمط Zero-shot عبر CLIP |
| `scripts/zero_shot_sam2.py` | تقسيم موجَّه بالنصوص في SAM2: `--mode oracle` (حد أعلى بالنقاط) / `grid` (شبكة + CLIP) / `pred` (تحديد موضع خشن من النموذج ثم رسم الحد) |
| `scripts/baseline_index.py` | خط أساس بمؤشرات RGB التقليدية (بلا `--weights`) ومسح tile×stride بالنافذة المنزلقة (مع `--weights`) |
| `scripts/gate.py` | بوّابة على مستوى الصورة: `--mode fit` استخراج الميزات + انحدار لوجستي + 5 ثنيات، `--mode eval` تقييم الصورة الكاملة؛ `--feats all/model/color` |
| `scripts/make_figures.py` | رسوم التقرير (ثلاثية نموذجية + الخطأ، منحنيات التدريب، تركيب الصورة الكاملة) |
| `smoke_test.py` | فحص ذاتي شامل (ينجح عند IoU التركيبي ≈ 0.8) |

## إعادة إنتاج التجارب الإضافية

```bash
# خط أساس بالمؤشرات التقليدية (عتبة oracle لكل صورة) ومسح معاملات النافذة المنزلقة
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# بوّابة على مستوى الصورة (احسب جدول الميزات أولًا، ثم استخدم --reuse-feats لتفادي إعادة الاستدلال)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 بثلاث طرق تنبيه (بيئة .venv-mm، يتطلب HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## ثلاث ملاحظات

- `Meter.update(..., from_logits=True)` تفترض المعالجة كـ logits افتراضيًا؛ وعند تمرير خريطة احتمالات مرّت بـ sigmoid يجب كتابة
  `from_logits=False`، وإلا جعلت sigmoid الثانية النتيجة «كل شيء ماء».
- بلاطات الحافة لا تنطبق مع stride: يقتطع `predict_full` الصف/العمود الأخير بـ`dst[:, y:y+h]`، ويحسب عدد البلاطات بـ
  `ceil((H-tile)/stride)+1`؛ و12800 / 512 / 256 تقسم قسمة تامة فلا يحدث تجاوز.
- `torch.load` يحمّل فقط نقاط حفظ درّبها هذا السكربت (pickle)، ولا يحمّل أوزانًا من مصادر خارجية.
