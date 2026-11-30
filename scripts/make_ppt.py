# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv。
"""生成 12/2 课堂汇报 PPT（16:9，14 页，含演讲者备注）。

用法：python -m scripts.make_ppt
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

FIG = Path("docs/figs")
OUT = Path(r"C:\Users\tianc\Downloads\2025302132254-马天陈-综合实习汇报.pptx")

FONT = "Microsoft YaHei"
INK = RGBColor(0x10, 0x18, 0x28)
GREY = RGBColor(0x5B, 0x65, 0x72)
MUTED = RGBColor(0x96, 0x9E, 0xA9)
ACC = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x0E, 0x7C, 0x66)
LIGHT = RGBColor(0xF4, 0xF5, 0xF7)
LINE = RGBColor(0xDF, 0xE3, 0xE8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

DECK = "大幅面遥感影像水体提取"
FOOT = "马天陈 · 2025302132254 · 综合实习"


# ---------------------------------------------------------------- 基础组件
def _tx(s, left, top, width, height):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    return tf


def _p(tf, first, text, size, color=INK, bold=False, space_before=0, space_after=0, align=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.text = text
    p.font.size = Pt(size)
    p.font.name = FONT
    p.font.bold = bold
    p.font.color.rgb = color
    if space_before:
        p.space_before = Pt(space_before)
    if space_after:
        p.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    return p


def _rect(s, left, top, width, height, fill, radius=None):
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = s.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if radius:
        sh.adjustments[0] = radius
    return sh


def set_notes(s, text):
    tf = s.notes_slide.notes_text_frame
    if tf is not None and text:
        tf.text = text


def page(prs, title, kicker="", n=0, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0.62, 0.52, 0.075, 0.62, ACC)
    tf = _tx(s, 0.86, 0.42, 11.6, 0.62)
    _p(tf, True, title, 26, INK, True)
    if kicker:
        tf2 = _tx(s, 0.86, 0.98, 11.6, 0.34)
        _p(tf2, True, kicker, 12, GREY)
    _rect(s, 0.62, 1.42, 12.1, 0.012, LINE)
    if n:
        tf3 = _tx(s, 0.62, 6.92, 8.0, 0.3)
        _p(tf3, True, FOOT, 9, MUTED)
        tf4 = _tx(s, 11.9, 6.92, 0.85, 0.3)
        _p(tf4, True, f"{n:02d}", 10, MUTED, True, align=PP_ALIGN.RIGHT)
    set_notes(s, notes)
    return s


def bullets(s, items, left=0.7, top=1.72, width=7.0, height=4.9, size=14.5, gap=9):
    tf = _tx(s, left, top, width, height)
    for i, it in enumerate(items):
        sub = isinstance(it, tuple) and it[0].startswith("  ")
        text = it.strip() if isinstance(it, str) else it[0].strip()
        p = _p(tf, i == 0, ("– " if sub else "• ") + text, size - (1.5 if sub else 0),
               GREY if sub else INK, False, space_after=gap)
        p.line_spacing = 1.25
    return tf


def kpi(s, items, top=1.72, height=1.12, left=0.7, width=12.02, gap=0.2):
    n = len(items)
    w = (width - gap * (n - 1)) / n
    for i, (value, label, color) in enumerate(items):
        x = left + i * (w + gap)
        _rect(s, x, top, w, height, LIGHT, radius=0.06)
        _rect(s, x, top, 0.05, height, color)
        tf = _tx(s, x + 0.22, top + 0.12, w - 0.35, 0.55)
        _p(tf, True, value, 27, color, True)
        tf2 = _tx(s, x + 0.22, top + 0.66, w - 0.35, 0.4)
        _p(tf2, True, label, 10.5, GREY)


def table(s, header, rows, left=0.7, top=2.0, width=12.02, size=11.5, row_h=0.4,
          bold_cols=(), widths=None, accent_cells=()):
    shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top),
                               Inches(width), Inches(row_h * (len(rows) + 1)))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    if widths:
        for i, w in enumerate(widths):
            tbl.columns[i].width = Inches(w)
    for r in range(len(rows) + 1):
        tbl.rows[r].height = Inches(row_h)
    for c, h in enumerate(header):
        cell = tbl.cell(0, c)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = INK
        cell.vertical_anchor = 3                      # middle
        cell.margin_left = cell.margin_right = Inches(0.08)
        _p(cell.text_frame, True, h, size, WHITE, True)
    for r, row in enumerate(rows, start=1):
        for c, v in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            cell.vertical_anchor = 3
            cell.margin_left = cell.margin_right = Inches(0.08)
            hot = (r - 1, c) in accent_cells
            _p(cell.text_frame, True, str(v), size, ACC if hot else INK,
               c in bold_cols or hot)
    return tbl


def callout(s, text, top=6.1, left=0.7, width=12.02, height=0.62, color=ACC, size=12.5):
    _rect(s, left, top, width, height, LIGHT, radius=0.08)
    _rect(s, left, top, 0.055, height, color)
    tf = _tx(s, left + 0.24, top + 0.1, width - 0.4, height - 0.16)
    _p(tf, True, text, size, INK)


def pic(s, name, left, top, width, caption=""):
    path = FIG / name
    if path.exists():
        s.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))
    if caption:
        tf = _tx(s, left, top + width * 0.42, width, 0.3)
        _p(tf, True, caption, 10, MUTED, align=PP_ALIGN.CENTER)


def card(s, x, y, w, h, title, body, color=ACC):
    _rect(s, x, y, w, h, WHITE)
    _rect(s, x, y, w, 0.045, color)
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.background()
    sh.line.color.rgb = LINE
    sh.line.width = Pt(0.75)
    tf = _tx(s, x + 0.18, y + 0.2, w - 0.36, 0.42)
    _p(tf, True, title, 13, INK, True)
    tf2 = _tx(s, x + 0.18, y + 0.62, w - 0.36, h - 0.8)
    _p(tf2, True, body, 11, GREY).line_spacing = 1.2


# ---------------------------------------------------------------- 各页
def build(path: Path = OUT) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)

    # 01 封面
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, INK)
    _rect(s, 0.95, 1.86, 0.09, 1.1, ACC)
    tf = _tx(s, 1.2, 1.72, 10.8, 1.0)
    _p(tf, True, "大幅面遥感影像水体提取", 40, WHITE, True)
    tf2 = _tx(s, 1.2, 2.72, 10.8, 0.6)
    _p(tf2, True, "12800² 像素上的切块训练与滑窗推理，以及与多模态零样本的对照", 17,
       RGBColor(0xE8, 0xC5, 0xC0))
    _rect(s, 1.2, 3.62, 4.2, 0.012, RGBColor(0x3A, 0x44, 0x52))
    stats = [("0.6419", "最优整幅 IoU", "25 张测试图"), ("250 张", "12800² 影像", "0.3 m 分辨率"),
             ("7 组", "对照实验", "全部为负结果")]
    for i, (v, k, sub) in enumerate(stats):
        x = 1.2 + i * 3.55
        tv = _tx(s, x, 3.95, 3.2, 0.5)
        _p(tv, True, v, 26, WHITE, True)
        tk = _tx(s, x, 4.48, 3.2, 0.3)
        _p(tk, True, k, 11, RGBColor(0xB8, 0xC0, 0xCC))
        ts = _tx(s, x, 4.74, 3.2, 0.3)
        _p(ts, True, sub, 10, RGBColor(0x78, 0x82, 0x91))
    tf3 = _tx(s, 1.2, 6.15, 11.0, 0.9)
    _p(tf3, True, "综合实习 · 基于深度学习与多模态大模型的遥感图像场景智能解译", 13,
       RGBColor(0x9A, 0xA3, 0xB2))
    _p(tf3, False, "马天陈 · 2025302132254 · 2025 年 12 月 2 日", 15, WHITE, True, space_before=6)
    set_notes(s, (
        "开场 30 秒：我选了 GLH-water 这个大幅面水体数据集，因为它同时踩中‘大幅面’和‘多模态大模型’两个关键词。"
        "一句话结论：用 8 GB 笔记本显卡训出来的模型，整幅 IoU 0.5966；把推理块放大到 1024² 可以免费提到 0.6419。"
    ))

    # 02 目录
    s = page(prs, "这次讲什么", "12 分钟，四段：问题 → 方法 → 结果 → 结论", 2,
             notes="跟听众对齐结构：前三段是正文，第四段是我最想让人记住的部分——哪些方向已经被实验排除。")
    items = [("01", "问题", "1.6 亿像素、标注极稀疏、4 张空图"),
             ("02", "方法", "512² 切块训练 → 滑窗整幅推理"),
             ("03", "结果", "主结果 / 骨干对照 / 七组负结果"),
             ("04", "结论", "瓶颈在哪，下一步按性价比排序")]
    for i, (num, head, body) in enumerate(items):
        y = 1.85 + i * 1.2
        tn = _tx(s, 0.75, y, 0.9, 0.6)
        _p(tn, True, num, 24, ACC, True)
        th = _tx(s, 1.6, y, 3.0, 0.4)
        _p(th, True, head, 19, INK, True)
        tb2 = _tx(s, 4.5, y + 0.06, 8.0, 0.4)
        _p(tb2, True, body, 14, GREY)
        _rect(s, 0.75, y + 0.98, 11.9, 0.008, LINE)

    # 03 任务与数据
    s = page(prs, "任务与数据", "GLH-water：全球尺度高分水体标注数据集", 3,
             notes="强调三个数字：250 张、每张 1.6 亿像素、0.3 米。然后点出四个难点——后面所有实验都在跟这四个难点较劲。")
    bullets(s, [
        "任务：像元级二分类（水域 / 非水域），输出 12800×12800 整幅掩膜",
        "数据：官方切分 200 / 25 / 25 张，单张 1.64 亿像素，0.3 m 分辨率，共 5.0 GB",
        "标注：同名 PNG，取值仅 0 / 255；水体极稀疏，训练影像占比中位数 < 1%",
        "评分口径：整幅滑窗推理后按影像算 IoU，再对 25 张取平均",
    ], width=6.15, size=13.5)
    table(s, ["划分", "影像数", "含水影像", "纯陆地影像"], [
        ["训练", "200", "140", "60"],
        ["验证", "25", "21", "4"],
        ["测试", "25", "21", "4"],
    ], left=0.7, top=4.55, width=6.15, size=12, row_h=0.38, bold_cols=(0,),
       widths=[2.0, 1.4, 1.4, 1.35], accent_cells=((2, 3),))
    for i, (h, b) in enumerate([("大幅面", "单张 1.6 亿像素，8 GB 显存装不下整幅"),
                                ("极不平衡", "多数切块纯陆地，直接训练会退化成全判陆地"),
                                ("空标签", "测试集 4 张完全无水，误检无处藏"),
                                ("细河道", "122.jpg 真值仅 0.4%，宽度常 < 3 像元")]):
        card(s, 7.05 + (i % 2) * 2.9, 1.78 + (i // 2) * 1.78, 2.75, 1.45, h, b)

    # 04 方法
    s = page(prs, "方法：把大幅面拆成两个小问题", "切块训练解决显存，滑窗推理解决整幅输出", 4,
             notes="关键是‘同一套 512² 的处理贯穿训练和推理’，以及按源影像分组划分——这条防泄漏纪律后面救了我一次。")
    steps = [("1 切块", "512×512 / stride 512\n负块随机保留 25%"),
             ("2 训练", "UNet base=32\nBCE + soft Dice"),
             ("3 滑窗", "512 / stride 256\n重叠区取平均"),
             ("4 拼回", "整幅概率图\n阈值 0.5"),
             ("5 评测", "逐图 IoU → 25 张均值")]
    for i, (h, b) in enumerate(steps):
        x = 0.7 + i * 2.42
        card(s, x, 1.78, 2.28, 1.45, h, b, ACC if i < 2 else GREEN)
    bullets(s, [
        "训练量：56 667 训练块 / 7 779 验证块；两段共 9 epoch（3 + 热启动 6），RTX 5070 Laptop 8 GB",
        "优化：AdamW + OneCycle、AMP、梯度裁剪 1.0、bs 8、lr 2×10⁻⁴；损失对稀疏前景更稳",
        "防泄漏：按源影像分组切分，相邻块不会同时进训练集与验证集",
    ], top=3.5, width=12.0, size=13.5)
    callout(s, "为什么是 512²：8 GB 显存实测峰值 6.0 GB（bs 8）；1024² 训练必 OOM，而这套流程的精度在推理端靠放大推理块拿到（第 11 页 0.6419）",
            top=4.72, height=0.7, size=12.5)

    # 05 主结果
    s = page(prs, "主结果：整幅影像级评测", "25 张测试图，tile 512 / stride 256，无 TTA", 5,
             notes="重点解释两件事：IoU 与边界 IoU 几乎相等说明误差是区域级；4 张空图把均值拉低约 0.11，"
                   "所以我后面一直同时报‘全 25 张’和‘含水 21 张’两个口径。")
    kpi(s, [("0.5966", "全部 25 张 IoU", ACC), ("0.7103", "含水 21 张 · 均值", GREEN),
            ("0.7823", "含水 21 张 · 中位", GREEN), ("0.0000", "纯陆地 4 张", GREY)])
    table(s, ["口径", "IoU", "Dice", "精确率", "召回率", "mF1", "边界 IoU"], [
        ["全部 25 张", "0.5966", "0.6750", "0.7370", "0.6564", "0.8143", "0.5962"],
        ["含水 21 张 · 均值", "0.7103", "0.8036", "0.8774", "0.7814", "0.8856", "—"],
        ["含水 21 张 · 中位", "0.7823", "—", "—", "—", "—", "—"],
        ["纯陆地 4 张", "0.0000", "—", "—", "—", "—", "0.4551"],
    ], top=3.05, size=12, bold_cols=(1,), widths=[3.2, 1.5, 1.5, 1.6, 1.6, 1.4, 1.2])
    callout(s, "IoU 0.5966 ≈ 边界 IoU 0.5962 → 误差是区域级的，不是描边级；含水影像中位 0.78，"
               "最好的三张 156 / 180 / 52 都在 0.95 以上", top=5.55)

    # 06 定性
    s = page(prs, "定性结果：两张图说明全部问题", "每行：原图 / 真值 / 预测 / 误差图（红=误检，蓝=漏检）", 6,
             notes="左边这张 156 是大片水体，边界干净、IoU 0.938；右边这张 204 完全没有水，却被判了将近一半面积。"
                   "两张放在一起就是全部结论：模型会描边，但对‘像水的干地’没有判别力。")
    pic(s, "fig_row_156.png", 0.7, 1.5, 7.0)
    pic(s, "fig_row_204.png", 0.7, 4.15, 7.0)
    tf = _tx(s, 8.05, 1.52, 4.6, 0.4)
    _p(tf, True, "156.jpg（含水）", 14, GREEN, True)
    bullets(s, [
        "IoU 0.938，大片水体边界干净",
        "窄河道也能连成线",
    ], left=8.05, top=1.92, width=4.6, size=12, gap=6)
    tf = _tx(s, 8.05, 4.17, 4.6, 0.4)
    _p(tf, True, "204.jpg（无水）", 14, ACC, True)
    bullets(s, [
        "真值全 0，预测 47.33% 水体",
        "湿草与浅色滩涂在 RGB 上与浅水同色",
        "阈值与最小面积都救不回来（见下一页）",
    ], left=8.05, top=4.55, width=4.6, size=12, gap=5)
    callout(s, "描边不是瓶颈：IoU 与边界 IoU 只差 0.0004；真正的瓶颈是「这块地像不像水」",
            top=6.62, height=0.5, size=11.5)

    # 07 曲线与误差
    s = page(prs, "训练过程与整幅误差", "验证 IoU 在第 5 epoch 见顶后回落；整幅叠加图看误差形状", 7,
             notes="曲线说明再加 epoch 收益有限，这是后来决定‘换骨干而不是加轮数’的依据。"
                   "右边是 156.jpg 整幅 12800² 的推理结果，绿=判对，红=误检，蓝=漏检——红色主要成片出现在陆地深处。")
    pic(s, "fig_curve.png", 0.75, 1.6, 7.35)
    tf = _tx(s, 0.75, 4.12, 7.35, 0.35)
    _p(tf, True, "两段训练：3 epoch + 热启动 6 epoch（左：训练损失，右：验证块 IoU）", 11, MUTED)
    pic(s, "fig_full.png", 8.35, 1.6, 4.4, "156.jpg 整幅推理（绿=正确 / 红=误检 / 蓝=漏检）")
    bullets(s, [
        "第 5 epoch 验证 IoU 0.6343 见顶，第 6 epoch 回落到 0.601",
        "验证块指标偏乐观：2000 块里纯陆块只占 54.5%，全量是 43.0%",
        "所以后面一律用整幅 25 张 IoU 排序，不用验证块",
    ], left=0.75, top=4.55, width=7.35, size=12.5, gap=4)
    tf = _tx(s, 8.35, 3.55, 4.4, 1.4)
    _p(tf, False, "整幅 12800² 一次推理约 82 s（tile 512 / stride 256）；"
                  "红色误检集中在没有水体的大片耕地与湿草；"
                  "蓝色漏检集中在宽度不到 3 像元的细河道。", 12, GREY)
    callout(s, "最佳验证 IoU 0.6343（第 5 epoch），其后回落到 0.601 → 该配置已接近平台上界，单纯加轮数收益有限",
            top=6.2, height=0.55, size=12)

    # 08 失败分析
    s = page(prs, "失败分析：错误从哪来", "4 张空图 + 一条细河道，占掉了大部分误差", 8,
             notes="这一页是全场最容易被问的地方：误检不是噪点，是成片的‘像水的地物’。因此阈值和最小连通面积都救不回来。")
    table(s, ["影像", "真值", "预测水体占比", "IoU", "判断"], [
        ["204.jpg", "无水", "47.33%", "0.000", "整片滩涂 / 湿草被判成水"],
        ["202.jpg", "无水", "20.61%", "0.000", "同上，颜色与浅水区重叠"],
        ["22.jpg", "无水", "10.65%", "0.000", "同上，植被阴影参与"],
        ["68.jpg", "无水", "0.02%", "0.000", "只差 5000 像素就能判对"],
        ["122.jpg", "0.4% 细河道", "0.05%", "0.125", "欠检：召回 0.125，精确率 0.999"],
    ], top=1.78, size=12, bold_cols=(3,), row_h=0.46, widths=[1.8, 2.0, 2.6, 1.4, 4.2],
        accent_cells=((4, 3),))
    callout(s, "误检面积远超 1% → 不是零散噪点，是成片的「像水的地物」；细河道失败是欠检，与 Dice 的前景偏置有关",
            top=4.62)
    bullets(s, [
        "误检不是噪点：面积普遍 > 10%，连成片 → 阈值、最小连通面积这类后处理无从下手（第 9 页）",
        "根本原因：本数据只有 RGB，水体与湿草、浅滩、阴影在可见光上几乎同色；真正的判别线索在近红外",
        "细河道反过来是欠检：召回 0.125 / 精确率 0.999 —— 精确率已经到顶，缺的是分辨率与上下文",
    ], top=5.45, width=12.0, size=12.5, gap=6)

    # 09 负结果
    s = page(prs, "七组负结果：什么不管用", "每一项都有对照实验，不是猜测", 9,
             notes="这是我报告里最有价值的部分：把时间花在七个方向上都失败，说明瓶颈不在后处理，而在外观歧义。"
                   "如果只讲成功的一面，听众会以为随便调调就能提分。")
    table(s, ["尝试", "做法", "结果（整幅 IoU）", "结论"], [
        ["后处理", "阈值 × 最小连通面积 15 组", "0.5965 → 0.6075", "只能抹掉 68.jpg，其余空图无效"],
        ["TTA", "4 向翻转平均", "0.5966 → 0.5986", "+0.002，耗时 4 倍，弃用"],
        ["负样本比例", "负块 25% → 50% + 颜色抖动", "204 误检 47.3% → 50.0%", "不是采样比例问题"],
        ["影像级门控", "13 维特征 + 逻辑回归", "0.5965 → 0.5020", "CV AUC 0.91 是假象，循环依赖"],
        ["SAM2 精修", "质心点 / 负点 / 外接框提示", "0.5154 → 0.4031", "提示方式比掩膜质量更关键"],
        ["伪 NDWI", "第 4 输入通道 (G−R)/(G+R)", "0.5515 → 0.5485", "同预算对照：无收益"],
        ["滑窗重叠", "stride 256 → 512", "0.5966 → 0.5855", "只值 +0.011，可省一半时间"],
    ], top=1.75, size=11, bold_cols=(2,), row_h=0.4,
        widths=[1.9, 4.2, 2.9, 3.0])
    callout(s, "共同指向：瓶颈是「水体与湿草、滩涂、阴影的外观重叠」——后处理与采样都改不了这一层",
            top=5.45)

    # 10 骨干对照
    s = page(prs, "骨干对照：训练预算决定排名", "同一份数据、同一整幅评测；上三行在云端 4090 上跑 12 epoch / bs 16", 10,
             notes="这页是对自己之前结论的修正：本机 3 epoch 时 SegFormer 输给 UNet，我以为是 Transformer 不行；"
                   "拉到 4090 上给足预算后它反超，而且每 epoch 只要 4.3 分钟。误差棒 0.014 是必须主动交代的。")
    table(s, ["骨干 / 训练", "参数量", "单 epoch", "验证块 IoU", "整幅 IoU", "精确率", "召回率"], [
        ["SegFormer-B0 12ep bf16", "3.7 M", "4.3 min", "0.7528", "0.6296", "0.7343", "0.7213"],
        ["DeepLabV3-R50 12ep fp16", "42.0 M", "14.4 min", "0.6932", "0.6007", "0.6880", "0.7134"],
        ["UNet 续训 6ep（seed 2026）", "5.1 M", "20.8 min", "0.6592", "0.6103", "0.7536", "0.6584"],
        ["UNet 续训 8ep（seed 2027）", "5.1 M", "10.5 min", "0.6753", "0.5966", "0.7289", "0.6485"],
        ["UNet 256² 16ep bf16", "5.1 M", "9.4 min", "0.3978", "0.5747", "0.7100", "0.6645"],
    ], top=1.72, size=11, bold_cols=(4,), row_h=0.42,
        widths=[3.4, 1.3, 1.5, 1.7, 1.5, 1.4, 1.2], accent_cells=((0, 4),))
    bullets(s, [
        "SegFormer-B0 整幅最高、每 epoch 只要 4.3 min（UNet 续训的 1/5、DeepLabV3 的 30%）",
        "本机 3 epoch 时它块级高 0.17、整幅低 0.12 → 是训练不足，不是块级指标天生不可用",
        "误差棒：同一权重只换种子，整幅 0.6103 vs 0.5966（差 0.014）→ 小于它的差异都不算数",
    ], top=4.45, width=12.0, size=12.5, gap=6)
    callout(s, "结论：给足预算的 SegFormer-B0 既最好也最快 —— 选型不该只看本机 3 epoch 的结果，也不该用块级验证排序",
            top=5.6, color=GREEN, size=12.5)

    # 11 推理尺度
    s = page(prs, "免费午餐：把推理块放大", "同一个 SegFormer-B0 权重，只改推理滑窗块大小，不重训、不做 TTA", 11,
             notes="这是唯一稳定为正的改进：512→768→1024，整幅 IoU 单调上升，召回率几乎不变，说明是少误检。"
                   "幅度 +0.012 仍在噪声内，但三个尺度同向，比单点可信。")
    kpi(s, [("0.6296", "512² 推理块", GREY), ("0.6372", "768² 推理块", INK),
            ("0.6419", "1024² 推理块", GREEN), ("+0.012", "相比 512² 提升", GREEN)], top=1.72)
    table(s, ["推理块 / 步长", "每块像素", "整幅 IoU", "精确率", "召回率", "mF1", "边界 IoU"], [
        ["512 / 256（报告主结果）", "0.26 M", "0.6296", "0.7343", "0.7213", "0.8284", "0.6286"],
        ["768 / 384", "0.59 M", "0.6372", "0.7421", "0.7214", "0.8321", "0.6363"],
        ["1024 / 512", "1.05 M", "0.6419", "0.7486", "0.7192", "0.8349", "0.6411"],
    ], top=3.05, size=12, bold_cols=(2,), row_h=0.42,
        widths=[3.4, 1.5, 1.5, 1.5, 1.5, 1.3, 1.3], accent_cells=())
    callout(s, "三种配置总覆盖像素相同，耗时相近 → 差别只在每块看到的上下文；召回率不变说明增益来自少误检",
            top=4.85)
    callout(s, "对比：TTA +0.002、滑窗重叠 +0.011、后处理 +0.011 —— 都落在种子噪声 0.014 以内，只有放大推理块稳定为正",
            top=5.6, color=GREEN, size=12)

    # 12 多模态
    s = page(prs, "多模态大模型：能描边，不会找水", "CLIP 与 SAM2 都是零样本，未用任何水体标注训练", 12,
             notes="这页回答老师最关心的‘大模型在这个任务上到底行不行’。答案是：给它正确位置，它描边很准（0.77）；"
                   "让它自己找水，只有 0.16。所以价值在交互式标注，不在替代有监督分割。")
    table(s, ["方案", "提示方式", "IoU", "解释"], [
        ["CLIP ViT-B/32", "文本提示（水 / 陆地），窗口 224", "0.1673", "语义可分但边界粗糙，阈值极敏感"],
        ["SAM2.1-tiny", "6×6 网格点 + CLIP 判别（全自动）", "0.1610", "与 CLIP 同量级，定位是瓶颈"],
        ["SAM2.1-tiny", "oracle 质心点（上界参考）", "0.7734", "给对位置就描得准 → 能力在，提示缺"],
        ["SAM2.1-tiny", "模型粗掩膜 → 质心点 / 加负点 / 外接框", "0.3802 / 0.4031 / 0.3730",
         "自动提示仍不如直接用粗掩膜"],
        ["本工作（有监督）", "—", "0.5966", "含水影像中位 0.78"],
    ], top=1.75, size=11.5, bold_cols=(2,), row_h=0.46, widths=[2.5, 4.2, 2.0, 3.3],
        accent_cells=((2, 2),))
    callout(s, "零样本现在只能做弱标注、预筛、交互式精修的起点；真正值钱的用法是逐目标框 + 负点的半自动标注",
            top=4.78)
    bullets(s, [
        "CLIP 靠语义：能把「水」和「陆地」排序，但掩膜粗糙、阈值极敏感（0.70 时 0.167，0.75 以上全 0）",
        "SAM2 靠提示：oracle 0.7734 说明描边能力已接近有监督模型，缺的是「哪里是水」这一定位环节",
        "两者失败的方式不同，结论一致：这条任务上，大模型目前替代不了有监督分割，只能加速标注",
    ], top=5.65, width=12.0, size=12.5, gap=6)

    # 13 结论
    s = page(prs, "结论", "三句话，加一张下一步的性价比排序", 13,
             notes="三条结论按重要性排：方法可用、瓶颈在哪、大模型能做什么。下一步的顺序是按‘每单位时间能换多少 IoU’排的。")
    _rect(s, 0.7, 1.7, 5.9, 0.5, LIGHT)
    tf = _tx(s, 0.85, 1.76, 5.6, 0.4)
    _p(tf, True, "结论", 14, ACC, True)
    concl = [("① 可用", "512² 切块 + 滑窗推理在 8 GB 单卡上跑通，整幅 IoU 0.5966，推理块放大到 1024² 可到 0.6419"),
             ("② 瓶颈", "七组改进全部无效或 < 0.02 → 卡在外观歧义与欠训，不是后处理、采样或提示"),
             ("③ 大模型", "会描边、不会找水：oracle 0.77 vs 全自动 0.16，价值在交互式标注")]
    for i, (h, b) in enumerate(concl):
        y = 2.35 + i * 1.35
        th = _tx(s, 0.8, y, 5.7, 0.35)
        _p(th, True, h, 13.5, INK, True)
        tb2 = _tx(s, 0.8, y + 0.36, 5.7, 0.85)
        _p(tb2, True, b, 11.5, GREY).line_spacing = 1.25
    _rect(s, 6.95, 1.7, 5.75, 0.5, LIGHT)
    tf = _tx(s, 7.1, 1.76, 5.5, 0.4)
    _p(tf, True, "下一步（按性价比）", 14, GREEN, True)
    for i, t in enumerate(["多光谱 / 真 NDWI 波段：伪 NDWI 已证无效，需要原始波段",
                           "更强骨干 + 更大输入：SegFormer-B0 最优，可继续放大",
                           "SAM2 半自动标注：逐目标框 + 负点，榨出 0.77 上界",
                           "多种子复验：把 0.014 的误差棒做实"]):
        y = 2.35 + i * 1.02
        tn = _tx(s, 7.05, y, 0.4, 0.35)
        _p(tn, True, f"{i + 1}", 13, GREEN, True)
        tb3 = _tx(s, 7.45, y - 0.02, 5.1, 0.9)
        _p(tb3, True, t, 11.5, GREY).line_spacing = 1.2

    # 14 交付物
    s = page(prs, "交付物", "代码、权重、报告、复现步骤全部随包，一条命令可自检", 14,
             notes="最后一页留给可复现性：压缩包里有代码、权重、报告、PPT 和实验记录，smoke_test 一条命令验证环境。谢谢。")
    cards = [("报告", "综合实习报告.pdf，15 页", "含 18 小节与全部对照实验"),
             ("代码", "src/ + scripts/", "数据、模型、指标、训练、推理、评测"),
             ("权重", "UNet 主模型 + 对照模型", "runs/*/best.pt 与 log.csv"),
             ("租卡包", "remote/", "离线 wheel、setup.sh、run_queue.sh"),
             ("自检", "python smoke_test.py", "合成数据端到端 IoU 0.9942 → PASS"),
             ("实验记录", "runs/*.csv / *.npz", "评测、消融、门控、标定全部留档")]
    for i, (h, mid, sub) in enumerate(cards):
        x = 0.7 + (i % 3) * 4.1
        y = 1.78 + (i // 3) * 2.0
        _rect(s, x, y, 3.85, 1.8, LIGHT, radius=0.06)
        th = _tx(s, x + 0.22, y + 0.18, 3.4, 0.32)
        _p(th, True, h, 13, ACC, True)
        tm = _tx(s, x + 0.22, y + 0.6, 3.45, 0.6)
        _p(tm, True, mid, 11.5, INK, True)
        ts = _tx(s, x + 0.22, y + 1.18, 3.45, 0.5)
        _p(ts, True, sub, 10, GREY)
    callout(s, "谢谢，欢迎提问 —— 代码与报告已打包，实验记录可逐条复现", top=5.95, height=0.6, size=13)

    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
    return path


if __name__ == "__main__":
    print("已生成", build())
