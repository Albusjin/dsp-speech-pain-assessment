# -*- coding: utf-8 -*-
"""生成极简黑白线框风格 DSP 大作业结题汇报 PPT（8 分钟双人分工版，共 15 页）。

视觉风格参考用户提供的极简黑白几何线框模板：
  - 纯白大留白画布 + 极浅几何圆背景暗纹 + 四角黑块 / × 极简锚点
  - 顶部四段式进度导航栏（当前 Part 黑底反白高亮）
  - 1pt 细黑框线框卡片（左大图 + 右三张精炼结论卡），拒绝密集小字与孤字断行
  - 双人均衡分工：上半场（Part I–II，6 页正文，谢明睿）+ 下半场（Part III–IV，6 页正文，王锦），仅中间交接 1 次

用法：
  py -3.12 scripts/build_report_ppt.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SCRIPT_PATH = Path(__file__).resolve()
if (SCRIPT_PATH.parents[1] / "repo").exists():
    ROOT = SCRIPT_PATH.parents[1]
    REPO = ROOT / "repo"
else:
    REPO = SCRIPT_PATH.parents[1]
    ROOT = REPO.parent

FIG_DIRS = [
    REPO / "docs" / "figures",
    ROOT / "reports" / "figures",
]
OUT_PPTX = ROOT / "DSP大作业结题汇报.pptx"

FONT_CN = "微软雅黑"
BLACK = RGBColor(0x11, 0x11, 0x11)
INK = RGBColor(0x1F, 0x23, 0x28)
BODY = RGBColor(0x42, 0x4A, 0x53)
MUTED = RGBColor(0x76, 0x80, 0x8C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BG = RGBColor(0xF6, 0xF7, 0xF9)
SOFT_CARD = RGBColor(0xFA, 0xFB, 0xFC)
RING_GRAY = RGBColor(0xE6, 0xE9, 0xEF)
BORDER_GRAY = RGBColor(0xD0, 0xD7, 0xDE)
TEAL = RGBColor(0x1B, 0x6B, 0x7B)
CRIMSON = RGBColor(0xA6, 0x34, 0x29)

W, H = 13.333, 7.5
TOTAL_SLIDES = 15

PARTS = [
    "Part I · 问题与管线",
    "Part II · 泛化与信道",
    "Part IV" if False else "Part III · 融合与溯源",
    "Part IV · 中文与边界",
]


def find_fig(name: str) -> Path:
    for d in FIG_DIRS:
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Figure not found in {FIG_DIRS}: {name}")


def set_run_style(run, size: float, bold: bool = False, color: RGBColor = INK, font_name: str = FONT_CN) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font_name
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs", "a:latin"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", font_name)


def add_box(
    slide,
    l: float,
    t: float,
    w: float,
    h: float,
    fill: RGBColor | None = WHITE,
    line: RGBColor | None = BLACK,
    line_pt: float = 1.0,
    rounded: bool = False,
    radius: float = 0.04,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sp = slide.shapes.add_shape(shape_type, Inches(l), Inches(t), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_pt)
    sp.shadow.inherit = False
    if rounded:
        try:
            sp.adjustments[0] = radius
        except Exception:
            pass
    return sp


def add_oval(slide, l: float, t: float, w: float, h: float, fill: RGBColor | None, line: RGBColor | None = None, line_pt: float = 0.75):
    sp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(l), Inches(t), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_pt)
    sp.shadow.inherit = False
    return sp


def add_line(slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = BLACK, pt: float = 0.85):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(pt)
    ln.shadow.inherit = False
    return ln


def add_text(
    slide,
    l: float,
    t: float,
    w: float,
    h: float,
    paragraphs: list[dict],
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, pinfo in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = pinfo.get("align", align)
        p.space_after = Pt(pinfo.get("gap", 5))
        if "line_spacing" in pinfo:
            p.line_spacing = pinfo["line_spacing"]
        if "runs" in pinfo:
            for rspec in pinfo["runs"]:
                r = p.add_run()
                r.text = rspec["t"]
                set_run_style(
                    r,
                    rspec.get("size", 14),
                    rspec.get("bold", False),
                    rspec.get("color", INK),
                )
        else:
            r = p.add_run()
            r.text = pinfo["t"]
            set_run_style(
                r,
                pinfo.get("size", 14),
                pinfo.get("bold", False),
                pinfo.get("color", INK),
            )
    return tb


def add_ambient_background(slide, is_content: bool = True) -> None:
    """Minimalist geometric background motifs matching the user's English presentation template."""
    add_box(slide, 0, 0, W, H, fill=WHITE, line=None)
    add_oval(slide, 5.55, 4.30, 5.05, 5.05, fill=SOFT_BG, line=None)
    add_oval(slide, 2.55, 2.70, 1.65, 1.65, fill=SOFT_BG, line=None)
    add_oval(slide, -0.55, 5.85, 2.95, 2.95, fill=None, line=RING_GRAY, line_pt=0.75)
    add_oval(slide, 6.25, -1.55, 7.60, 7.60, fill=None, line=RING_GRAY, line_pt=0.75)

    # Corner anchors: top-left vertical black block, top-right '×', bottom-right black bar
    tl_y = 0.78 if is_content else 0.56
    tl_h = 0.34 if is_content else 0.38
    add_box(slide, 0.62, tl_y, 0.16, tl_h, fill=BLACK, line=None)
    add_text(
        slide, 12.22, tl_y - 0.06, 0.45, 0.40,
        [{"t": "×", "size": 17, "bold": False, "color": BLACK}],
        align=PP_ALIGN.CENTER,
    )
    add_box(slide, 11.98, 6.88, 0.74, 0.16, fill=BLACK, line=None)


def add_chrome(slide, page_no: int, part_idx: int, title_text: str, speaker: str, subtitle: str | None = None) -> None:
    """Top 4-Part black-inverted navigation bar + minimalist header & footer."""
    add_ambient_background(slide, is_content=True)

    # Top progress bar
    add_line(slide, 0.0, 0.56, W, 0.56, color=BORDER_GRAY, pt=0.6)
    add_text(
        slide, 0.60, 0.12, 2.35, 0.34,
        [{"t": "跨说话人语音测痛", "size": 12.5, "bold": True, "color": BLACK}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    tab_x0 = 3.10
    tab_w = 2.40
    for i, pname in enumerate(PARTS):
        tx = tab_x0 + i * tab_w
        if i > 0 and i != part_idx and (i - 1) != part_idx:
            add_line(slide, tx, 0.11, tx, 0.45, color=BLACK, pt=0.75)
        if i == part_idx:
            add_box(slide, tx, 0.0, tab_w, 0.56, fill=BLACK, line=None)
            add_text(
                slide, tx, 0.08, tab_w, 0.40,
                [{"t": pname, "size": 12.0, "bold": True, "color": WHITE}],
                align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
            )
        else:
            add_text(
                slide, tx, 0.08, tab_w, 0.40,
                [{"t": pname, "size": 11.5, "bold": False, "color": BODY}],
                align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
            )

    # Slide title (right of top-left black vertical block)
    add_text(
        slide, 0.92, 0.72, 9.65, 0.52,
        [{"t": title_text, "size": 21.5, "bold": True, "color": BLACK, "gap": 0}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    if subtitle:
        add_text(
            slide, 0.92, 1.21, 10.6, 0.30,
            [{"t": subtitle, "size": 11.5, "bold": False, "color": MUTED, "gap": 0}],
        )

    # Speaker wireframe pill
    add_box(slide, 10.68, 0.77, 1.44, 0.34, fill=WHITE, line=BLACK, line_pt=0.9, rounded=True, radius=0.18)
    add_text(
        slide, 10.68, 0.78, 1.44, 0.32,
        [{"t": f"主讲 · {speaker}", "size": 10.5, "bold": True, "color": BLACK, "gap": 0}],
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom-left quiet page number & section info
    add_text(
        slide, 0.62, 6.82, 8.5, 0.30,
        [{"t": f"{page_no:02d} / {TOTAL_SLIDES:02d}    ·    {PARTS[part_idx]}", "size": 9.8, "color": MUTED, "gap": 0}],
    )


def place_image(slide, fig_name: str, l: float, t: float, max_w: float, max_h: float, framed: bool = True) -> None:
    if framed:
        add_box(slide, l, t, max_w, max_h, fill=WHITE, line=BLACK, line_pt=0.9, rounded=False)
        pad = 0.10
        il, it, iw_max, ih_max = l + pad, t + pad, max_w - 2 * pad, max_h - 2 * pad
    else:
        il, it, iw_max, ih_max = l, t, max_w, max_h
    p = find_fig(fig_name)
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = iw_max
    h = w / ratio
    if h > ih_max:
        h = ih_max
        w = h * ratio
    slide.shapes.add_picture(
        str(p),
        Inches(il + (iw_max - w) / 2),
        Inches(it + (ih_max - h) / 2),
        Inches(w),
        Inches(h),
    )


def stack_three_cards(slide, l: float, t: float, w: float, total_h: float, cards: list[dict]) -> None:
    """Right-hand stack of 3 crisp 1pt wireframe takeaway cards (like Slide 12/13 of reference PPT)."""
    gap = 0.18
    ch = (total_h - gap * (len(cards) - 1)) / len(cards)
    for idx, c in enumerate(cards):
        cy = t + idx * (ch + gap)
        add_box(slide, l, cy, w, ch, fill=c.get("fill", WHITE), line=BLACK, line_pt=1.0, rounded=False)
        # Optional left accent tick inside card
        if "accent" in c:
            add_box(slide, l, cy, 0.06, ch, fill=c["accent"], line=None)
        paras = []
        if "metric" in c:
            paras.append({
                "runs": [
                    {"t": c["metric"], "size": 19.5, "bold": True, "color": c.get("metric_color", BLACK)},
                    {"t": f"   {c['head']}", "size": 13.5, "bold": True, "color": BLACK},
                ],
                "gap": 4,
            })
        else:
            paras.append({"t": c["head"], "size": 14.5, "bold": True, "color": BLACK, "gap": 5})
        for line_txt in c["lines"]:
            paras.append({"t": line_txt, "size": 12.0, "bold": False, "color": BODY, "gap": 3, "line_spacing": 1.18})
        add_text(slide, l + 0.18, cy + 0.11, w - 0.30, ch - 0.18, paras, valign=MSO_ANCHOR.MIDDLE)


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 封面 (Cover)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_ambient_background(s1, is_content=False)
    add_text(
        s1, 1.10, 2.05, 11.13, 1.75,
        [
            {"t": "基于语音信号处理的", "size": 34, "bold": True, "color": BLACK, "gap": 6},
            {"t": "跨说话人疼痛等级识别", "size": 38, "bold": True, "color": BLACK, "gap": 0},
        ],
        align=PP_ALIGN.CENTER,
    )
    add_line(s1, 5.85, 4.08, 7.48, 4.08, color=BLACK, pt=1.5)
    add_text(
        s1, 1.50, 4.30, 10.33, 1.35,
        [
            {"t": "数字信号处理（DSP）课程大作业结题汇报", "size": 16, "bold": False, "color": BODY, "gap": 14},
            {"t": "谢明睿  24342075      ·      王锦  24342069", "size": 15.5, "bold": True, "color": BLACK, "gap": 10},
            {"t": "TAME Pain 46 人 · 3,542 句英文受控队列   +   中文受控先导采集 9 人 · 108 段", "size": 11.5, "color": MUTED, "gap": 0},
        ],
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 2: 目录 / Contents (Homage to reference Slide 2 + dual-speaker split)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_ambient_background(s2, is_content=False)
    # Left chamfered box ("目录 / Contents")
    snip = s2.shapes.add_shape(MSO_SHAPE.SNIP_1_RECTANGLE, Inches(0.0), Inches(1.32), Inches(3.75), Inches(4.85))
    snip.fill.solid()
    snip.fill.fore_color.rgb = WHITE
    snip.line.color.rgb = BLACK
    snip.line.width = Pt(1.0)
    snip.shadow.inherit = False
    add_text(
        s2, 0.72, 2.85, 2.65, 1.95,
        [
            {"t": "目录", "size": 36, "bold": True, "color": BLACK, "gap": 4},
            {"t": "Contents", "size": 20, "bold": False, "color": BODY, "gap": 14},
            {"t": "双人汇报 · 约 8 分钟", "size": 11.5, "bold": False, "color": MUTED, "gap": 0},
        ],
    )
    toc_rows = [
        ("Part I", "问题定义、传统 DSP 管线与算子核验", "谢明睿  ·  第 03–05 页"),
        ("Part II", "跨句泛化、电话信道仿真与错误偏置拆解", "谢明睿  ·  第 06–08 页"),
        ("Part III", "预训练浅层融合与冷温水反混杂溯源", "王锦      ·  第 09–11 页"),
        ("Part IV", "中文受控小样本实验与研究结论边界", "王锦      ·  第 12–14 页"),
    ]
    for i, (pnum, ptitle, pwho) in enumerate(toc_rows):
        ry = 1.88 + i * 1.02
        add_box(s2, 4.18, ry, 8.35, 0.80, fill=WHITE, line=BLACK, line_pt=1.0, rounded=False)
        add_text(
            s2, 4.48, ry + 0.16, 1.35, 0.46,
            [{"t": pnum, "size": 15.5, "bold": True, "color": BLACK, "gap": 0}],
            valign=MSO_ANCHOR.MIDDLE,
        )
        add_text(
            s2, 5.85, ry + 0.16, 4.55, 0.46,
            [{"t": ptitle, "size": 14.5, "bold": False, "color": INK, "gap": 0}],
            valign=MSO_ANCHOR.MIDDLE,
        )
        add_text(
            s2, 10.35, ry + 0.16, 1.98, 0.46,
            [{"t": pwho, "size": 11.5, "bold": True, "color": TEAL if i < 2 else INK, "gap": 0}],
            align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
        )

    # =========================================================================
    # SLIDE 3 [Part I · 谢明睿]: 问题定义与防泄露评测协议 (3 clean columns)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3, 3, 0,
        "核心问题：仅凭一句话盲测陌生说话人的疼痛等级",
        "谢明睿",
        "研究动机源于首次来电疼痛初筛：无个人历史基线、无说话人身份、无文本与环境先验",
    )
    cols3 = [
        (
            "01  任务与标签界定",
            "单句跨说话人二分类",
            [
                "▪ 输入：单条 16 kHz 短句语音（约 2–4 s）",
                "▪ 标签：修订 NRS 1–3 为低分，4–10 为中高分",
                "▪ 约束：推理时严禁使用个人平时录音、说话人 ID 或冷/温水条件标记",
            ],
        ),
        (
            "02  数据清洗与防泄露",
            "7,044 → 3,542 句正式队列",
            [
                "▪ 100% 剔除 1,294 条口头报分句（.99999），阻断直接听数字作弊",
                "▪ 隔离 5 人（402 句）作算子开发调参，冻结 46 人（3,542 句）仅用于外测",
                "▪ 强制校验 PID、PCM 哈希与录音源跨折零重叠",
            ],
        ),
        (
            "03  评价口径与统计检验",
            "按人等权平衡准确率（BA）",
            [
                "▪ 先在每人内部归一化混淆矩阵，再对 46 人等权平均（常数猜测恒为 50.00%）",
                "▪ 统一共用 5 外折 × 3 内折冻结折表（86c683…）",
                "▪ 模型对比全部采用按人配对 2,000 次 Bootstrap 95% 置信区间",
            ],
        ),
    ]
    for i, (kicker, big, bullets) in enumerate(cols3):
        cx = 0.62 + i * 4.12
        add_box(s3, cx, 1.78, 3.86, 4.72, fill=WHITE, line=BLACK, line_pt=1.0, rounded=False)
        add_box(s3, cx, 1.78, 3.86, 0.08, fill=BLACK, line=None)
        paras = [
            {"t": kicker, "size": 12.0, "bold": True, "color": TEAL, "gap": 8},
            {"t": big, "size": 17.5, "bold": True, "color": BLACK, "gap": 16},
        ]
        for b in bullets:
            paras.append({"t": b, "size": 12.5, "color": BODY, "gap": 10, "line_spacing": 1.25})
        add_text(s3, cx + 0.24, 2.08, 3.38, 4.20, paras)

    # =========================================================================
    # SLIDE 4 [Part I · 谢明睿]: 信号处理管线 (Left fig0 + Right 3 cards)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4, 4, 0,
        "信号处理管线：6 大底层 DSP 算子与 37 维主特征面板",
        "谢明睿",
        "不直接调黑盒特征提取包，基于经典公式从 PCM 波形构建双支路声学管线（18/18 单测通过）",
    )
    place_image(s4, "fig0_signal_pipeline.png", 0.62, 1.66, 7.75, 4.92, framed=True)
    stack_three_cards(s4, 8.58, 1.66, 4.13, 4.92, [
        {
            "metric": "3 路",
            "head": "零相位带宽对照分支",
            "lines": [
                "16k_full / 16k_lp35 / 8k_lp35：101 阶 Kaiser 窗 FIR（3.5 kHz 截止，阻带衰减 −60 dB），严格分离滤波与降采样。",
            ],
        },
        {
            "metric": "6 个",
            "head": "底层构建核心 DSP 算子",
            "lines": [
                "双门限能量谱熵 VAD、YIN 基频（CMNDF + 抛物线插值）、周期微扰、自相关 HNR、Levinson-Durbin LPC 共振峰与 MFCC。",
            ],
        },
        {
            "metric": "37 维",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "防响度捷径主特征面板",
            "lines": [
                "主动剔除整句 rms_dbfs、MFCC C0 与超限 Shimmer，由 11 维声源/声道/节律核心特征 + 26 维倒谱均值标准差组成。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 5 [Part I · 谢明睿]: 算子核验与双人盲标 (Left fig3 + Right 3 cards)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5, 5, 0,
        "算子质量把关：数值对齐、双人盲标与阈值旁路复验",
        "谢明睿",
        "在冻结开发组（5 人 402 句 + 20 句双人盲标）上客观披露算子精度与局限，不做选择性隐瞒",
    )
    place_image(s5, "fig3_praat_validation_and_3sr.png", 0.62, 1.66, 7.55, 4.92, framed=True)
    stack_three_cards(s5, 8.38, 1.66, 4.33, 4.92, [
        {
            "metric": "0.29%",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "Praat / librosa 数值高度对齐",
            "lines": [
                "MFCC 相对误差 3.94e-9；基频 F0 中位误差仅 0.292%，Jitter 稳态差 0.052 pp；仅 Shimmer 呈系统负偏，已从主面板剔除。",
            ],
        },
        {
            "metric": "κ=0.76",
            "head": "20 句双人独立盲标核验",
            "lines": [
                "双人清浊音标注一致性良好（κ = 0.762）。本管线 VAD 与 YIN 均呈“高精确（>98%）、低召回（46%–65%）”的保守特性。",
            ],
        },
        {
            "metric": "对称旁路",
            "head": "排除“门限截断掩盖疼痛”",
            "lines": [
                "放宽 YIN 阈值（微扰覆盖→97%）及自适应修复 VAD 句尾（531→418 ms、呼吸有效 1→1,947 句）后，纯冷水排序均无正增益，维持冻结主表。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 6 [Part II · 谢明睿]: 带宽消融与未见句本 5x5 双留出 (Left fig_bonus1)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6, 6, 1,
        "跨说话人与未见句本泛化：3.5 kHz 低通为何有效？",
        "谢明睿",
        "补齐句本重叠审计，通过 5×5 说话人×句本双重零重叠留出与训练量匹配对照检验文本记忆",
    )
    place_image(s6, "fig_bonus1_prompt_dual_holdout.png", 0.62, 1.66, 7.65, 4.92, framed=True)
    stack_three_cards(s6, 8.48, 1.66, 4.23, 4.92, [
        {
            "metric": "59.34%",
            "head": "线性基线优于浅网格树与纯 CNN",
            "lines": [
                "46 人队列上 M1 线性 SVM 较常数 +9.34 pp [5.88, 12.43]（普通准确率 57.65%），高于浅网格 RF（55.6%）、XGB（50.4%）与纯 CNN（55.6%）。",
            ],
        },
        {
            "metric": "+3.40 pp",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "增益源于 3.5 kHz 低通",
            "lines": [
                "双留出下低通显著提升 +3.40 pp [+0.43, +5.98]（8k 限带 +3.60 pp），而同限带纯降采样仅 +0.28 pp：高频声道细节损害跨人泛化。",
            ],
        },
        {
            "metric": "r=0.925",
            "head": "未见句本无显著退化",
            "lines": [
                "25 个测试单元说话人/句本零重叠下，BA 变化仅 −0.16~−1.07 pp（CI 全跨零），证实模型依赖全局声学统计而非特定文本。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 7 [Part II · 谢明睿]: PSTN 电话信道压力测试 (Left fig_bonus3)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(
        s7, 7, 1,
        "电话初筛压力测试：PSTN 窄带、G.711 量化与噪声退化",
        "谢明睿",
        "构建 ITU-T 300–3400 Hz 带通 → 8 kHz → G.711 8-bit μ-law → 20/10/5 dB 粉红噪 5 级退化链路",
    )
    place_image(s7, "fig_bonus3_telephone_stress_test.png", 0.62, 1.66, 7.65, 4.92, framed=True)
    stack_three_cards(s7, 8.48, 1.66, 4.23, 4.92, [
        {
            "metric": "99.5%",
            "metric_color": CRIMSON,
            "accent": CRIMSON,
            "head": "全带模型直测电话误报崩溃",
            "lines": [
                "冻结 16k_full 模型直接测电话音频时阈值彻底塌陷（FPR 99.5%，BA 49.64%）；预限带 8k_lp35 亦跌至 51.55%。",
            ],
        },
        {
            "metric": "300 Hz",
            "head": "瓶颈在下限截断而非 G.711",
            "lines": [
                "切除 0–300 Hz 引发 78.76 的 MFCC L2 巨幅漂移；而继续叠加 G.711 8-bit 非线性压扩几乎无损（漂移仅 +0.19）。",
            ],
        },
        {
            "metric": "41 → 19",
            "head": "强噪下算子退化与重训边界",
            "lines": [
                "5 dB 噪声下 YIN 中位浊音帧腰斩、能量 VAD 出现底噪假触发；同信道折内重训可稳在 53.6%–55.3%，明确录音室模型不可直连电话。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 8 [Part II · 谢明睿]: 个体、性别与音量偏置拆解 (Left error dashboard)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(
        s8, 8, 1,
        "错误分层剖析：个体差异、性别收敛与整句 RMS 陷阱",
        "谢明睿",
        "拆解 46 人预测误差来源，定位信号预处理中“看似去音量、实则编码信噪比”的反直觉机制",
    )
    place_image(s8, "fig_error_analysis_dashboard.png", 0.62, 1.66, 7.55, 4.92, framed=True)
    stack_three_cards(s8, 8.38, 1.66, 4.33, 4.92, [
        {
            "metric": "37%–77%",
            "head": "个体跨度高达 40 pp",
            "lines": [
                "多数错判并非单句偶然波动，而是整名说话人被系统性判偏，直接支撑训练侧采用按人等权岭分类器（PID Ridge）。",
            ],
        },
        {
            "metric": "3.83 pp",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "3.5 kHz 低通缩小男女差距",
            "lines": [
                "全带输入下男（63.2%）女（56.0%）相差 7.23 pp；经 3.5 kHz 低通抑制高频共振差异后，女性召回提升 9 pp，差距缩至 3.83 pp。",
            ],
        },
        {
            "metric": "r=−0.97",
            "head": "RMS 归一化陷阱与响度匹配实证",
            "lines": [
                "取消整句 x /= rms 后音量偏斜由 +45.0 骤降至 +9.1 pp；同人 |ΔRMS|≤1 dB 匹配后，未去响度模型全集跌 4–6 pp、纯冷水全回落随机（45.6%–51.1%）。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 9 [Part III · 王锦]: 预训练逐层探针与传统 DSP 独立净贡献
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(
        s9, 9, 2,
        "预训练浅层探针与固定对照：传统 DSP 特征还有独立价值吗？",
        "王锦",
        "冻结 Wav2Vec2 / WavLM 逐层探针（L0–L12）及严格控制变量下的分组融合净增益检验",
    )
    place_image(s9, "fusion_probe.png", 0.62, 1.66, 7.45, 2.38, framed=True)
    place_image(s9, "fusion_ci.png", 0.62, 4.18, 7.45, 2.40, framed=True)
    stack_three_cards(s9, 8.28, 1.66, 4.43, 4.92, [
        {
            "metric": "L0 / L1",
            "head": "浅层声学显著优于深层语义",
            "lines": [
                "三款预训练模型末层 BA（53.5%–57.8%）均低于传统 M1；折内自动选层 10/10 次全部落在进入深层语义前的 L0 或 L1。",
            ],
        },
        {
            "metric": "68.34%",
            "head": "按组缩放与五锚点防误读口径",
            "lines": [
                "按组归一 + PID Ridge 将混合全集 BA 推至 68.34%（对照五锚点：纯水温 93.5% / 全集 68.3% / 纯冷水 56.5% / 冷水排序 0.523 / 句序 0.711）。",
            ],
        },
        {
            "metric": "+1.45 pp",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "固定对照证实 DSP 净增益",
            "lines": [
                "固定 Wav2Vec2 L0、惩罚 λ=1 与分类器，仅开启 DSP37 组权重即提升 +1.45 pp [0.18, 2.77]，置信区间严格大于零。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 10 [Part III · 王锦]: 混合条件高分溯源与句序基准 (Left fusion_v6_conditions)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(
        s10, 10, 2,
        "高分溯源：混合条件下的 72%+ 能否直接归因于疼痛？",
        "王锦",
        "对齐数据集原作者（Dao et al., 2025）与微软团队（Li et al., 2026）同口径协议，拆解条件与时间混杂",
    )
    place_image(s10, "fusion_v6_conditions.png", 0.62, 1.66, 7.45, 4.92, framed=True)
    stack_three_cards(s10, 8.28, 1.66, 4.43, 4.92, [
        {
            "metric": "93.50%",
            "head": "实验条件与疼痛标签强共线",
            "lines": [
                "1,331 条高痛句中 98.35% 来自冰水箱；同口径文献（如微软 HEAR 2026：openSMILE 65.7%、7B 探针 74.1%）与我们（68.3%–72.4%）高度吻合。",
            ],
        },
        {
            "metric": "r=0.894",
            "metric_color": CRIMSON,
            "accent": CRIMSON,
            "head": "零标签复现高分与 46 组消融相关",
            "lines": [
                "零疼痛标签只训“冷暖”即得全集 BA 72.74%；46 组非退化消融中 Δfull_BA 与冷暖 AUC 相关 0.894、与纯冷水排序几乎正交（0.151，正向显著 0/57）。",
            ],
        },
        {
            "metric": "0.7111",
            "head": "同次冷水内的句序时间趋势基准",
            "lines": [
                "限定同次冷水（33 个 session、645 句），单凭录音先后句序 trial_order 排序 AUROC 即达 0.7111（浸冰水越久越痛的自然时间累积）。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 11 [Part III · 王锦]: Welch 功率谱与 7 路波形滤波边界 (Left fig_bonus2)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(
        s11, 11, 2,
        "物理频谱核验、波形滤波与跨人惩罚的干预边界",
        "王锦",
        "以双边干净判据（cold_auc↑ 且冷暖 AUC 不升）检验低频陷波、高通/谱减与 V3 跨人 S_B 惩罚",
    )
    place_image(s11, "fig_bonus2_filter_intervention_psd.png", 0.62, 1.66, 7.65, 4.92, framed=True)
    stack_three_cards(s11, 8.48, 1.66, 4.23, 4.92, [
        {
            "metric": "宽带耦合",
            "head": "与冷暖相关的低频成分非单峰",
            "lines": [
                "静音帧在 62.5 Hz 现条件相关峰（AUC 0.738），但 62.5 Hz 及谐波陷波几乎不降冷暖 AUC（0.682→0.679），属 0–500 Hz 宽带环境与冷应激耦合。",
            ],
        },
        {
            "metric": "双刃剑",
            "metric_color": CRIMSON,
            "accent": CRIMSON,
            "head": "高通误伤基频，STFT 谱减最稳",
            "lines": [
                "150/300 Hz 高通削去基频致 M1 跌 −6.3/−7.9 pp；单句 STFT 盲谱减将静音冷暖捷径压低 −3.41 pp，而纯冷水排序均 ≤ 0.506。",
            ],
        },
        {
            "metric": "60%–64%",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "S_B 惩罚与当前观测水平",
            "lines": [
                "V3 加入跨人 S_B 惩罚压低冷暖 AUC（0.802→0.787）并将冷水排序提至 0.577；综合多句聚合，当前体系在纯冷水观测水平约 60%–64%（非理论上限）。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 12 [Part IV · 王锦]: 中文受控实验设计 (3 clean columns)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(
        s12, 12, 3,
        "中文受控先导实验：从源头规避水箱底噪，统一 9 人口径",
        "王锦",
        "围绕跨语种/跨设备迁移与发声任务（持续元音 /a:/ vs 固定短句）自主采集，严格执行一人一档零泄露",
    )
    cols12 = [
        (
            "设计一 · 零泄露与顺序审计",
            "9 人 · 5A + 4B 先导队列",
            [
                "▪ 主分析纳入 9 名独立受试者（男 6 / 女 3，匿名编号 zh_s01–s09）",
                "▪ A 组 5 人（先常→后痛）、B 组 4 人（先痛→后常），order_AUC = 0.556",
                "▪ 透明披露小样本局限：每人权重 11.1 pp，3 名女性均在 A 组",
            ],
        ),
        (
            "设计二 · 无水泵与双发声任务",
            "持续元音 /a:/ + 固定短句",
            [
                "▪ 7 人指尖长尾夹、2 人静态冰水（NRS 4–8 分），个人手机室内安静录制",
                "▪ 每条件 3 声稳态 /a:/ + 3 句中性短句 = 12 段/人（主队列 108 段）",
                "▪ 音量防捷径审计 rms_AUROC 为 0.457（元音）/ 0.395（短句）",
            ],
        ),
        (
            "设计三 · 规范冻结与嵌套留一",
            "真冻结 M1 + 嵌套 LOSO + CI",
            [
                "▪ 按 external.py 真正冻结英文 M1（16k_full 与 8k_lp35 双闭环 .joblib）",
                "▪ 中文内部采用嵌套 LOSO（内折选 C 与阈值）+ 2,000 次按人簇 95% CI",
                "▪ zh_s02 完成 AB/BA 正反交叉复测，直接检验特征方向一致性",
            ],
        ),
    ]
    for i, (kicker, big, bullets) in enumerate(cols12):
        cx = 0.62 + i * 4.12
        add_box(s12, cx, 1.78, 3.86, 4.72, fill=WHITE, line=BLACK, line_pt=1.0, rounded=False)
        add_box(s12, cx, 1.78, 3.86, 0.08, fill=BLACK, line=None)
        paras = [
            {"t": kicker, "size": 12.0, "bold": True, "color": TEAL, "gap": 8},
            {"t": big, "size": 17.0, "bold": True, "color": BLACK, "gap": 16},
        ]
        for b in bullets:
            paras.append({"t": b, "size": 12.3, "color": BODY, "gap": 10, "line_spacing": 1.25})
        add_text(s12, cx + 0.24, 2.08, 3.38, 4.20, paras)

    # =========================================================================
    # SLIDE 13 [Part IV · 王锦]: 中文实验结果 (Left fig_zh + Right 3 cards)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(
        s13, 13, 3,
        "中文实验结果：跨语种直测信道偏置与生理偏移验证",
        "王锦",
        "如实报告跨设备跨语种零样本直测的阴性结果，并剖析声门生理偏移与会话均值校准边界",
    )
    place_image(s13, "fig_zh_controlled_eval.png", 0.62, 1.66, 7.75, 4.92, framed=True)
    stack_three_cards(s13, 8.58, 1.66, 4.13, 4.92, [
        {
            "metric": "44%–54%",
            "metric_color": CRIMSON,
            "accent": CRIMSON,
            "head": "真冻结英文 M1 直测全落随机",
            "lines": [
                "16k 直测 comb_37 元音/短句均为 50.0%（短句 FPR 88.9%）；换 8k_lp35 闭环仍仅 44.4%–53.7%，95% CI 宽泛跨过 50%。",
            ],
        },
        {
            "metric": "6–7/9 同向",
            "metric_color": TEAL,
            "accent": TEAL,
            "head": "生理偏移与 zh_s02 正反一致",
            "lines": [
                "6/9 人元音 HNR 下降（−0.94 dB）、Jitter 升高，7/9 人短句变慢；zh_s02 正反两次 F0/HNR/语速同向，唯独音量反向。",
            ],
        },
        {
            "metric": "54%–59%",
            "head": "嵌套 LOSO 与离线 CMS 边界",
            "lines": [
                "中文单句嵌套 LOSO 为 53.7%–59.3%（区间宽 20–30 pp）；离线 CMS 隐性利用 1:1 平衡结构违背单句约束，仅作先导参考。",
            ],
        },
    ])

    # =========================================================================
    # SLIDE 14 [Part IV · 王锦]: 总结 — 能说什么与不能说什么
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_chrome(
        s14, 14, 3,
        "总结：有充分证据的结论 vs 必须克制的工程边界",
        "王锦",
        "全套底层算子、防泄露测试（70/70 通过）与匿名汇总表均已开源入库，支持无受限数据下的一键复验",
    )
    # Left frame: What we CAN claim
    add_box(s14, 0.62, 1.72, 6.02, 4.82, fill=WHITE, line=BLACK, line_pt=1.3, rounded=False)
    add_box(s14, 0.62, 1.72, 6.02, 0.48, fill=BLACK, line=None)
    add_text(
        s14, 0.84, 1.78, 5.60, 0.36,
        [{"t": "✓  充分证据支持的四项核心结论", "size": 14.0, "bold": True, "color": WHITE, "gap": 0}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_text(
        s14, 0.86, 2.38, 5.54, 4.00,
        [
            {"t": "1. 底层算子可靠且具独立增益：6 大算子对齐 Praat/librosa；固定 L0 对照下 DSP37 带来 +1.45 pp [0.18, 2.77] 显著净增益。", "size": 12.5, "color": INK, "gap": 13, "line_spacing": 1.22},
            {"t": "2. 低通跨人跨句稳健：3.5 kHz 低通增益（双留出 +3.40 pp）远大于降采样（+0.28 pp），未见句本无退化（r = 0.925）。", "size": 12.5, "color": INK, "gap": 13, "line_spacing": 1.22},
            {"t": "3. 电话退化机理明确：300 Hz 下限截断（而非 G.711 量化）导致全带模型直测崩溃（FPR 99.5%）。", "size": 12.5, "color": INK, "gap": 13, "line_spacing": 1.22},
            {"t": "4. 建立教科书级反混杂框架：四层证伪 + 46 组消融（r = 0.894）+ 响度匹配 + V3 S_B 惩罚，锁定双边干净验收标准。", "size": 12.5, "color": INK, "gap": 0, "line_spacing": 1.22},
        ],
    )

    # Right frame: What we CANNOT claim
    add_box(s14, 6.88, 1.72, 5.83, 4.82, fill=SOFT_CARD, line=BLACK, line_pt=1.0, rounded=False)
    add_box(s14, 6.88, 1.72, 5.83, 0.48, fill=WHITE, line=BLACK, line_pt=1.0, rounded=False)
    add_text(
        s14, 7.10, 1.78, 5.40, 0.36,
        [{"t": "✕  必须克制的科学边界与下一阶段路径", "size": 14.0, "bold": True, "color": CRIMSON, "gap": 0}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_text(
        s14, 7.12, 2.38, 5.36, 4.00,
        [
            {"t": "1. 不把混合 72%+ 当纯疼痛识别：正式冻结 V7 冲高目标，当前特征体系在纯冷水观测水平约 60%–64%（受 20 人 MDE 限制，非理论上限）。", "size": 12.2, "color": BODY, "gap": 12, "line_spacing": 1.20},
            {"t": "2. 不以原型实现否定深度学习：GPU 神经原型存在掩码/训练协议缺陷，待独立干净队列修复重评；不宣称可直连医院电话初筛。", "size": 12.2, "color": BODY, "gap": 12, "line_spacing": 1.20},
            {"t": "3. 不夸大 9 人中文先导泛化：真冻结英文直测（16k/8k）均落随机，嵌套留一区间宽 20–30 pp，离线 CMS 不满足单句盲测。", "size": 12.2, "color": BODY, "gap": 12, "line_spacing": 1.20},
            {"t": "▪ 冲 70%+ 正道：冷/暖×痛/无痛 2×2 交叉 + 固定无痛校准句 + 多句聚合。", "size": 12.2, "bold": True, "color": BLACK, "gap": 0, "line_spacing": 1.20},
        ],
    )

    # =========================================================================
    # SLIDE 15: 致谢 / Q&A (Minimalist rounded divider frame like reference Slide 8/15)
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_ambient_background(s15, is_content=False)
    add_box(s15, 3.15, 2.15, 7.03, 3.15, fill=WHITE, line=BLACK, line_pt=1.2, rounded=True, radius=0.10)
    add_text(
        s15, 3.35, 2.62, 6.63, 2.25,
        [
            {"t": "Thank You", "size": 36, "bold": True, "color": BLACK, "gap": 10},
            {"t": "敬请各位老师批评指正", "size": 16, "bold": False, "color": BODY, "gap": 18},
            {"t": "谢明睿  24342075    ·    王锦  24342069", "size": 13.5, "bold": True, "color": BLACK, "gap": 0},
        ],
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    try:
        prs.save(str(OUT_PPTX))
        print(f"Saved minimalist 15-slide PPTX -> {OUT_PPTX}")
    except PermissionError:
        alt_out = OUT_PPTX.with_name("DSP大作业结题汇报_最新版.pptx")
        prs.save(str(alt_out))
        print(f"Target {OUT_PPTX.name} is open in PowerPoint/WPS; saved updated deck -> {alt_out}")


if __name__ == "__main__":
    build_deck()
