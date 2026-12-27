"""Build the two-page handoff using public CSVs and Windows YaHei fonts."""
import csv
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUT = Path("output/pdf")
OUT.mkdir(parents=True, exist_ok=True)
for key, file in [("R", "msyh"), ("B", "msyhbd")]:
    pdfmetrics.registerFont(TTFont(key, f"C:/Windows/Fonts/{file}.ttc", subfontIndex=0))
W, H = A4
NAVY, INK, MUTED = "#14364A", "#203E50", "#496575"
TEAL, RUST, PALE, LINE = "#006F69", "#A3401E", "#E8F5F2", "#D6E2E6"
c = Canvas(str(OUT/"DSP_A_handoff.pdf"), pagesize=A4, pageCompression=1)
c.setTitle("给 A 的 DSP 重设计实验简报")
c.setAuthor("TAME | B")
X, R = 35, W-35


def text(x, y, s, size=10.4, color=INK, bold=False, right=False):
    font = "B" if bold else "R"
    width = pdfmetrics.stringWidth(s, font, size)
    assert x-width >= 18 if right else x+width <= W-20, (s, width)
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x, H-y, s)


def box(x, top, width, height, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-top-height, width, height, stroke=0, fill=1)


def line(y, x=X, end=R, color=LINE, thick=.6):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(thick)
    c.line(x, H-y, end, H-y)


def header(page, title, subtitle):
    text(X, 36, "TAME    /    数字信号处理    +    语音疼痛等级识别", 9, TEAL, True)
    text(R, 36, f"B  给  A     /     0{page}    ·    02", 9, MUTED, True, True)
    line(48)
    text(X, 82, title, 22, NAVY, True)
    text(X, 105, subtitle, 10.4, MUTED)
    line(797)
    text(X, 816, "DSP 重设计实验简报     /     第九轮后探索性分析     /     TAME 英文朗读", 8.6, MUTED)
    text(R, 816, f"{page}   /   2", 9, TEAL, True, True)


def section(y, num, name):
    text(X, y, num, 12, TEAL, True)
    text(X+29, y, name, 13.2, NAVY, True)


def note(top, title, lines, tint=PALE, accent=TEAL):
    box(X, top, R-X, 39+len(lines)*16, tint)
    box(X, top, 3, 39+len(lines)*16, accent)
    text(X+12, top+20, title, 11, accent, True)
    for i, s in enumerate(lines):
        text(X+12, top+39+16*i, s, 9.8)


def table(y, headings, cols, rows, step=23, marks=()):
    box(X, y, R-X, step, NAVY)
    for i, label in enumerate(headings):
        text(cols[i], y+step*.68, label, 9.3, "#FFFFFF", True, i>0)
    for j, row in enumerate(rows):
        top = y+(j+1)*step
        if j in marks or j%2:
            box(X, top, R-X, step, PALE if j in marks else "#F3F6F8")
        for i, item in enumerate(row):
            text(cols[i], top+step*.68, item, 9.7, TEAL if j in marks else INK, j in marks, i>0)
    line(y+(len(rows)+1)*step)


def rows(name):
    with Path("docs", name+".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


m = {r["model"]: r for r in rows("dsp_followup_metrics")}
d = {(r["family"], r["feature"]): r for r in rows("dsp_ablation_contrasts")+rows("dsp_followup_contrasts")}
header(1, "哪组声音特征最能提高分类准确率？",
       "在 A 的原版 DSP37 上，一次只增加一组特征。保持线性 SVM 和按说话人隔离的评估流程一致。")
note(124, "最值得先复现的是低能量帧的 0 至 500 Hz 频谱",
     ["仅加 16 维，全集平衡准确率（BA）从 59.34% 升至 71.94%，普通准确率从 57.65% 升至 71.17%。",
      "低分时的冷暖区分也明显增强。建议把这组特征作为混杂对照，另测差谱和中频谱。"])
section(226, "01", "新特征在原版分类器上表现如何")
items = [("m1", "原版 DSP37"), ("quiet_low", "低能量低频谱   +16"),
         ("quiet_all", "低能量全频谱   +256"), ("quiet_pool", "低频分组均值   +4"),
         ("quiet_mid", "低能量中频谱   +64"), ("contrast_low", "高低能量差谱   +16"),
         ("active_low", "高能量低频谱   +16")]
table(242, ["特征方案", "全集 BA", "普通准确率", "冷水 BA", "冷水人内 AUC", "低分冷暖 AUC"],
      [X+8, 212, 290, 355, 451, R-8],
      [[label]+[f"{float(m[key][f]):.2f}%" for f in ("full_BA", "accuracy", "cold_BA")]+
       [f"{float(m[key][f]):.4f}" for f in ("cold_auc", "condition_auc")] for key, label in items],
      step=22.5, marks=(1,))
text(X, 442, "低频为 0 至 500 Hz，中频为 1,500 至 3,500 Hz。每行单独追加，结果不能相加。", 9.4, MUTED)
text(X, 458, "冷水人内 AUC 衡量同一人的高低分排序。低分冷暖 AUC 越高，预测分数越容易区分水温条件。", 9.4, MUTED)
section(490, "02", "从原版 DSP37 移除哪些特征，损失最大")
text(X, 511, "点为保留该组带来的全集 BA 差值，线为按人配对的 95% 区间。右列给出普通准确率变化，单位均为百分点。", 9.1, MUTED)
x0 = 210
for value in (-2, 0, 2, 4, 6, 8, 10):
    x = x0+value*15
    box(x, 539, .8, 123, "#75919B" if not value else LINE)
    text(x-3, 532, str(value), 8.1, MUTED)
text(465, 532, "BA 及区间", 8.8, MUTED, True, True)
text(R-7, 532, "普通准确率", 8.8, MUTED, True, True)
for j, (k, title) in enumerate([("mfcc","MFCC 全部 26 维"), ("mfcc_mean","MFCC 均值 13 维"),
                              ("f0","基频 3 维"), ("rhythm","节律 3 维"),
                              ("formants","共振峰 3 维"), ("hnr","谐噪比 HNR")]):
    row = d["m1", k]
    a, b, e, acc = (float(row[f]) for f in ("full_BA", "full_BA_lo", "full_BA_hi", "accuracy"))
    y = 550+j*20.5
    color = TEAL if b>0 else MUTED
    text(X+3, y+3, title, 9.6)
    line(y, x0+b*15, x0+e*15, color, 1.7)
    c.setFillColor(HexColor(color))
    c.circle(x0+a*15, H-y, 3, fill=1, stroke=0)
    text(465, y+3, f"{a:+.2f}  [{b:.2f}, {e:.2f}]", 9, color, True, True)
    text(R-7, y+3, f"{acc:+.2f}", 9.5, INK, False, True)
text(X, 684, "MFCC 全组包含均值与标准差。单独去掉第 9 至 13 阶均值，全集 BA 下降 5.31 个百分点，冷水 BA 反升 3.59。", 9.05, MUTED)
note(706, "如何判断这次提升",
     ["低频 16 维带来 +12.61 个百分点 BA，95% 区间 [+9.05, +16.36]。冷水人内 AUC 变化 +0.0440，",
      "区间 [-0.0266, +0.1173] 跨零。尚不能确认模型更会判断同一个人的疼痛变化。"], "#FFF3E9", RUST)
c.showPage()
header(2, "给 A 的实现与验收建议",
       "保留原 DSP37，另建可独立开关的频谱面板。每条录音只用本句信息，和 B 侧按 sample_id 一对一回联。")
section(141, "01", "先把三个候选面板拆开输出")
table(157, ["建议列名前缀", "维数", "取值方法", "用途"],
      [X+8, 204, 430, R-8],
      [["quiet_low", "16", "低能量帧的前 16 带均值", "混杂对照"],
       ["contrast_low", "16", "高能量均值减低能量均值，取前 16 带", "优先复验"],
       ["quiet_mid", "64", "低能量均值的第 48 至 111 带", "优先复验"]], 25, (1, 2))
text(X, 278, "差谱的冷水人内 AUC 为 0.5557，相对原版变化 +0.0526 [-0.0029, +0.1086]。中频谱的低分冷暖 AUC", 9.5)
text(X, 294, "降至 0.6168，变化 -0.0653 [-0.1584, +0.0180]。两处区间都跨零，仍需新数据复验。", 9.5)
section(330, "02", "与缓存对齐的提取参数")
for j, (tag, body) in enumerate([
    ("波形", "单声道 16 kHz，16 位 PCM 除以 32768。六阶 Butterworth 高通 150 Hz，双向零相位滤波。"),
    ("分帧", "去直流、整句 RMS 归一化。40 ms 窗、10 ms 帧移，末帧不足补零，少于 10 帧标记失败。"),
    ("筛帧", "按加窗前各帧均方能量稳定排序。帧数除以 4 向下取整，最低和最高各取这么多帧。"),
    ("频谱", "Hamming 窗，1,024 点 FFT。取前 512 个功率值，相邻两点求均值，得到 256 个频带。"),
    ("统计", "每帧每带计算 10 log10(max(P, 1e-9))，再分组按帧求均值。频带从 0 起编号，每带 31.25 Hz。"),
    ("对照", "另存全频 256 维、高能量低频 16 维、低能量前 16 带每 4 带均值。输入和输出示例见参考代码。")]):
    y = 357+j*24
    text(X+1, y, tag, 10, TEAL, True)
    text(X+38, y, body, 9.55)
section(513, "03", "交付前核查")
for j, s in enumerate([
    "保留旧表和旧列。新表记录采样率、版本、特征列顺序及失败原因。失败值写缺失，不以 0 代替。",
    "全队列仅 1 句的非周期高熵比例大于 0，呼吸至浊音间隔仅 1 句有效。请在开发组核查候选段和门限。",
    "周期、振幅微扰各有 956 句缺失。先核查有效周期数与连续浊音段，再决定是否扩展这两项。",
    "建议用定频正弦、幅度变化、非整帧尾部和全零信号做测试。B 侧对六组参考值已逐句核对 3,542 句。"]):
    text(X, 537+j*19, str(j+1).zfill(2), 8.6, TEAL, True)
    text(X+22, 537+j*19, s, 9.55)
note(619, "七路模型里的复核结果",
     ["去掉低能量谱后，全集 BA 从 72.56% 降至 69.29%。只在该分支去掉 0 至 500 Hz，降至 68.81%。",
      "原版特征逐组追加到七路时，分类结果均未改变。建议先检验新的频谱表示，再考虑增加同类统计量。"])
text(X, 720, "评估范围", 10, NAVY, True)
text(X, 739, "TAME 修订 NRS 1 至 3 对 4 至 10。46 人 3,542 句，冷水双档 20 人 772 句，低分冷暖 20 人 1,133 句。", 9.15, MUTED)
text(X, 755, "按人五外三内折，种子 42，阈值仅在内折确定。BA 按人等权，普通准确率按句计数。AUC 指人内平均 AUROC。", 9.15, MUTED)
text(X, 771, "固定折外预测按人配对重采样 2,000 次。45 组探索对照及 12 组事后追加比较，未校正多重比较，未独立外测。", 9.15, MUTED)
c.showPage()
c.save()
