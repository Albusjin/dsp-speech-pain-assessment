# 第七轮 · 复现与实验记录

## 运行范围

分支 `feat/analysis-models`，基于 `2d5b71f`。本地 CPU，Python 3.12、PyTorch 2.15.0+cpu、Transformers 4.57.3、Praat-Parselmouth 0.4.7。复用第 3 轮冻结 L0 全带缓存及权重、第 5 轮全带频谱、第 6 轮对照折外结果。保留第 6 轮私有回执。使用 `outputs/releases/TAME_private_v1.zip`，录音版本 `571c44fb28c2c0c6fce08c1f0c601cfa89e6deb033ba6da17c9e1f7e12b83304`，折表 `86c68347ddd6793c4d029cd343c267c52505d59bb401657f9ffda54f66959ca6`。输入由 [fusion_frames](../src/models/fusion_frames.py) 核验。仅在授权环境复现。无录音时可运行合成测试，使用公开汇总表可重画图。

## 处理和分支定义

- 原始单声道 16 kHz。hp80、hp150、hp300 各以六阶 Butterworth 高通做零相位双向滤波。phone 用六阶原型带通 300–3400 Hz，同样双向。截止点是设计参数，过渡带有衰减。未模拟编解码、回声或丢包。
- suppress 使用 Hann 窗、40 ms 窗、10 ms 步长 STFT，逐频率估计句内功率第 15 百分位 N。对复谱乘以 max(0.08, 1 − 2N / (P + 10⁻¹⁶)) 后逆变换。弱语音也会参与噪声底估计。
- 在 hp80 上分帧，40 ms 窗、10 ms 帧移。能量不超过句内第 95 百分位的 1% 为低能量。其余帧中，延迟 40–228 样点的最大归一化自相关 ≥0.55 判为周期帧，其余为非周期帧。voiced 将周期帧标记按帧中心线性插值，乘回原波形。保留持续时间及停顿位置，门控过渡也会改变谱。三类标签均未由人工确认。
- 同一处理后波形以 float32 同时送入两条路径。Wav2Vec2-base 固定到 0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8，按单句标准化，取进入首个 Transformer 层前的 L0 各通道均值和总体标准差，1,536 维。手工频谱完全复用[第五轮](FUSION_V5.md)的六组 2,432 维。按句将六种处理组成无补齐的批，不跨句计算统计。
- 每种处理各有 ssl、弱正则 weak（λ=0.1）、六个单频谱分支、六路学习权重 dsp、七路学习权重 stack、七路等权 equal 和条件差异惩罚 guard。除 weak 外均为 λ=1。各组独立建模前按训练折插补和标准化，再除以实际维数平方根。学习权重沿用第五轮约束。guard 另惩罚内折折外分数在每名双条件低分者的冷暖均值之差的平方，按人取平均，系数 1。训练时条件仅用于这个约束和独立探针，推理只用当前波形。
- voice 前缀另指 hp80 上的帧谱和发声参数。quiet、aperiodic、periodic 分别统计三类帧的平均对数谱。与按能量排序取最低四分之一的 hp80_quiet 有别。phonation 包括 Praat 音高（70–400 Hz，换算相对 100 Hz 的半音）、HNR、周期帧倒谱突出度代理量、Praat 有声时刻前三阶 Burg 共振峰的中位数和四分位距，另加局部 Jitter 与 Shimmer。突出度用对数功率实倒谱平方的 dB 峰值减同位置线性趋势，仅在 40–228 样点内拟合。该代理与标准平滑 CPP 不可直接互换。stable 排除两项微扰，joint 融合 hp80 L0、phonation 和 periodic。声学代理不能替代生理测量。
- 主报告 BA、普通准确率、误报率、漏报率均为百分数，差值为百分点。AUROC 为 0–1。按人汇总分子分母后算 BA。bootstrap 2,000 次，种子 42，每次按人有放回抽样，模型间配对，固定折外结果，百分位 95% 区间。冷水人内 AUROC 先逐人算，再平均。全集人内 AUROC 混有条件差异。独立条件探针固定 λ，不调阈值，只评价低分人内 AUROC。

## 执行顺序

新运行使用独立副本和空的 `outputs/fusion-v7/`，保留旧档。按前轮指南准备 `outputs/fusion-v3/weights/m5`、`outputs/fusion-v3/chunks`、`outputs/fusion-v5/spectra` 和 `outputs/fusion-v6/{predictions.csv,receipt.json}`。以下为 PowerShell，四个分片可顺序执行，也可并行分别执行编号 0–3。已有分块重入时校验摘要、版本、顺序、维数及有限性。回执记录源文件字节哈希，需保留换行格式。

```powershell
$py7 = '.\.venv\Scripts\python.exe'
$encode = "import sys,runpy; sys.path.insert(0,'outputs/ssl-deps'); runpy.run_module('src.models.fusion_v7_audio',run_name='__main__')"
& $py7 -B -c $encode --pilot
foreach ($i in 0..3) {
    & $py7 -B -c $encode --total 4 --shard $i
}
& $py7 -B -m src.models.fusion_v7_voice
& $py7 -B -m src.models.fusion_v7
& $py7 -B -m src.models.fusion_v7_checks
& $py7 -B -m scripts.export_fusion_v7
& $py7 -B -m scripts.export_fusion_v7_checks
& $py7 -B -m scripts.fusion_v7_plot
& $py7 -B -m unittest discover -s tests -v
```

已具备所有预测时从两个 export 命令开始。离线网页另需 Markdown 3.8.2，可选安装至本项目 `outputs/report-deps` 后执行下列命令。第七轮存档为 `outputs/fusion-v7/FUSION_REPORT.html`，现行脚本将更新后的报告输出至 `outputs/fusion-v8/FUSION_REPORT.html`。

```powershell
& $py7 -B -c "import sys,runpy; sys.path.insert(0,'outputs/report-deps'); runpy.run_module('scripts.fusion_report_html',run_name='__main__')"
```

[运行前计划](FUSION_V7_PLAN.md) · [补充分析](FUSION_V7_CHECKS.md) · [音频处理](../src/models/fusion_v7_audio.py) · [发声特征](../src/models/fusion_v7_voice.py) · [嵌套评估](../src/models/fusion_v7.py) · [固定模型及探针](../src/models/fusion_v7_checks.py) · [测试](../tests/test_fusion_v7.py)
