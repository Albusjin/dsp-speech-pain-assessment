# A 端 DSP 重设计交接说明

本页可独立阅读。现有 DSP37 及原特征表保持不动，新增面板允许分别启用。新版参数先在开发组核验，正式跨人评价由 B 侧负责。以下为第九轮后的探索记录，未变更参考模型。

## 复核结论 · 为什么七路加组后的 11 行 BA 相同

原七路和 10 个逐组追加模型的全集 BA 都是 72.560186007%。[逐折诊断](dsp_ablation_weights.csv)覆盖 10 组 × 5 折。每次内折分数矩阵均有 8 列，新增列标准差最小约 0.0256。额外列有实际输入。凸融合学到的新增权重中，23 次恰为 0，另 27 次不超过 4.42 × 10⁻¹⁷。原七路权重也重新优化，连续分数与原七路的最大绝对差约 8.08 × 10⁻⁶，阈值最大绝对差约 3.26 × 10⁻⁶。10 组各 3,542 句判决均未改变，各项报告差值在保留精度下为零。这只说明此种组合没有带来额外收益，不能推断特征对单独 M1 无用。

复跑两个入口后，四张汇总 CSV 与两份本地逐句预测均与原归档逐字节一致。[合成测试](../tests/test_dsp_ablation.py)还将明确有预测信息的第八路送入相同拟合路径，检查五折权重均大于 0.9 且判决发生变化。该合成数据只用于检查连线。

[原方案](DSP_ABLATION_PLAN.md) · [48 组成绩](dsp_ablation_metrics.csv) · [45 组差值](dsp_ablation_contrasts.csv) · [追加方案](DSP_ABLATION_FOLLOWUP.md) · [追加成绩](dsp_followup_metrics.csv) · [12 组差值](dsp_followup_contrasts.csv)

## 给 A 的任务

1. 在独立输出中复现低能量帧低频谱 quiet_low（16 维）、高低能量低频差谱 contrast_low（16 维）、低能量中频谱 quiet_mid（64 维）。低频谱用作条件敏感对照，后两种优先做鲁棒性复验。各分支一次只加一组。全频 256 维已包含低频和中频，避免无意重复加权。
2. 旧版优先保留 MFCC 和基频。原 37 维内，整组移除 MFCC 后全集 BA 下降 5.88 个百分点，移除基频下降 2.75 个百分点。单独去掉第 9 到 13 阶 MFCC 均值，全集 BA 下降 5.31 个百分点，冷水 BA 上升 3.59 个百分点，后者区间跨零。各组存在信息重叠，移除差值不宜相加。暂不依据点估计永久删列。
3. 逐级统计有效帧、过能量门限的帧、同时满足高熵和低周期性的帧、通过最短持续时间的片段、存在邻近浊音的片段。在 3,542 句正式队列内，aperiodic_high_entropy_ratio 仅 1 句非零，breath_to_voiced_gap_ms 仅 1 句非缺失。请用开发组人工复听和合成样例核验判据，先区分没有候选片段、没有合格浊音和算子失败。切勿按正式标签调阈值。jitter_local 和 shimmer_local 各缺 956 句，建议先核查同段连续周期覆盖。
4. 新表建议以 sample_id 和 variant_id 为键，固定 16k_full 后每句一行。面板内从 0 连续编号，记录 extractor_version、配置摘要、有效帧数和失败原因。单句独立计算，失败保留行，数值列记缺失。质控字段供审计，不能作为新声学列输入。受限文件只在授权环境内交接。

## 直接试用

在安装 NumPy、SciPy 的环境中，从仓库根目录执行 `python scripts/dsp_reference_a.py` 可运行内置合成测试。将下例存为相邻的 Python 文件，传入 16 kHz 单声道 16 位 PCM WAV。代码只依赖波形，不用标签、说话人身份或预训练模型。

```python
import numpy as np
from scipy.io import wavfile
from dsp_reference_a import extract

sr, pcm = wavfile.read("example.wav")
assert sr == 16000 and pcm.dtype == np.int16 and pcm.ndim == 1
panels = extract(pcm.astype("float32") / 32768, sr)
columns = {f"{name}_{i:03d}": value
           for name in ("quiet_low", "contrast_low", "quiet_mid")
           for i, value in enumerate(panels[name])}
```

输入高通滤波、RMS 归一化、补末帧、能量排序、Hamming 窗和合并频带顺序详见代码。低能量为句内能量最低的四分之一，可能包含轻声和呼吸。0 至 500 Hz 是高通后保留的频点索引范围，不代表该范围都未经衰减。频谱值是归一化信号的相对对数功率，无物理声压标定。参考程序在原始 3,542 句上重提六组面板，逐元素对照第七轮缓存，最大绝对误差均为 0。建议独立实现先与参考程序比较，跨环境可先检查绝对误差是否小于 0.00002 dB。超过时核查窗、尾帧、数据类型和排序。

## 读表

- dsp_ablation_metrics.csv、dsp_ablation_contrasts.csv 对应先确定分组的 48 个模型和 45 组配对比较。dsp_followup_metrics.csv、dsp_followup_contrasts.csv 为读完前组结果后追加的 12 组比较和两个参考。分组方案见 DSP_ABLATION_PLAN.md 与 DSP_ABLATION_FOLLOWUP.md。
- metrics 每个模型一行。full_BA、accuracy、cold_BA 分别为按人等权全集平衡准确率、按句全集普通准确率和按人等权冷水平衡准确率，单位为百分数。cold_auc 为冷水同人中高分相对低分的平均排序 AUROC。condition_auc 用预测疼痛分数区分同人低分时的冷暖条件，以冷水为正类，越接近 0.5 表示分数对条件区分越弱。
- contrasts 每行按 included 减 excluded。三项准确率差值单位为百分点，AUROC 用原始差值。后缀 _lo 和 _hi 为配对 95% 区间两端。组间相关、训练折内重调阈值与分支重加权都可能影响差值。七路删组和从单独 L0 开始加组回答不同问题。
- seven 表示从高通七路逐路去掉的贡献，ssl 是冻结 Wav2Vec2 L0。l0_add 为单独 L0 增加一个手工分支。joint 同时去掉低能量谱和差谱。subset 只在指定分支去掉一部分频带或统计量。seven_add 把 A 的原波形特征单组追加到高通七路。m1、m1_add、detail 和 prototype 均以原版 DSP37 线性 SVM 为参考。quiet_pool 将低频 16 带每 4 个对数值求均值。
- 46 人 3,542 句，低分 2,211 句、中高分 1,331 句。冷水双档 20 人 772 句，其中低分 262 句、中高分 510 句。低分冷暖 20 人 1,133 句，只匹配低分档。固定 5 外折、3 内折和种子 42。SVM 在训练内折选 C 和阈值，七路沿用分支 PID Ridge 与内折非负加权。统计固定折外预测，按人配对重采样 2,000 次。未校正多重比较。均为同一队列的探索，不能据此确认因果或临床表现。

## 交给 B 侧复核

授权项目副本需有原始冻结包、第七轮分块及原版折外预测。[分组消融脚本](../scripts/dsp_ablation.py)和[追加脚本](../scripts/dsp_ablation_followup.py)复用[高通七路](FUSION_V7_PLAN.md)的四个分片回执、36 个缓存块、hp150.csv 与 hp150.json 及原 M1 预测。数据包、特征和逐句输出不随仓库发布。在项目根目录分别运行 `python -B -m scripts.dsp_ablation` 和 `python -B -m scripts.dsp_ablation_followup`，已有输出时使用 --out 指定新的空目录。两个程序均先核对原版及七路参考按句的预测、得分和分折。只有汇总 CSV 可以放入交接包，原音、逐句输出和本地目录不外发。
