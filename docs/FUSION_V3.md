# 第三轮实验 · 句内变化、低通与情绪表示

在 TAME Pain 英文朗读数据上判断修订 NRS 是否达到 4。模型推理只需要一条语音。训练沿用前两轮的 46 人、3,542 句、五折说话人隔离和同一冻结折表，seed 42。对外层测试集只预测一次。受试者和实验条件用于评估，均不作为声学输入。

## 实测结果

本地 CPU 从冻结录音重提特征，Python 3.12.9、Torch 2.15.0+cpu、Transformers 4.57.3。与第二轮的固定 L0 纯表示和融合基线均复现到小数点后四位百分数。逐层探针的原始 NPZ 保留在 Drive，本次本地运行没有用到它。Colab 入口提供可选缓存对齐检查。

[20 组全队列与冷水结果](fusion_v3_metrics.csv) · [配对差值](fusion_v3_contrasts.csv) · [汇总图](figures/fusion_v3.png)

**预先选定的联合方案**得到 66.60% BA，相比 68.34% 的基线低 1.74 个百分点，按人配对 95% 区间 [−3.36, −0.18]。单加前后半句差值为 68.35%，用比值替换共振峰得到 68.39%，两者相对基线的区间均跨零。高分位数分支降至 66.77%。这套固定融合没有证实时间变化带来的收益。高分位数仅反映激活分布的上尾。

**情绪模型**单用三维分数为 57.18%，单用末层均值为 60.45%，末层均值加 DSP37 为 60.79%。把末层均值加在原基线上得到 67.28%，相对基线 −1.06 个百分点 [−2.41, 0.24]。本轮不支持用情绪模型替换 Wav2Vec2 L0。

**低通只用于神经分支**时，全队列 68.14%，与全带差 −0.20 个百分点 [−2.09, 1.59]。冷水从 56.51% 到 61.86%，差 +5.35 个百分点 [0.54, 9.90]。冷水误报率从 63.06% 降至 53.74%，漏报率从 23.91% 降至 22.55%。低通 L0 单独为 66.70%，加入原 DSP37 后全队列提高 1.44 个百分点 [0.19, 2.72]。冷水从 61.25% 到 61.86%，差 +0.60 个百分点 [−2.11, 3.44]。冷水改善主要见于改变神经网络输入频带。

**子集敏感性分析**沿用原折外预测，未重新训练。冷水低通融合相对全带融合，五折有四折提升，逐次去掉一人的预测后，BA 差仍在 +3.77 到 +7.07 个百分点之间。20 人中 14 人的个体内 AUC 提高，平均 AUC 从 0.523 到 0.564，差 +0.041 [0.010, 0.071]。20 人样本较少，且比较很多，仍需独立复验。全队列按自报分组的纯 L0 分差约从 2.89 变为 3.11 个百分点，未复现“低通后组间差距消失”。

**事后追加的同人差异训练**先在拟合折内减去各训练者的特征和标签均值，再拟合带正则项的岭分类器。预测端只用训练折总体中心。全带版本全队列 62.08%、冷水 54.83%，低通版本分别为 63.44%、59.75%，都低于各自原始方案。此比较与上述敏感性复算由 [fusion_paired.py](../src/models/fusion_paired.py) 完成，独立于原 20 组排名。可在笔记本最后运行 PAIR_CHECK。

## 这轮想验证什么

原来的 L0 缓存包含每句各通道的均值和标准差。它保留了离散程度，但时间顺序丢失。原来的手工特征已有基频斜率、停顿率等时间线索。逐帧编码本身有上下文，不能由池化公式推出倒放原录音后的特征完全相同。

这轮固定使用第二轮的按人等权岭分类器，惩罚系数为 1。各块独立用训练折中位数插补，附加训练折缺失指示并标准化，再除以实际列数的平方根。不同块分别乘以下表中的系数。各方案只用内层三折预测定阈值，使用相同的外层样本做比较。分类器按块计算加权中心化后的 Gram 矩阵，与拼接后拟合原版 PID Ridge 等价。[数值与隔离测试](../tests/test_fusion_v3.py)覆盖全部 20 个方案。

| 组别 | 做法 | 用途 |
| --- | --- | --- |
| ssl / baseline | 冻结 Wav2Vec2 L0 均值和标准差 1,536 维，权重 1。baseline 加 DSP37，权重 0.25 | 核验 v2 的 66.89% 和 68.34% |
| replace_formants / relative | 句内 F2/F1、F3/F1、F3/F2 的 log₂ 比值。前者替换 3 个共振峰中位数，后者额外加入，权重 0.125 | 比值对共同乘数不敏感。三项线性相关，不能据此断言消除了个体差异 |
| contour / dsp_plus | 用仓库手写分帧与 Hamming 窗，25 ms 帧、10 ms 帧移。对能量 dB、低高频能量比 dB、归一化谱熵计算后半减前半、P90−P50、P90−P10、相邻绝对差 P90，共 12 维，权重 0.125。dsp_plus 再加上比值 | 保留停顿，测量变化、峰值和转折 |
| delta / peak / dynamic | 在 L0 上分通道计算后半均值减前半均值、P90 减全句均值，各 768 维，权重各 0.25。dynamic 两者都加 | 奇数帧分半时跳过中间帧。高分位数无紧张程度标签 |
| joint / joint_no_dsp | joint 合并 baseline、动态 L0、共振峰比值和 DSP 轨迹。joint_no_dsp 保留 L0 及动态 L0 | 主比较 joint 减 baseline。另检查加入动态 L0 后手工特征的贡献 |
| lowpass_ssl / lowpass / dual_band | 调用 A 的 3.5 kHz 通带、4 kHz 阻带 FIR，采样率仍为 16 kHz。分别用低通 L0、低通 L0 加原 DSP37、双路 L0 各乘 1/√2 加原 DSP37 | 训练和测试同步处理，DSP37 来自原全带。此对照仅改变 SSL 分支，不能代表真实电话 |
| adv_only / emotion / emotion_dsp | 冻结情绪模型的三维输出、末层 1,024 维均值、末层均值加 DSP37 | 检查情绪表示是否能替代通用表示 |
| add_adv / add_emotion / joint_emotion | 在 baseline 上分别加入三维输出（0.125）或末层均值（0.5），以及在 joint 上加入末层均值（0.5） | 检查情绪信息的增量 |

完整系数见 [fusion_v3.py](../src/models/fusion_v3.py)。[Wav2Vec2 Base](https://huggingface.co/facebook/wav2vec2-base) 仅在语音上预训练。情绪模型为 [audEERING 的 MSP-Podcast 微调模型](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)，使用其官方权重与回归头结构，按唤醒度、支配感、效价顺序读取输出。模型卡标注 CC BY-NC-SA 4.0，仅供研究。本项目不分发权重。

## 复现

打开 [v3 Colab](../notebooks/TAME_SSL_Fusion_v3_Colab.ipynb)，选择 T4 后全部运行。输入为原 Drive 中的 `MyDrive/TAME_SSL/TAME_private_v1.zip`，必须含全部正式录音。程序逐句校验 PCM，复用 `weights/m5` 和 `resume-layers-v100/features/formal/m5_layers_L0_L12.npz`。如有原缓存，先核实文件摘要和样本顺序，再要求重提 L0 与缓存最大绝对误差小于 0.001，基线使用原缓存。缺少缓存时直接重建。首次下载缺少的权重到独立目录，校验版本和 SHA-256 后才加载。默认完整模式输出在 `fusion-v300/formal/`，关闭 EMOTION 后仅跑 14 组，输出在 `fusion-v300/core/`。

本地先使用项目 Python 3.12 和基础依赖做合成检查。正式运行另需可加载权重的 PyTorch、Transformers 4.57.3、Hugging Face Hub 0.36.0、Tokenizers 0.22.1 和 safetensors。准备 [固定版本文件](../src/models/fusion_frames.py) 所列的 `weights/m5/` 与 `weights/emotion/`，本地 CLI 不联网。

```bash
python -B -m src.models.fusion_v3 --smoke --output outputs/v3-smoke
python -B -m src.models.fusion_v3 --bundle outputs/releases/TAME_private_v1.zip --weights outputs/fusion-v3/weights --chunks outputs/fusion-v3/chunks --output outputs/fusion-v3/formal --threads 4
python -B scripts/fusion_v3_plot.py outputs/fusion-v3/formal
python -B scripts/build_fusion_v3_colab.py
```

- 主目标为 joint 全队列 BA 严格超过 70%。判定时同时报告原基线和所有探索性排名。受试者内混淆矩阵先按该人总句数归一，再对人等权聚合，最后计算两类召回率均值。
- 冷水子集固定为同一人在冷水条件下两档都有记录的 20 人 772 句，沿用全队列折外分数和阈值。额外的 within_speaker.csv 只在同一人内部比较高低分语句的排序，平分计半，再对人等权取均值。该 AUC 仅作解释，不能替代 BA 或用于宣布达标。
- 配对差值区间按人重采样 2,000 次，无多重比较校正。多轮复用同一个队列，最高值具有选择偏差。自报性别仅做汇总诊断，Male 和 Man 合并，少于 10 人的分组不单列，全体评估仍包含所有人。
- 检查 receipt.json 中的退出码、阶段、人数、折表版本、基线偏差和配对数。每个队列 20 组共 190 对，14 组共 91 对。逐句预测、分块缓存及表格原件留在私有目录。分享汇总表、汇总图和脱敏回执即可。
