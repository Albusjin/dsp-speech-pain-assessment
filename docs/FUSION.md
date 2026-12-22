# 复现浅层语音表示与 DSP 融合

想复现 **68.40%**，请使用 [v1 笔记本](../notebooks/TAME_SSL_Fusion_Colab.ipynb)，在全队列表中找 `m5_auto_pid_ridge`。想检验手工特征是否提供额外信息，请使用 [v2 笔记本](../notebooks/TAME_SSL_Fusion_Opt_v2_Colab.ipynb)。v2 已完成。固定 L0 的按人等权岭分类器加入 DSP 后提升 1.45 个百分点。详见 [65 组排名](fusion_v2_metrics.csv) 与 [配对差值](fusion_v2_contrasts.csv)。第三轮新增低通与句内特征，需要原始录音，见 [v3 复现说明](FUSION_V3.md)。

## 输入与运行

### 只有代码时

按 [README 的合成测试命令](../README.md#复现分类器与融合实验) 验证流水线。Python 3.12 和 [CPU 依赖](../scripts/fusion_cpu/requirements.txt) 即可。安装到独立环境。两版合成测试均使用随机小维度特征，检查折隔离、求解、复算、写盘和续跑。合成成绩不代表真实表现。

### 有授权数据时

在自己的 Google Drive 建立以下目录。团队共享的是同一版只读输入，每人使用独立输出目录。只上传到允许存放受限数据的位置。

```text
MyDrive/TAME_SSL/
├── TAME_private_v1.zip
└── resume-layers-v100/features/formal/
    ├── m5_layers_L0_L12.npz
    └── m7_layers_L0_L12.npz
```

- 两版都只读压缩包内的 `manifest_tame.csv`、`dev_pids.txt`、`derived/tame_v1/16k_full/features.parquet`。若原包不在，可用只包含三份表的 `fusion-inputs-private-v1.zip`。两份 NPZ 分别来自 Wav2Vec2 和 WavLM，每份形状为 3542 × 13 × 1536，按语句存放 L0–L12 各层时间均值和标准差。
- 缓存必须使用原文件，勿解压后重新打包。SHA-256、冻结折表及参考分数在 [fusion_ref.json](../src/models/fusion_ref.json)。只有逐层回执或汇总表时无法还原特征。重新提取的 NPZ 可能因环境、浮点或封装差异产生不同哈希，应单独核验并另建实验版本。
- 在 Colab 打开仓库内对应笔记本，授权挂载 Drive 后运行所有单元格。默认 2 个 CPU 工作线程，资源紧张时设为 1。无需 GPU 或模型权重。先核验输入和运行合成测试，随后自动启动正式实验。若没有托管权限，使用下方本地命令。
- v1 写入 `fusion-colab-v100/formal/`，v2 写入 `fusion-opt-v200/formal/`。断线后用同一笔记本、同一环境重跑，程序会按摘要复用已完成的折任务。不要并发写入同一路径。配置不兼容时保留旧结果，换一个新的输出目录，不删除校验文件。

### 本地运行

在仓库根目录执行。将 `DATA` 指向三份输入表所在的根目录，`CACHE` 指向直接包含两份 NPZ 的目录。下面是 Bash 示例，正式运行前先按 README 完成合成验证。

```bash
DATA=/absolute/path/to/tame-frozen-v1
CACHE=/absolute/path/to/resume-layers-v100/features/formal
python -B -m src.models.fusion --preflight --data "$DATA" --cache "$CACHE" --output outputs/preflight-v1
python -B -m src.models.fusion --data "$DATA" --cache "$CACHE" --workers 2 --output outputs/run-v1
python -B -m src.models.fusion_opt --preflight --data "$DATA" --cache "$CACHE" --output outputs/preflight-v2
python -B -m src.models.fusion_opt --data "$DATA" --cache "$CACHE" --workers 2 --output outputs/run-v2
```

修改代码后分别执行 `python -B scripts/build_fusion_colab.py` 和 `python -B scripts/build_fusion_opt_colab.py`。新的独立笔记本位于 `outputs/releases/`。仓库内笔记本保留了本轮分发时的源码快照，换行和打包时间可能影响文件摘要。

## 方法与结果索引

**共同协议**　任务 ge4，种子 42，16 kHz 全带。排除 5 名开发受试者后，外层按人五折，训练侧三折内选择超参数及阈值。缺失值中位数、缺失指示与逐列标准化仅在拟合子集估计。每人总权重相等地合并混淆矩阵，BA 为两类召回率的均值。只在折外预测中筛选冷水子集，不重训、不调阈值。

### v1 的五种配置

`m5` 对应 Wav2Vec2，`m7` 对应 WavLM。每个编码器评估 L0、L1、L2 和按方法在训练折内自动选层的 auto。共 2 × 4 × 5 + 1 个方案，额外一项为纯 DSP 基线 M1。[代码入口](../src/models/fusion.py) 中的 `scores` 和 `tune` 分别完成打分与选参。

| 后缀 | 输入与分类器 |
| --- | --- |
| ssl | 单个预训练层的标准化向量，线性 SVM |
| concat | 两路逐列标准化后直接拼接，线性 SVM |
| group | 两组分别除以实际维数的平方根，DSP 再乘 λ，拼接后训练线性 SVM |
| late | 两个 SVM 独立选 C，用各自拟合子集的分数均值和标准差校准，再按 SSL 占比 0.25、0.5 或 0.75 混合 |
| pid_ridge | 与 group 共用输入方式，手写带截距、按人等权的岭分类器 |

SVM 的 C 和岭惩罚各取 0.1、1、10，λ 取 0.25、0.5、1、2、4。岭分类器以 ±1 编码标签，最小化加权平方残差加系数的 L2 惩罚，截距不受惩罚。每句权重与该人本次拟合的句数成反比，再归一到全体样本权重均值为 1。预测时无需身份信息。

**核对 v1**　正式回执为 Linux、Python 3.13.18、NumPy 2.2.6、SciPy 1.15.3、pandas 2.3.3、scikit-learn 1.7.2。M1 应复现 59.3353%，同轮 Wav2Vec2 自动选层的 SSL、group、pid_ridge 分别为 62.34%、67.19%、68.40%。PID Ridge 五折选层依次为 L1、L0、L0、L0、L0，岭惩罚均为 1，λ 均为 0.25。不要把这组事后观察写死为自动选层的输入。

### v2 的三个问题

1. **DSP 是否提供额外预测信息**　主比较为 `m5_L0_fixed_full` 减 `m5_L0_fixed_zero`。固定 L0、SSL 缩放、按人等权 Ridge、惩罚 1，只有 DSP 权重从 0 改为 0.25，阈值各自内层确定。另测 core、mfcc、no_period、no_rhythm。删除对应列和缺失指示时保留原组缩放分母。[特征定义](../src/models/fusion_opt.py) 中去周期性移除三项 F0 和 HNR，去节奏移除语音占比、停顿率和语速代理。
2. **分类器与权重各自的影响**　固定 L0，交叉比较 svm / ridge 与 row（按句）/ pid（按人），在 zero 与 full 两种条件下各做一次。各配置独立选正则化参数。例为 `m5_L0_ridge_pid_full`。
3. **精细搜索能否改善性能**　预先指定 `m5_auto_fine` 是否严格超过 70%。内层比较三层、13 个 DSP 权重（含 0）和 9 个岭惩罚。与 auto_zero 及旧网格 auto_legacy 成对比较。L0_adaptive 另在 L0 内选择面板。v2 用分块线性方程加速岭回归，已用[数值与外折隔离测试](../tests/test_fusion_opt.py)核对。

## 验收与分享

- 先核对 `receipt.json` 的 stage 为 formal、step 为 complete、exit_code 为 0，三类 overlaps 全为 0。全体 46 人、3,542 句，冷水子集 20 人、772 句。v2 若 check_legacy 为 false，先排查复现偏差。
- `summary.csv` 中 BA、FPR、FNR 为 0–1 比例。[仓库 v1 汇总](fusion_v1_metrics.csv) 转成百分数，[主要差值](fusion_v1_contrasts.csv) 以百分点计，方向是 model 减 reference。原始输出 `model_differences.csv` 含全部配对结果，v1、v2 每个队列分别为 820、2,080 对。
- 所有区间按人配对重采样 2,000 次，未做多重比较校正。多个方案可能选中相同配置。不要把 65 个结果视为 65 次独立验证。
- 仅分享脱敏回执及汇总图。私有压缩包、特征缓存、折表、逐句预测和部分任务文件留在受控目录。
