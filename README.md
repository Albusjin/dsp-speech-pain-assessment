# 临床语音疼痛评估（DSP 大作业）

基于 **TAME Pain** 公开语音疼痛库与**自采中文对照语音**，完成从传统数字信号处理（预加重、分帧加窗、端点检测、基频与微扰、LPC 共振峰、MFCC）到统计显著性检验、防受试者泄露机器学习与深度学习对照的完整研究。

[验收结果](docs/VALIDATION_RESULTS.md) · [分析流程](docs/ANALYSIS_B.md) · [服务器运行](docs/ANALYSIS_B_SERVER.md)

## 1. 目录结构

- `configs/`：全局采样率、分帧、VAD、特征与标签映射配置（`default.yaml`）
- `data/sample/`：仅放极少量脱敏样例（原始数据不入 Git，统一通过环境变量 `DATA_ROOT` 指定本地/外部数据目录）
- `docs/`：接口契约与采集规范（`INTERFACE_CONTRACT.md`）
- `src/dataset/`：公开库与自采数据解析，输出标准 `manifest.csv`
- `src/dsp_core/`：DSP 预处理与声学特征提取核心算子
- `src/analysis/`：统计检验、效应量分析与跨库规律对比
- `src/models/`：按受试者分组交叉验证（GroupKFold / LOSO）、传统 ML 与轻量深度学习训练
- `src/viz/`：DSP 过程图、统计箱线图、混淆矩阵与模型对比图
- `src/utils/`：配置读取与随机种子工具
- `tests/`：基于合成信号验证 DSP 算子与数据划分的单元测试

## 2. 两人分工方案

| 成员 | 核心模块 | 负责内容 | 交付物 |
| :--- | :--- | :--- | :--- |
| **成员 A** | `src/dataset/`、`src/dsp_core/`、`tests/` | TAME Pain 解析、自采语音收集与清洗、手写 DSP 核心算子与单元校验、DSP 原理过程可视化 | `manifest.csv`、`features.parquet`、DSP 过程图 |
| **成员 B** | `src/analysis/`、`src/models/`、`src/viz/` | 声学特征统计显著性检验、防泄露交叉验证、传统 ML 基线、GPU 深度学习与消融实验、统计与评估图 | 统计检验结果表、ML/DL 模型对比与特征贡献图 |
| **共同** | 报告与答辩 | 联合分析公开库（英文）与自采数据（中文）的跨语言规律一致性、撰写报告与制作答辩 PPT | 大作业最终报告与答辩 PPT |

## 3. 三周推进里程碑

1. **第 1 周（数据入库 + DSP 与基线闭环）**
   - 成员 A：准备 TAME Pain 只读数据目录；完成 `tame_pain_loader` 生成全量 `manifest.csv`；补齐 VAD、F0、Jitter/Shimmer、HNR、LPC 共振峰与 MFCC 算子并全量抽取特征导出 `features.parquet`。
   - 成员 B：基于接口契约编写统计检验框架与 `GroupKFold`/`LOSO` ML 基线脚本；跑通第一版纯 DSP 特征分类/回归基线。
   - 共同：利用周末采集自采中文对照数据。
2. **第 2 周（自采融合 + 深度学习与消融）**
   - 成员 A：清洗自采数据并合入 `manifest.csv` 与 `features.parquet`，用合成信号及 `parselmouth` 交叉核验 DSP 算子精度，绘制 DSP 处理流程原理图。
   - 成员 B：跑完 16 kHz vs 8 kHz 消融、Mel 谱图深度学习对照、DSP+深度表征融合模型，以及中英文跨库规律检验。
3. **第 3 周（收口出图 + 报告 + 答辩）**
   - 统一度量与图表配色，补齐误差分析（如呼吸段/噪声对疼痛预测的影响），定稿大作业报告与答辩 PPT 并完成一次试讲。

## 4. 协作与开发规范

- **Git 分支约定**：`main` 为稳定主分支（不直接向 `main` 提交未测试代码）；成员 A 使用 `feat/dsp-core` 分支，成员 B 使用 `feat/analysis-models` 分支，接口通过测试后合并回 `main`。
- **大文件隔离**：严禁把音频（`.wav`）、特征表（`.parquet`）或模型权重（`.pt`）提交到 Git。
- **数据路径约定**：公开库与自采原始音频统一存放在仓库外的只读数据目录（通过 `DATA_ROOT` 解析相对路径）；个人实验日志与中间产物写入各自工作子目录，避免相互覆盖。
- **环境与运行**：创建独立的 Python 3.12 虚拟环境，运行 `pip install -r requirements.txt`；日常执行脚本优先使用 `python -B` 避免生成缓存。
