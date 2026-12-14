# 成员 B 分析运行说明

在仓库根目录使用 Python 3.12。Windows 可先执行 `$env:PYTHONUTF8 = '1'`，以 UTF-8 读取含中文注释的依赖文件。

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -B -m unittest discover -s tests -v
.venv/Scripts/python.exe -B -m src.models.run demo --output outputs/demo-b --seed 42
.venv/Scripts/python.exe -B -m src.models.run recompute --predictions outputs/demo-b/run/predictions.csv --output outputs/demo-b-recompute --seed 42
```

每条运行命令使用新输出目录。合成生成器会写出版本化清单、分区特征表和五名开发 PID。每项任务输出队列漏斗、队列清单、外层和内层分配、类别支持和 PID、PCM、录音来源重叠审计。折表中的 `inner_fold=-1` 指该 PID 在相应 `outer_fold` 中外测。每次外折训练使用剩余三组，内层每次验证其中一组。`run.json` 记录输入摘要、折表版本、种子、特征列和提取器版本。

## 与 A 并行开发时的输入约定

B 的入口兼容 A 在 `feat/dsp-core` 提交 `2e4fe17` 冻结的 Day 1–3 契约和 B 的合成格式。代码接受 A 的 `prompt_id`、`pain_score` 与 `self_zh`，分别解析为录音 UTTID、修订分与中文数据集。相对输入路径以配置了的 `DATA_ROOT` 为根，也可传绝对路径。A 的真实脱敏样例到位后，按正式数据版本重新核对评分来源和算子质量。

| 用途 | B 当前消费的字段 |
| --- | --- |
| 唯一连接 | `manifest.sample_id` 全局唯一。特征表按 `sample_id,variant_id` 唯一，并核对双方的 `pid,dataset`。 |
| 标签与评分批 | `pain_score_raw,pain_score_revised,rating_source,rating_source_id,rating_block_id,hand,condition`。TAME 修订 0→1。中文分析读实报原分，0 作为有效标签。缺失以空值保留。 |
| 录音与质控 | `task_type,uttid,sr,duration_sec,quality_ok,action_label,foreground_disturbance`；另需 `audio_cutout,no_assigned_sentence,rating_copied,no_pain_rating,audible_breath,speech_error,external_disturbance`。用 `uttid` 或 A 的 `prompt_id` 屏蔽 99999。从 A 的 `noise_relation/exclusion_reason` 判定前景干扰。A 的 TAME 质控等级 3、4 或空值会被筛除。 |
| 同源检查 | `pcm_hash,recording_id`。同一源的各变体共用清单样本 ID；跨 PID 的同 PCM 或同源录音会在拟合前报错。 |
| 提取版本与有效性 | `variant_id,analysis_sr,extractor_version,config_hash,feature_status,speech_frames`。`feature_status` 使用 `ok`、`silence` 或提取失败状态。 |
| 声学面板 | 模型列与单位集中在 [panels.py](../src/models/panels.py)。`core_12` 和 `comb_38` 省去 `alpha_ratio_db`；`core_13` 和 `comb_39` 保留该列，MFCC 均为 26 个静态统计量。 |

任务 `nrs` 使用 TAME 修订分，`ge4` 在 4 处分档，`three` 在 4 和 7 处分档。`legacy_ge1` 与 `legacy_four` 读取原分，在 1 或 1、4、7 处分档。中文三种主任务直接读原分。

```powershell
.venv/Scripts/python.exe -B -m src.models.run run --manifest manifest.csv --features features.parquet --dev-pids dev_pids.txt --input-version A实际版本 --output outputs/b-formal
```

`dev_pids.txt` 由双方在正式运行前冻结，写入五个不同的 PID。每人每条样本的评估权重为其入评样本数的倒数。差值统一为后列模型减参考模型，MAE 的负差值表示下降。成对区间使用同一批 PID 重采样 2,000 次，报告类别缺失后仍可复算的抽样次数。

## CPU 模型与受试者内统计

在 `run` 命令上加 `--model-set cpu-xgb --loso` 运行 M0–M2 及 M1 留一人复核。安装 `xgboost>=2` 后可运行 XGBoost，加 `--tree-shap` 还需 `shap>=0.45`。如只使用基础 CPU 依赖，选 `--model-set cpu` 运行 M0、M1 与随机森林。选择 `--core core_12` 时使用 12/38 维版本。加 `--folds-root` 可复用已有任务目录下的 `folds.csv`，入口会重新审计。使用 `--tasks nrs ge4 three` 指定任务列表。

M1 使用折内中位数插补、缺失指示和标准化。SVR 使用 ε=0.5 的平方 ε 不敏感损失。M2 随机森林使用 300 树。XGBoost 用内层验证集早停，按所选深度的三个内层最优轮数的中位数重训。二分类决策阈值在合并的内折验证分数上按人等权优化 balanced accuracy。TreeSHAP 背景每折从训练参与者每人最多抽两条，按人取平均绝对贡献，另报物理特征簇汇总。

```powershell
.venv/Scripts/python.exe -B -m src.analysis.within_subject --manifest outputs/demo-b/inputs/manifest.csv --features outputs/demo-b/inputs/features.parquet --dev-pids outputs/demo-b/inputs/dev_pids.txt --output outputs/b-stats --exploratory alpha_ratio_db f0_st_iqr --seed 42
```

统计以评分批中位数为起点。冷暖比较将每手差值等权合成为每个受试者一个差，使用精确符号检验、Holm 校正和按人百分位区间。评分斜率以评分批为单位，控制条件、手别、组间分数，报告同条件有分数变化的支持人数。随机截距模型不稳定时回退按人聚类的固定效应模型。探索性条件效应用 BH-FDR。`--dev-pids` 额外输出去除开发受试者后的复核。

## 扩展实验与图表

用 `python -B -m src.models.synthetic --extended --output outputs/extended-b --seed 42` 生成扩展样例。A1–A3 入口为 `python -B -m src.models.ablations a1|a2|a3`，需要与主流程相同的三个输入路径、`--input-version`、`--folds-root`、`--output` 和 `--task`。A1 读取三种变体，按共同样本重用折分配。A2 读取 `calibration_role,trial_order`，选择两条来源、评分批和波形独立的锚点，退出锚点录音及其共享评分批。校准差值使用半音、分贝、Hz 或原单位，局部微扰用百分点差。A3 只在训练侧按 `audible_breath` 过滤 R1，R2 增加两项自动提取量。各策略共享外测集，可重算有呼吸和无呼吸切片。

M3/M4 入口为 `python -B -m src.models.logmel`。使用相同输入和折表，另传 `--logmel` 与 `--logmel-index`。合成样例可用 `--demo --only-fold 0 --max-epochs 2` 检查单折训练、掩码和重载。指定 `--reference` 后，M1、M3、M4 以同样本、同折版本成对比较。正式运行使用默认 30 轮上限及训练侧早停规则，参见服务器交接文档。

中文外测先执行 `python -B -m src.models.external freeze`，用英文训练队列将面板、预处理、模型和阈值冻结。再执行 `python -B -m src.models.external score --frozen 路径 --prompt 固定短句ID`，两步都传清单、特征、输入版本和输出路径。冻结阶段另传五名开发 PID。中文固定短句需要 `prompt_id`，持续元音需要独立零分基线和 `trial_order`。低分覆盖不足时，敏感度及缺类别支持的主指标记为 NA。

用 `python -B -m src.viz.analysis_report --output 新输出目录 --scope 'Synthetic validation'` 接收一个或多个结果目录参数。可传 `--stats`、`--predictions`、`--a1`、`--a2`、`--a3`、`--external` 和 `--tree-shap`。生成 PDF、SVG、PNG 和 600 dpi TIFF。

## 本轮验收

- 合成主流程使用 `synthetic-b-v1`、种子 42、五名开发 PID、25 名评估 PID，每模型每任务 300 条折外预测。外层五折、内层三折、LOSO 和四折/三折回退已运行。M0、M1、M2 指标与成对差值均可从预测表独立复算。
- 合成统计使用 30 人、180 个评分批、360 句。共享评分句已折叠为评分批，三个主终点以 2,000 次 PID 重采样复算，并运行排除开发 PID 的敏感性分析。
- A1/A3 的扩展样例使用 25 人、400 句，A2 排除 100 条校准批语句后使用 25 人、300 句。M3/M4 使用合成 Log-Mel，验证了真实帧长度、外测覆盖和 checkpoint 重载。
- 中文合成外测涉及 8 人、64 条固定短句，全部为低分。输出低分误警率、特异度和持续元音重测，敏感度为 NA。合成运行用于核验代码和计数。
- 真实主实验等待 A 的带版本清单、特征分区、评分来源、PCM/录音 ID、五名开发 PID 和算子核验。A1 等真实三路变体及算子对照，A2 等独立锚点及共享评分批标记，A3 等人工呼吸审计标记与自动代理量。M3/M4 等真实 Log-Mel 和服务器回执。中文正式外测等固定短句、独立零分基线与元音重测交付，并在英文真实模型冻结后执行。

### 联调与复算记录

A 的 `2e4fe17` 解析器从 12 名合成受试者的 WAV 和元数据生成 156 行原始清单。B 用临时合成特征仿照 A 的三路目录读取后，排除 48 条口述评分、12 条无评分、25 条质控记录，保留 71 条，和 A 的主队列计数一致。指定 5 名开发受试者后，7 名评估受试者有 41 条折外预测。这个检查覆盖实际解析器字段和评分来源链接，真实声学特征的数值验收仍等待 A 交付。

在 `synthetic-b-v1` 的主流程上，M0 常数与时长模型的 MAE 分别为 2.1667 和 1.8773。M1 39 维组合模型 MAE 为 0.3118、二分类 balanced accuracy 为 0.9867、三分类 macro-F1 为 0.8849。其三分类中档召回约为 60%，低档约为 99%，高档为 100%。分真值误差表也显示高低分存在不同方向的回归误差。合成特征和合成 Log-Mel 的生成规则含分数相关信号，以上数值适合检查指标、混淆矩阵和误差诊断是否对应，真实效应和性能需独立估计。

根目录命令 `python -B -m src.models.run recompute` 可复算 `metrics.csv`、`model_differences.csv`、`secondary_metrics.csv` 和 `errors_by_true_level.csv`。后两张表含未加权主指标、评分档或分值覆盖与误差，以及具备支持时的辅助指标。合成图标题标明来源，实际报告应改用已验收的数据版本。

服务器包运行命令及回执验收项见 [服务器交接](ANALYSIS_B_SERVER.md)。

## A 的第二轮交付 fa34935

A 已发布批量提取器。B 读取变体目录中的 `features.parquet`，核对文件内 `variant_id`，同目录的 NPZ 和审计 JSON 供各自的入口读取。分区也可直接作为单变体输入。对于 `no_voiced_frames`、`insufficient_cycles_lt10` 和 `clipped_gt_0.1pct`，有有效语音帧的样本保留，并在训练折内处理缺失的特征。全零、无语音和提取失败单独筛除。

使用 `python -B scripts/make_ab_fixture.py --output outputs/a-fixture --seed 42` 生成 12 名合成受试者。随后在 A 的 `fa34935` 检出目录运行 `src.dataset.tame_pain_loader` 和 `src.dsp_core.batch_extract`，将前者的清单与后者的三路目录传给 B 的 `run`。M3/M4 另传 `--logmel-by-pid`，路径为该次提取的 `16k_full/log_mel_by_pid`。完整训练和回执命令见 [服务器交接](ANALYSIS_B_SERVER.md)。

合成 WAV 联调从 180 条清单记录排除 60 条口述评分。三种变体各有 120 条特征。固定五名开发受试者后，评估队列为 7 人、70 句。M0–M2、LOSO 和 A1/A3 使用全部 70 条，A2 退出锚点及共享评分批后保留 42 条。受试者内统计覆盖 12 人、60 个评分批。纯正弦混合波形的语音占比没有冷暖差异，支持零差和不可估计区间的检查。

### fa34935 联调的问题记录

1. 缺 WAV 时，解析器为该行设置 `sr=0、quality_ok=False`，清单校验随即报错。用一条缺源录音的合成元数据可复现。请 A 明确缺文件的留痕语义，允许输出失败行和汇总原因。
2. 16 kHz 全零信号走 `8k_lp35`，A 输出 `all_zero_or_constant`，但 `analysis_sr=16000`。请 A 明确失败行的分析采样率和原采样率语义。B 对具备可用特征的行执行目标采样率检查。
3. 按 PID 的 NPZ 目前由 B 用 Parquet 核对样本与帧数。同长度的旧谱图仍可能错配。请 A 从提取器同时写出样本索引、特征提取版本、配置摘要和 NPZ 校验值，以便独立核对同批产物。

真实 TAME 清单、三路特征、同批 Log-Mel、正式开发 PID 和中文外测数据仍待交付。可取得真实输入时先运行服务器包的 CPU 阶段生成队列和折表，再以 CUDA 回执验收 M3/M4。

## A 的修复交付 db0f844

本地基于该提交复跑 A 的 18 项测试，并用合成数据核对四项修复。缺 WAV 的记录留痕，未知评分来源退出主队列，16 kHz 静音输入的 8 kHz 变体失败行填 8000。新索引和 120 条合成特征、12 个 PID 缓存的摘要和帧数均相符。

B 直接读取 A 的原生 Log-Mel 时默认要求 `log_mel_index.json`，校验原始 Parquet 的 SHA-256、全量样本和版本，训练所用 PID 缓存逐个验 SHA-256。用旧合成缓存重放历史试验时可显式传 `--allow-unindexed-logmel`，正式运行包的入口要求索引。当前包版本为 1.2.0。

A 上报的真实主队列为 51 人、3,944 条。B 的正式评估人数和样本数须根据同批真实产物、五名冻结开发受试者和特征有效性重新计算。

## dev_5 核验后的短句主面板

阶段 3 依照方案风险 2，基于 A 的 `b394f4c` 交接固定使用 `core_11` 与 `comb_37`。从 `core_13` 去掉 `jitter_local` 和 `shimmer_local`，保留 `alpha_ratio_db`。自然短句上两项微扰与 Praat 的句级中位绝对差分别为 1.896 和 7.070 个百分点。稳定元音精度仍要用相同片段和周期门槛补验。需要评估微扰在模型中的贡献时，按相同数据、折表、训练规则运行 `m1_comb_39` 敏感性对照。M1、M2、LOSO、A1–A3、M4 和英文冻结模型的主结果使用同一特征白名单。

A 报告 YIN 在 22,588 个共同浊音帧上的中位相对误差为 0.292%，毛误差为 0.717%。由混淆计数复算，相对 Praat 的浊音召回为 36.50%，漏检为 63.50%，F1 为 0.535。该比较使用 Praat 参考，人工 VAD 端点和浊音门槛还需独立核验。保留 F0 特征并报告按受试者、疼痛档和变体的有效覆盖率。F3 的频率误差按共同有效参考帧解释，三路对照需同时报告检出率。

已用对应的 1.2.0 包核验用户返回的 CUDA 合成冒烟回执。PyTorch 2.9.1+cu128，CUDA 12.8，计算能力 12.0，前向、反向、掩码不变性和单折两项 checkpoint 重载通过，PID、PCM 和录音来源重叠均为零。回执 SHA-256 为 `bf7481308fef9d596d97af2df831c56d742713c04f48b592aeed85d930fdeba5`。正式数据运行包升级为 1.3.0，按 [服务器运行说明](ANALYSIS_B_SERVER.md) 核对 A 提供的三路文件摘要后手动运行。
