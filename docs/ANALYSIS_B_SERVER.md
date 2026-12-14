# 成员 B 服务器包 analysis-b-1.3.0

解压后进入包根目录。服务器登录、安装、运行和回执传回由使用者手动安排。建议将输出目录置于受限位置。命令中的 `$DATA_ROOT` 指向已经对账的只读输入，`$B_OUT` 指向独立的受限运行目录。每次选择尚不存在的输出子目录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install 'xgboost>=2' 'shap>=0.45'
export DATA_ROOT=/path/to/validated-inputs
export B_OUT=/path/to/private-runs
```

GPU 环境使用与服务器驱动、设备架构匹配的 PyTorch CUDA 构建。先按服务器现有规范安装 PyTorch，再用下列命令实测。入口会检查前向、反向、长度掩码和 checkpoint 重载，同时运行无真实数据的 M0。CPU 可把 `--device cuda` 换成 `--device cpu` 复验同一合成入口。

```bash
python -B scripts/analysis_b_server.py smoke --device cuda --output "$B_OUT/b-gpu-smoke" --seed 42
```

## TAME 正式 CPU

本轮主面板为 `core_11` 与 `comb_37`。两者均保留 `alpha_ratio_db` 并移除 `jitter_local`、`shimmer_local`。`--perturbation-sensitivity` 使用相同样本和外折另跑 `m1_comb_39`，用于估计加入微扰列的差值。模型 M2、LOSO、M4 和后续解释以主面板为准。

从解压后的包根目录执行校验。摘要对应 A 交付的原始 Parquet 和索引，不需要重新保存表格。将此前冻结的 `dev_pids.txt` 放在受限输入目录。

```bash
B_BUNDLE="$PWD"
(cd "$DATA_ROOT/derived/tame_v1" && sha256sum -c "$B_BUNDLE/docs/tame_b394f4c.sha256") &&
python -B scripts/analysis_b_server.py cpu \
  --manifest "$DATA_ROOT/manifest_tame.csv" --features "$DATA_ROOT/derived/tame_v1" \
  --dev-pids "$DATA_ROOT/dev_pids.txt" --input-version tame-frozen-v1 \
  --tasks nrs ge4 three --core core_11 --perturbation-sensitivity --output "$B_OUT/b-cpu" --seed 42
```

## TAME 正式 CUDA

正式 CNN 可直接读取 A 的 `16k_full/log_mel_by_pid` 目录。同一变体目录应保留 A 从 `db0f844` 起输出的 `features.parquet` 和 `log_mel_index.json`。B 核对原始 Parquet 的 SHA-256、索引全量样本覆盖、提取器版本和配置摘要，再核对训练实际使用的 PID 压缩包的 SHA-256 和字节数，以及数组的 PID、样本、浮点类型和真实帧数。回执只包含合计和摘要。若使用集中式缓存，可改传 `--logmel 路径 --logmel-index 路径`，索引提供 `sample_id,pid,variant_id,frames,extractor_version,config_hash`。`--reference` 传入同数据版本、同任务和同折表的 M1 折外预测，供服务器本地做成对复算。核心面板须与 CPU 运行一致。校验 `analysis-b-1.2.0` 合成 CUDA 回执已通过。正式 CUDA 使用 `1.3.0` 和真实输入。

```bash
python -B scripts/analysis_b_server.py cnn \
  --manifest "$DATA_ROOT/manifest_tame.csv" --features "$DATA_ROOT/derived/tame_v1" \
  --dev-pids "$DATA_ROOT/dev_pids.txt" --input-version tame-frozen-v1 \
  --folds-root "$B_OUT/b-cpu/cpu" --reference "$B_OUT/b-cpu/cpu/predictions.csv" \
  --logmel-by-pid "$DATA_ROOT/derived/tame_v1/16k_full/log_mel_by_pid" \
  --device cuda --tasks ge4 nrs --core core_11 --output "$B_OUT/b-cnn" --seed 42
```

运行后传回该输出目录的 `receipt.json`。回执包含包摘要、配置摘要、输入版本、依赖和设备能力、退出码、预期和实际完成折数、PID/PCM/录音来源重叠数、重载检查、独立复算的聚合指标及差值、聚合产物摘要。失败回执含失败阶段、错误类型和本地日志名。服务器本地日志、逐条预测、折表、模型、原始录音、凭据和实际输入路径留在受限目录。

```bash
python -B scripts/analysis_b_server.py verify --receipt /path/to/receipt.json
```
