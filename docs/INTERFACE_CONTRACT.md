# 模块接口契约与数据规范（Day 1–3 冻结版）

为确保双人并行开发互不阻塞并杜绝数据泄露，全项目以 **`manifest.csv`**（数据层 → DSP 与队列筛选层）与按 `variant_id` 分区的 **`features.parquet`**（DSP 层 → 统计与建模层）作为唯一数据契约。

---

## 一、`manifest.csv` 字段规范（全量留痕）

`manifest.csv` 收录全部原始录音（含无评分、口述报分句 `UTTID=99999` 与质控未通过行），评分列允许合法缺失（`None` / 空值 / `NA`）。

### 1. 基础与实验结构列
| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `sample_id` | `str` | 全局唯一样本标识（如 `tame_fixture01.LC.1.102`、`zh_s01_warm_01`） |
| `dataset` | `str` | 数据来源标识（`tame_pain` / `self_zh`） |
| `pid` | `str` | 带库前缀的受试者唯一 ID（如 `tame_fixture01` / `zh_s01`） |
| `wav_path` | `str` | 相对 `DATA_ROOT` 的规范路径（使用 `/` 分隔） |
| `sr` | `int` | WAV 头文件采样率（Hz，必须 $> 0$） |
| `duration_sec` | `float` | WAV 真实时长（秒，有限正数） |
| `language` | `str` | 语种标识（`en` / `zh`） |
| `condition_raw` | `str` | 原始实验条件（TAME 为 `LC`/`LW`/`RC`/`RW`） |
| `condition` | `str` | 规范实验条件（`cold`/`warm`/`calibration`/`room_noise`） |
| `hand` | `str` | 刺激手别（`L`/`R`/`NA`） |
| `session_id` | `str` | 会话编号（TAME 为 `pid_condition_raw`） |
| `trial_order` | `int` | 会话内顺序序号 |
| `utt_num` | `int` | 条件内句序号（TAME `UTTNUM`） |
| `prompt_id` | `str` | 句本 ID（TAME `UTTID`，其中 `99999` 为口述报分句） |
| `task_type` | `str` | 任务类型：`sentence` / `vowel_a` / `rating_utterance` / `room_noise` |
| `rep` | `int` | 同任务重复次数（TAME 默认 `1`） |
| `recording_id` | `str` | 原始录音文件主干名 |
| `pcm_hash` | `str` | 原始 PCM 字节流 SHA-1 哈希（用于跨折防重复审计） |

### 2. 评分追溯、标签与质控标记列
| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `pain_score_raw` | `float \| None` | 原始登记分（TAME `PAIN LEVEL`，允许 `0` 或缺失） |
| `pain_score` | `float \| None` | 主分析目标分（TAME `REVISED PAIN` `1–10`；中文 `0–10`；缺失为 `None`） |
| `pain_binary_ge4` | `int \| None` | 主二分类标签：`int(pain_score >= 4)`（低分 `1–3` vs 中高分 `4–10`） |
| `pain_class_3` | `int \| None` | 主三分类标签：`0`（低 `0–3`）、`1`（中 `4–6`）、`2`（高 `7–10`） |
| `pain_binary_any` | `int \| None` | 中文零分扩展二分类：`int(pain_score_raw >= 1)`（TAME 主分析置空） |
| `pain_class_4` | `int \| None` | 中文零分扩展四分类：`0` / `1–3` / `4–6` / `7–10`（TAME 主分析置空） |
| `rating_block_id` | `str` | 同 `pid × condition_raw` 内由口述报分句界定的评分批 ID |
| `rating_source_id` | `str` | 对应 `UTTID=99999` 报分句的 `sample_id`（无法确认归属记 `unknown`） |
| `rating_source` | `str` | 评分来源类型：`direct_block` / `copied` / `self_rating_utterance` / `missing` / `unknown` |
| `action_label` | `int \| None` | TAME 人工质量等级（`0–4`，缺失置空） |
| `quality_ok` | `bool` | **仅表示物理可读**：WAV 可正常解码、时长有限正数且非全零/常数波形 |
| `exclusion_reason` | `str` | 透明队列筛选原因（空字符串表示进入 Primary Cohort） |
| `calibration_role` | `str` | 校准角色标记（`none` / `warm_zero_candidate` / `zh_calibration`） |

### 3. TAME 七项独立布尔标注与协变量列
- 七项布尔标记（预聚合去重后左联，严禁行膨胀）：`external_disturbance`, `speech_error`, `audio_cutout`, `audible_breath`, `rating_copied`, `no_assigned_sentence`, `no_pain_rating`
- 协变量：`gender_reported`, `age_years`, `condition_completed`, `noise_relation`, `device_id`

> **防泄露红线**：`task_type == 'rating_utterance'`（即 `UTTID=99999`）必须 100% 从声学统计推断与预测建模队列中剔除。

---

## 二、`features.parquet` 字段规范（按 `variant_id` 分区）

按变体分目录落盘（如 `derived/tame_v1/16k_full/features.parquet`、`16k_lp35`、`8k_lp35`）。单文件内 `sample_id` 唯一，跨变体复合主键为 `(sample_id, variant_id)`。

### 1. 溯源与有效度审计列
`sample_id, pid, dataset, variant_id, analysis_sr, extractor_version, config_hash, valid_frames, speech_frames, voiced_frames, valid_cycles, valid_cycle_pairs, voiced_ms, formant_valid_ratio, rms_dbfs, clip_ratio, feature_status`

### 2. 主特征集（39 维 = `core_13` + `mfcc_26`，默认 `include_deltas: false`）
- **13 维高可解释声学核心小面板（`core_13`）**：
  - 声源与基频（6 维）：`f0_st_median`（半音中位数 $12\log_2(F_0)$）、`f0_st_iqr`、`f0_st_slope`（半音/秒）、`jitter_local`（比例值）、`shimmer_local`（比例值）、`hnr_db`（dB）
  - 声道与谱倾斜（4 维）：`f1_median`, `f2_median`, `f3_median`（Hz）、`alpha_ratio_db`（$[1000,3500]\text{ Hz}$ 与 $[50,1000]\text{ Hz}$ 未预加重功率比，dB）
  - 节律与停顿（3 维）：`speech_ratio`、`pause_rate_hz`（内部 $\ge 150\text{ ms}$ 停顿次数 / 首末语音跨度秒数）、`speaking_rate_proxy`
- **26 维静态倒谱面板（`mfcc_26`）**：`mfcc_1_mean ... mfcc_13_mean`、`mfcc_1_std ... mfcc_13_std`（排除 $C_0$）
- **兼容核验扩展列**：`f0_mean/std`, `f1..f3_mean/std`, `pause_count`, `pause_mean_ms`, `pause_max_ms`, `spectral_centroid_mean`, `spectral_rolloff_mean`；呼吸消融 `R2` 专用列 `aperiodic_high_entropy_ratio`, `breath_to_voiced_gap_ms` 单独分组。

---

## 三、自采中文安全对照采集协议（温和体感对照默认版）

1. **样本规模**：招募目标 16 名成年健康志愿者（交付下限 $\ge 12$ 名完成双条件有效配对），定位为可行性与重测精度试点。
2. **默认安全刺激**：经指导教师确认校内知情同意与录音流程后执行。采用外观重量一致的中性温感（约 $32\,^\circ\text{C}$）与微凉温感（约 $28\,^\circ\text{C}$）密封水袋轻贴非优势手，单组接触 $\le 20\text{ s}$，组间休息 $\ge 60\text{ s}$，按 `AB/BA` 顺序平衡；任何不适立即终止。
3. **每人 16 条语料**：
   - `2 s` 房间底噪（`room_noise`）；
   - 独立无痛校准组 4 条（2 组 × [平稳元音 `/a:/` 4 秒 + 固定短句*“今天下午我把书放在桌上”*]），确认即时 NRS = 0；
   - 双条件比较组 12 条（2 条件 × 3 组 × 2 任务），每组录完静默书面填写整数 NRS `0–10`（严禁口头报分）。
4. **硬质控**：关闭 AGC/降噪/美化；麦距 `15–20 cm` 偏轴 $30^\circ$；单声道 `16-bit PCM WAV`（优先 `16000 Hz`）；目标峰值 `-12 ~ -3 dBFS`，削波 $>0.1\%$ 或相对底噪 $\text{SNR} < 20\text{ dB}$ 补录一次。
