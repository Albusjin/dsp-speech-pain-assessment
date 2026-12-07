# 模块接口契约与数据规范

为确保两人并行开发互不阻塞，全项目以 **`manifest.csv`**（数据层 → DSP 层）与 **`features.parquet`**（DSP 层 → 分析与建模层）作为唯一数据契约。

---

## 一、`manifest.csv` 字段规范

每行对应一条独立语音切片（或单条录音），所有字段均为必填，不得包含空值（`NaN` / 空字符串）：

| 字段名 | 类型 | 取值说明 | 示例 |
| :--- | :--- | :--- | :--- |
| `sample_id` | `str` | 全局唯一样本标识，禁止重复 | `tame_p01_0001`、`self_s01_0001` |
| `dataset` | `str` | 数据来源标识 | `tame_pain`、`self_collected` |
| `pid` | `str` | 受试者唯一标识（用于按人分组防止数据泄露） | `tame_p01`、`self_s01` |
| `wav_path` | `str` | 音频文件绝对路径或相对数据根目录的规范路径 | `tame_pain/P01/001.wav` |
| `sr` | `int` | 原始音频采样率（Hz） | `16000`、`44100` |
| `duration_sec` | `float` | 音频时长（秒，必须大于 0） | `3.24` |
| `condition` | `str` | 实验条件标识 | `warm`、`cold`、`baseline`、`pain` |
| `pain_score` | `float` | 主观疼痛评分（范围 0–10） | `0.0`、`6.0` |
| `pain_class_4` | `int` | 四分类等级：`0`=无痛(0分)、`1`=轻度(1–3分)、`2`=中度(4–6分)、`3`=重度(7–10分) | `0`、`1`、`2`、`3` |
| `pain_binary` | `int` | 二分类标签：`0`（`pain_score == 0`）或 `1`（`pain_score >= 1`） | `0`、`1` |
| `quality_ok` | `bool` | 音频质量合格标志（TAME Pain 需结合其质量标注过滤严重噪声与截断） | `True`、`False` |

---

## 二、`features.parquet` 字段规范

DSP 核心模块以 `manifest.csv` 中 `quality_ok == True` 的样本为输入，输出行级特征表（每个 `sample_id` 唯一对应一行）：

### 1. 元数据主键列（从 `manifest.csv` 原样透传）
`sample_id`, `dataset`, `pid`, `condition`, `pain_score`, `pain_class_4`, `pain_binary`

### 2. 端点检测（VAD）与节律特征
- `speech_ratio`：有效发声帧占总帧数比例
- `pause_count`：有效发声段之间的静音停顿次数
- `pause_mean_ms`：平均停顿时长（毫秒）
- `pause_max_ms`：最长停顿时长（毫秒）
- `speaking_rate_proxy`：单位有效发声时长内的能量峰值包络变化次数（代理语速指标）

### 3. 基频（F0）与声源微扰特征（仅在有效浊音帧上统计）
- `f0_mean`、`f0_std`、`f0_min`、`f0_max`、`f0_slope`
- `jitter_local`：相邻基音周期的局部相对微扰
- `shimmer_local`：相邻基音周期峰值振幅的局部相对微扰
- `hnr_db`：谐噪比（dB）

### 4. LPC 声道共振峰特征
- `f1_mean`、`f1_std`、`f2_mean`、`f2_std`、`f3_mean`、`f3_std`

### 5. 频谱与倒谱特征
- `spectral_centroid_mean`、`spectral_rolloff_mean`
- `mfcc_1_mean` 至 `mfcc_13_mean`
- `mfcc_1_std` 至 `mfcc_13_std`
- 若开启 `include_deltas: true`，可按同样命名规范追加 `dmfcc_1_mean` 至 `dmfcc_13_mean` 及 `ddmfcc_1_mean` 至 `ddmfcc_13_mean`

---

## 三、自采中文对照数据采集协议

1. **安全诱发协议**：采用温水对照（32–35 °C）与安全冷压刺激（4–8 °C 冰水浸手，设定单次安全时长上限，受试者可随时主动抽出）或轻度握力疲劳对照；采集前向参与者说明流程并确认自愿。
2. **标准语料**：每名受试者在每种条件下各采集不少于 3 组语音，每组包含：
   - **持续元音**：平稳发出 `/a:/` 持续 3–5 秒（用于精确提取 $F_0$、Jitter、Shimmer、HNR 与 LPC 共振峰）。
   - **固定短句**：朗读统一的中文日常短句（用于提取停顿占比与语速节律）。
3. **录音与命名规范**：
   - 环境要求：安静室内，固定麦克风距离 15–20 cm，避免喷麦与削波。
   - 格式要求：无损 `.wav`、单声道、16-bit PCM、采样率 16000 Hz 或 44100 Hz。
   - 文件命名：`self_s01_warm_01.wav`、`self_s01_cold_01.wav`（格式：`数据集_受试者编号_条件_序号.wav`），采完立即登记受试者主观 0–10 疼痛评分（NRS）。
