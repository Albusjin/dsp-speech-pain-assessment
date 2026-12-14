# Milestone `dsp-v1` — 成员 A 阶段 1–3 数据底座与纯手写 DSP 算子冻结归档

- **分支**：`feat/dsp-core`
- **配置摘要 `config_hash`**：`186c3ca296fc`（`configs/default.yaml`）
- **提取器版本 `extractor_version`**：`dsp_handcrafted_v1`
- **单元测试**：`18 / 18` 全部通过（含 4 项评审回归测试、Boersma 10 dB HNR 必过门禁、合成元音与 `librosa` 对齐）

---

## 一、 核心代码交付清单
1. **契约与配置冻结**：`configs/default.yaml`、`docs/INTERFACE_CONTRACT.md`、`src/utils/config.py`
2. **全量对账与防泄露加载器**：`src/dataset/schema.py`、`src/dataset/tame_pain_loader.py`
   - 7,044 条 WAV 全量对账（51 人，0 损坏，0 重复 PCM SHA-1，0.0 ms 时长偏差）
   - 7 份质量表预聚合去重左联，100% 隔离 1,294 条 `UTTID=99999` 口述报分句与 18 条 `rating_source=unknown` 句
   - 正式主监督队列：**3,944 条（51 人）**（低分 1–3: `2,421` | 中分 4–6: `913` | 高分 7–10: `610`）
3. **纯手写 6 大 DSP 核心算子**：`src/dsp_core/preprocessing.py`、`src/dsp_core/features.py`
   - PCM16 满幅质控、双通路分流（声源去直流 vs 连续预加重）、3.5 kHz 线性相位 Kaiser FIR 低通与三路采样率变体（`16k_full` / `16k_lp35` / `8k_lp35`）
   - 能量 + 谱熵双门限 VAD、60 ms 手写 YIN 基频、局部互相关声门脉冲追踪 Jitter/Shimmer、Boersma 双归一化 HNR、对角加载 Levinson-Durbin LPC 共振峰、Alpha Ratio、64 通道 HTK Mel + 正交 DCT-II MFCC 与 `R2` 呼吸代理列
4. **多进程批量抽取与正式核验脚本**：`src/dsp_core/batch_extract.py`、`src/dsp_core/verify_dev5.py`

---

## 二、 冻结 `dev_5` 正式算子精度核验汇总（402 句，零挑片）
冻结受试者：`tame_p10085, tame_p71740, tame_p79665, tame_p20960, tame_p11085`

| 算子 | 对比标准 | 中位误差 | P90 误差 | 覆盖率 / 检出率 | 结论 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **60 ms YIN $F_0$** | Praat AC (22,588 共同帧) | **0.292%** | 1.17% | 召回 36.50% / 毛误差 **0.717%** | 通过（FN: 67.15% YIN 门限, 32.85% VAD） |
| **Jitter (同稳态元音段)** | 同段 Praat PointProcess (`>=100ms`) | **0.052 pp** | 0.236 pp | 73.67% (263/357) | 通过（远优于 $\le 0.3$ pp） |
| **Shimmer (同稳态元音段)** | 同段 Praat PointProcess (`>=100ms`) | 2.748 pp | 6.887 pp | 73.67% (263/357) | 系统负偏，按 Risk 2 标注 |
| **Boersma HNR** | Praat Harmonicity CC | **2.574 dB** | 4.854 dB | 100.0% (402/402) | 通过（$\le 3.0$ dB） |
| **LPC $F_1 / F_2 / F_3$** | Praat Burg | **21.7 / 61.9 / 166.5 Hz** | 133 / 1120 / 1255 Hz | 86.2% / 80.5% / 86.5% | 全部过线（$\le 100/150/250$ Hz） |
| **HTK MFCC** | `librosa` 同参对齐 | **3.94e-09** | max **4.62e-09** | 100.0% | 通过（$\le 10^{-5}$） |

---

## 三、 同批三路数据产物 SHA-256 校验凭证（均 5,750 行 × 77 列）
- `16k_full/features.parquet`：`4498f8dc379091a8476dc7da561e1a6c0c067612d93e9aa5551fa2322730bd68`
- `16k_lp35/features.parquet`：`6e8031edc4b3df082137fcfe0b975ce899ad9bb6da0027ebbf23c80e1d8e5476`
- `8k_lp35/features.parquet`：`cd8fd53f5a48a49b92f65ac7ab3b7f38797839509593dfe553fb3167f49f2fdb`
- `16k_full/log_mel_index.json`（51 个 `pid.npz` / 5,750 样本）：`8fae97fab4647f88946bc8fa07afe05b732aaad112e29446e472b659e7640d9e`
