# 浅层语音表示与 DSP 融合实验 1.0.0

本轮为查看逐层探针结果后设计的探索性研究。版本 tame-fusion-1.0.0，分支 feat/analysis-models，输入 tame-frozen-v1，种子 42。只使用 CPU。请自行进行服务器登录、传输和启动。

## 输入
从 MyDrive/TAME_SSL/resume-layers-v100/features/formal/ 取原始 m5_layers_L0_L12.npz 和 m7_layers_L0_L12.npz，保持文件名和内容。只需两份汇总缓存，不用传 WAV、模型权重、分块缓存或旧预测。缓存及表格仅限项目受控存储。sha256 以逐层回执为准，已内置在 src/models/fusion_ref.json。先用同一份缓存做所有模型。输入清单、16k_full 特征表及开发组名单优先复用服务器 inputs/tame-frozen-v1/，缺失或不匹配时从独立的 fusion-inputs-private-v1.zip 在本包 frozen/ 下读取，不改原目录。

## Windows PowerShell
从仓库根目录执行。按实际服务器替换用户名、主机、端口和项目目录。将两份 NPZ 下载到下载目录。运行包旁边的 Upload-Fusion.ps1 在本机校验四个文件并通过用户手动调用的 scp 上传。若已手动上传，可跳过该脚本。
```powershell
Set-Location .\outputs\releases
.\Upload-Fusion.ps1 -Port 22 -Destination 'user@host:/absolute/project/path/'
ssh -p 22 user@host
```

## Ubuntu
在允许占用 CPU 后执行。确认至少有约 6 GB 空闲内存与 5 GB 项目盘余量。首次解压，续跑跳过解压。使用系统 Python 3.10–3.13，优先 3.12，禁用 site 和用户包。不会调用 MRI 环境、Torch 或 GPU。使用项目 .install_tools/pip.pyz 在新建的包内独立目录安装 CPU 依赖。首次需访问 PyPI，离线时可将与系统 Python 和平台相符的全套 wheels 放在本包 wheels/ 后重试。
```bash
cd /absolute/project/path/ || exit
umask 077
free -h; df -h .; uptime; nproc
PY=/usr/bin/python3
if test -x /usr/bin/python3.12; then PY=/usr/bin/python3.12; fi
"$PY" -I -B -S -V
test -d tame-fusion-1.0.0 || "$PY" -I -B -S -m zipfile -e tame-fusion-1.0.0.zip .
"$PY" -I -B -S tame-fusion-1.0.0/start.py --workers 2
```
可在 tmux 中执行。需要减少负载时使用 --workers 1。缓存已有其他位置时附加 --cache /绝对路径/features/formal。若缺少 pip.pyz，确认 .install_tools 是本项目目录且非软链接后，用 curl -fL https://bootstrap.pypa.io/pip/pip.pyz -o .install_tools/pip.pyz 获取并核对版本。允许续跑同版本同环境，按 35 个折任务写入校验文件。两个编码器每个 3 层各 5 折，另有 5 折 DSP。重跑重新校验输入并复用已完成任务。更改代码、库版本或配置后请用新版本目录。

## 设计和验收
- 预检核对输入 SHA-256、NPZ 顺序、形状、有限值、折表和同源泄露。合成 smoke 后执行 formal。正式 46 人 3542 句。冷水子集 20 人 772 句只筛折外预测，沿用原阈值。M1 必须精确复现 59.3353% 对应原始值，六个固定浅层单分支与逐层回执 BA 偏差不超过 0.5 个百分点。
- 41 条结果包括 M1 与两个编码器 × (L0、L1、L2、auto) × 五种方法。auto 对每种方法仅用三折内验证按人等权 BA 选择层和参数。候选范围仅 L0–L2，不能当作上一轮 L0–L12 的自动选层。外五折按人隔离，训练折内拟合中位数插补、缺失指示及标准化。固定层结果与所有区间均按探索性解释。
- ssl 为纯浅层 SVM，concat 为标准化后拼接，group 将各组除以其实际列数的平方根，DSP 再乘 0.25、0.5、1、2、4。late 对两个独立 SVM 分别用拟合子集的决策分数均值和标准差变换，验证折分数加权，SSL 占 0.25、0.5 或 0.75。两个 C 独立选。全部 SVM 的 C 为 0.1、1、10。所有阈值用内层折外预测确定。
- pid_ridge 是手写的按人等权岭分类器，复用 group 输入，各人的句子总权重相等，权重均值为 1。以 ±1 为目标，带不惩罚的截距，平方误差加 L2 正则，惩罚 0.1、1、10。按矩阵维度选原始或对偶解。只作为额外算法对照，不宣称提出新算法。对比 group 时学习目标和人权重均有变化。
- 主比较为 m5_auto_group 减 m5_auto_ssl。看 full 与 cold 下的 BA、低分误报率 FPR、中高分漏报率 FNR。按 PID 配对 bootstrap 2000 次，95% 区间未做多重比较校正。其他方案作为探索性分析。未包含 M4 逐句预测，不能直接检验相对 M4 的配对差异。
- runs/formal/summary.csv、contrasts.csv 及 cold/ 同名文件用于查阅。model_differences.csv 含所有 820 对比较。参数数组顺序为方法、C 或惩罚系数、组权重或 SSL 比例、late 的 DSP C。非适用位置为占位值。失败检查 runs/launcher.json 和相应阶段 receipt.json。逐句结果、缓存和日志保留在服务器，不要公开分享。
- 正常结束仅取回脱敏回执。在 Windows PowerShell 执行
```powershell
scp -P 22 user@host:/absolute/project/path/tame-fusion-1.0.0/runs/formal/receipt.json "$HOME\Downloads\fusion-v100-receipt.json"
```
