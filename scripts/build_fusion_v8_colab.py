"""Generate a self-contained release using only the explicit source allowlist."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "TAME_Fusion_v8_0_0_Colab.ipynb"
FILES = ["src/__init__.py", "src/dsp_core/__init__.py", "src/dsp_core/preprocessing.py",
         "docs/FUSION_V8_PLAN.md", "src/models/fusion_ref.json"] + [
    "src/models/"+s+".py" for s in ("__init__ cohort estimators evaluation folds panels splits "
                                  "synthetic fusion fusion_frames fusion_v8_net fusion_v8_stats fusion_v8").split()]


def pack():
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name in FILES:
            body = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def build():
    cells = []

    def add(source, md=False):
        key = f"v8-{len(cells):02}"
        cell = dict(id=key, cell_type="markdown" if md else "code", metadata=dict(id=key),
                    source=source.strip().splitlines(True))
        if not md:
            compile(source.strip(), key, "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("""
# TAME Pain · 第八轮浅层微调与逐帧频谱融合
**8.0.0　/　T4 GPU　/　五折说话人隔离　/　seed 42**

在获准处理录音的私人 Colab 中选择 T4，全部运行，按提示授权挂载自己的 Drive。沿用 MyDrive/TAME_SSL/TAME_private_v1.zip。源码内嵌，无需 GitHub。未命中权重缓存时只下载固定版本的 facebook/wav2vec2-base，语音不上传给模型服务。

1. 默认八组。先运行 LoRA 对照和加入手工 DSP 的主模型，保存 receipt_primary.json。六组探索结束后保存 receipt_complete.json。预算有限时可只跑主对，之后取消 PRIMARY_ONLY 再运行。
2. 产物位于 MyDrive/TAME_SSL/fusion-v800。每 100 句和每个训练子折保存断点，重连后在相同运行环境全部运行。不要并行启动同一目录。版本变化请改用新的 RUN_FOLDER。
3. 只分享最后下载的 JSON。frames、scores、private_*.csv、原始压缩包及权重均留在私人目录。请勿公开带有私有运行输出的笔记本。
""", True)
    add("""
PRIMARY_ONLY = False #@param {type:"boolean"}
DRIVE_FOLDER = "TAME_SSL" #@param {type:"string"}
RUN_FOLDER = "fusion-v800" #@param {type:"string"}
import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from google.colab import drive
import torch
assert torch.cuda.is_available(), "请先选择 T4 GPU 运行时"
assert tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6), "需要 PyTorch 2.6 或更新版本"
assert torch.isfinite(torch.ones((32,32), device="cuda") @ torch.eye(32, device="cuda")).all()
print("GPU", torch.cuda.get_device_name(0), torch.__version__)
drive.mount("/content/drive")
for folder in [DRIVE_FOLDER, RUN_FOLDER]:
    assert folder and not Path(folder).is_absolute() and ".." not in Path(folder).parts
root = Path("/content/drive/MyDrive")/DRIVE_FOLDER
assert (root/"TAME_private_v1.zip").is_file(), "请检查 MyDrive 下的 TAME_private_v1.zip 位置，需含原始录音"
dest = root/RUN_FOLDER
dest.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="tame-v8-"))
app = work/"app"
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()
""")
    add("## 1　展开内嵌的项目源码并检查依赖", True)
    blob = pack()
    add("""
payload = base64.b64decode("PAYLOAD")
assert hashlib.sha256(payload).hexdigest() == "CHECKSUM"
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(app)
print("源码校验完成")
""".replace("PAYLOAD", base64.b64encode(blob).decode()).replace("CHECKSUM", hashlib.sha256(blob).hexdigest()))
    add("""
env = dict(os.environ, PYTHONPATH=str(app), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
           MKL_NUM_THREADS="2", PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8")
py = [sys.executable, "-B", "-s", "-u"]
test = py+["-c", "import torch, numpy, scipy, sklearn, pandas, pyarrow, threadpoolctl; import src.models.fusion_v8"]
probe = subprocess.run(test, cwd=app, env=env, capture_output=True)
if probe.returncode:
    deps = work/"deps"
    subprocess.run(py+["-m", "pip", "--isolated", "install", "-q", "--target", str(deps),
                       "--only-binary=:all:", "numpy>=1.26", "scipy>=1.12", "scikit-learn>=1.4",
                       "pandas>=2.2", "pyarrow>=15", "threadpoolctl>=3"], check=True)
    env["PYTHONPATH"] = os.pathsep.join([str(app), str(deps)])
    subprocess.run(test, cwd=app, env=env, check=True)
def launch(out, flags, quiet=False):
    command = py+["-m","src.models.fusion_v8","--work",str(work),"--output",str(out),*map(str,flags)]
    job = subprocess.run(command, cwd=app, env=env, stdout=subprocess.PIPE if quiet else None)
    report = json.loads((out/"last_run.json").read_text())
    if job.returncode or report.get("exit_code") != 0:
        print("停止阶段", report.get("step"), report.get("error_type"))
        raise RuntimeError("请检查上方报错，正式任务可返回 last_run.json")
    return report
smoke = launch(work/"smoke", ["--smoke", "--primary"], True)
assert smoke["config"]["stage"] == "synthetic" and smoke["step"] == "primary"
print("合成训练、五折划分和统计检查通过")
""")
    add("## 2　核验录音包和预训练权重", True)
    tree = ast.parse((ROOT/"src/models/fusion_frames.py").read_text(encoding="utf-8-sig"))
    values = {s.targets[0].id: ast.literal_eval(s.value) for s in tree.body
              if isinstance(s, ast.Assign) and s.targets[0].id in ("BUNDLE", "MODELS")}
    add("BUNDLE = "+repr(values["BUNDLE"])+"\nrepo, revision, pins = "+repr(values["MODELS"]["m5"])+"""
bundle = work/"TAME_private_v1.zip"
shutil.copyfile(root/bundle.name, bundle)
assert digest(bundle) == BUNDLE, "录音包摘要与冻结输入不符，请核对原始 v1 包"
weights = work/"weights"
weights.mkdir(exist_ok=True)
for name, h in pins.items():
    local = weights/name
    saved = dest/"weights"/name
    for src in (root/"weights/m5"/name, root/"fusion-v300/weights/m5"/name, saved):
        if src.is_file() and digest(src) == h:
            shutil.copyfile(src, local)
            break
    else:
        print("下载固定权重", name)
        subprocess.run(["curl","-q","-fsSL","--retry","3","--connect-timeout","30",
                        "-o",str(local),f"https://huggingface.co/{repo}/resolve/{revision}/{name}"], check=True)
        assert digest(local) == h, "模型摘要不符"
        saved.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(local, saved)
    assert digest(local) == h, "模型校验失败"
print("输入与权重检查通过，运行 150 Hz 高通和浅层训练")
""")
    add("""
## 3　开始正式训练

主对比为 lora_dsp 减 lora 的冷水人内 AUROC。每个模型 5 × (3 个内折 + 1 次外层重拟合)，全部八组共 160 次拟合。缓存命中时自动跳过相应步骤。只使用首层 Transformer，前端固定。外层测试从不参与调参。
""", True)
    add("""
flags = ["--device", "cuda", "--bundle", bundle, "--weights", weights]
if PRIMARY_ONLY:
    flags.append("--primary")
report = launch(dest, flags)
stage = "primary" if PRIMARY_ONLY else "complete"
assert report["step"] == stage and report["config"]["stage"] == "formal"
assert report["results"]["support"] == [46,3542,1331,20,772,510,20,1133]
assert len(report["models"]) == (2 if PRIMARY_ONLY else 8)
assert report["fold"] == json.loads((app/"src/models/fusion_ref.json").read_text())["fold"]
print("正式验收通过，结果已保存", "receipt_"+stage+".json")
""")
    add("""
## 4　读取结果与下载脱敏回执

前三项 BA 和准确率以百分数显示，AUROC 为 0–1。冷水人内 AUROC 越高，个人评分排序越好。低分冷暖 AUROC 越靠近 0.5，预测分数中的条件区分越弱。主对比的 95% 区间基于固定折外预测，按人配对抽样 2,000 次。
""", True)
    add("""
import pandas as pd
from google.colab import files
out = report["results"]
table = pd.DataFrame([{"模型": k, "全集 BA": v["full_BA"][0], "准确率": v["full_accuracy"],
                       "冷水 BA": v["cold_BA"][0], "冷水人内 AUROC": v["cold_auc"][0],
                       "低分冷暖 AUROC": v["condition_auc"][0]} for k,v in out["metrics"].items()])
display(table.round(4))
change,lo,hi = out["contrasts"]["lora_dsp"]["cold_auc"]
print(f"主比较 ΔAUROC {change:+.4f}   95% 区间 [{lo:+.4f}, {hi:+.4f}]")
print("支持正向增益" if lo > 0 else "未证实正向增益")
receipt = dest/("receipt_"+stage+".json")
assert json.loads(receipt.read_text()) == report
files.download(str(receipt))
""")
    doc = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        colab=dict(name=NAME, provenance=[], gpuType="T4"), accelerator="GPU"), cells=cells)
    for folder in (ROOT/"notebooks", ROOT/"outputs/releases"):
        folder.mkdir(exist_ok=True, parents=True)
        (folder/NAME).write_bytes(json.dumps(doc, ensure_ascii=False, indent=1).encode())
        print(NAME, hashlib.sha256((folder/NAME).read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
