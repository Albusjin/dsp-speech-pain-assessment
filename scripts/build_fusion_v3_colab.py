"""Build the code-only V3 Colab. No audio, IDs, checkpoints or predictions."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "TAME_SSL_Fusion_v3_Colab.ipynb"
FILES = ["src/__init__.py", "src/models/fusion_ref.json", "src/dsp_core/__init__.py",
         "src/dsp_core/preprocessing.py", "scripts/fusion_cpu/requirements.txt"] + [
    "src/models/"+k+".py" for k in ("__init__ cohort estimators evaluation folds panels splits "
                                   "synthetic fusion fusion_opt fusion_v3 fusion_frames fusion_paired").split()]


def pack():
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name in FILES:
            z.writestr(ZipInfo(name), (ROOT/name).read_bytes(), compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def build():
    cells = []

    def add(s, md=False):
        key = f"v3-{len(cells):02}"
        c = dict(id=key, cell_type="markdown" if md else "code", metadata={"id": key},
                 source=s.strip().splitlines(True))
        if not md:
            compile(s.strip(), key, "exec")
            c.update(outputs=[], execution_count=None)
        cells.append(c)

    add("""
# TAME Pain · 第三轮融合实验
**v3.0.0 · T4 · 修订 NRS ≥ 4 · seed 42**

选择 T4 后全部运行。仅在获准处理数据的私人 Drive 和运行时使用。原始输入只读，输出在 `MyDrive/TAME_SSL/fusion-v300`。同一目录请勿同时启动多个副本。

- 需要完整的 `TAME_private_v1.zip`。优先复用原 `weights/m5` 和逐层探针缓存，重算逐帧特征并核对 L0。缓存只含均值和标准差，不能推出前后顺序。
- 默认运行 20 组。首次从 Hugging Face 下载 [audEERING 情绪模型](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) 约 661 MB，按 CC BY-NC-SA 4.0 仅供非商业研究。关闭 EMOTION 可独立完成其余 14 组。录音在当前运行时处理，不发往模型服务。
- 每 100 句保存一份私有分块，断线后相同环境可重跑。若 Torch 版本或设备改变，修改 RUN_FOLDER 另存。每次汇总都会重新训练固定分类器。
- 主比较为 joint 减 baseline，主目标是 joint 全队列 BA 严格高于 70%。其余为探索性分析。冷水子集复用同一批折外预测和阈值。所有区间均为按人配对重采样 2,000 次，未校正多重比较。
""", True)
    add("""
EMOTION = True #@param {type:"boolean"}
DRIVE_FOLDER = "TAME_SSL" #@param {type:"string"}
RUN_FOLDER = "fusion-v300" #@param {type:"string"}
import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from google.colab import drive
import torch
assert torch.cuda.is_available(), "请切换到 T4 GPU 运行时"
print(torch.__version__, torch.cuda.get_device_name(0))
drive.mount("/content/drive")
root = Path("/content/drive/MyDrive")/DRIVE_FOLDER
assert (root/"TAME_private_v1.zip").is_file(), "需要原始含录音的 v1 压缩包"
run = root/RUN_FOLDER
work = Path(tempfile.mkdtemp(prefix="tame-v3-"))
app, weights, deps = work/"app", work/"weights", work/"deps"
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
""")
    blob = pack()
    add("""
# 仅内嵌模型、评估代码和依赖清单
payload = base64.b64decode("PAYLOAD")
assert hashlib.sha256(payload).hexdigest() == "HASH"
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(app)
print("源码校验通过")
""".replace("PAYLOAD", base64.b64encode(blob).decode()).replace("HASH", hashlib.sha256(blob).hexdigest()))
    # Export literals without importing torch, sklearn or the local package.
    tree = ast.parse((ROOT/"src/models/fusion_frames.py").read_text(encoding="utf-8-sig"))
    constants = {s.targets[0].id: ast.literal_eval(s.value) for s in tree.body
                 if isinstance(s, ast.Assign) and s.targets[0].id in ("BUNDLE", "MODELS")}
    add("pins = "+repr(constants)+"""
def stage():
    bundle = work/"TAME_private_v1.zip"
    shutil.copyfile(root/bundle.name, bundle)
    assert digest(bundle) == pins["BUNDLE"], "数据包版本不一致"
    cache = root/"resume-layers-v100/features/formal/m5_layers_L0_L12.npz"
    local = None
    if cache.is_file():
        local = work/cache.name
        shutil.copyfile(cache, local)
        ref = json.loads((app/"src/models/fusion_ref.json").read_text())
        assert digest(local) == ref["cache"]["m5"], "逐层探针缓存不一致"
    print("使用原 L0 缓存" if local else "无逐层缓存，将从原始录音重建 L0")
    for key, (repo, revision, files) in pins["MODELS"].items():
        if key == "emotion" and not EMOTION:
            continue
        for name, h in files.items():
            dst = weights/key/name
            dst.parent.mkdir(exist_ok=True, parents=True)
            saved = run/"weights"/key/name
            for src in (root/"weights"/key/name, saved):
                if src.is_file() and digest(src) == h:
                    shutil.copyfile(src, dst)
                    break
            else:
                print("下载", repo, name, flush=True)
                subprocess.run(["curl", "-q", "-fsSL", "--retry", "3", "--connect-timeout", "30",
                                "-o", str(dst), f"https://huggingface.co/{repo}/resolve/{revision}/{name}"],
                               check=True)
                assert digest(dst) == h, "模型文件校验失败"
                saved.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(dst, saved)
            assert digest(dst) == h, "本地模型文件校验失败"
    return bundle, local
bundle, cache = stage()
print("输入和权重校验通过")
""")
    add("""
# 独立子进程，复用运行时已安装的 PyTorch
if not (deps/".ready").exists():
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "-q",
                    "--disable-pip-version-check", "--only-binary=:all:", "--no-compile",
                    "--target", str(deps), "-r", str(app/"scripts/fusion_cpu/requirements.txt"),
                    "transformers==4.57.3", "huggingface-hub==0.36.0", "tokenizers==0.22.1"],
                   check=True)
    (deps/".ready").touch()
def launch(out, flags):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(app), str(deps)]),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    cmd = [sys.executable, "-B", "-s", "-u", "-m", "src.models.fusion_v3",
           "--output", str(out), "--work", str(work), *map(str, flags)]
    subprocess.run(cmd, cwd=app, env=env, check=True)
    r = json.loads((out/"receipt.json").read_text())
    assert r["exit_code"] == 0 and r["step"] == "complete"
    return r
smoke = launch(work/"smoke", ["--smoke"])
assert len(smoke["full"]["metrics"]) == 20
print("合成检查完成")
""")
    add("""
dest = run/("formal" if EMOTION else "core")
flags = ["--device", "cuda", "--bundle", bundle, "--weights", weights, "--chunks", run/"chunks"]
if cache:
    flags += ["--cache", cache]
if not EMOTION:
    flags.append("--no-emotion")
report = launch(dest, flags)
assert report["stage"] == "formal" and report["pids"] == 46 and report["samples"] == 3542
assert report["cold"]["rows"] == 772 and report["cold"]["n_pids"] == 20
assert len(report["full"]["metrics"]) == (20 if EMOTION else 14)
print("回执", dest/"receipt.json")
""")
    add("""
## 如何判断是否有用
先核对 baseline 能否复现 v2 的 68.34%，再读 joint 与它的配对差值。两组纵轴顺序相同。lowpass 只改变神经网络输入，手工 DSP 仍来自全带。情绪维度不等于疼痛评分，性别分组只做描述。切勿分享逐句预测、特征缓存或模型权重。
""", True)
    add((ROOT/"scripts/fusion_v3_plot.py").read_text(encoding="utf-8-sig")+
        "\ndraw(report, dest)\n")
    add("""
## 追加探索 · 只在训练时比较同一人的语音
这组分析在看到低通结果后追加。仅用训练人的个人均值消去训练中的个体截距，验证和测试时使用统一中心，不读待测人的其他录音。另逐个删去一人的折外结果，检查低通差值是否依赖个别人。结果单独写入 paired 子目录。
""", True)
    add("""
PAIR_CHECK = True #@param {type:"boolean"}
if PAIR_CHECK:
    aux = dest/"paired"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(app), str(deps)]),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1")
    cmd = [sys.executable, "-B", "-s", "-u", "-m", "src.models.fusion_paired",
           "--bundle", str(bundle), "--weights", str(weights), "--device", "cuda",
           "--chunks", str(run/"chunks"), "--core", str(dest), "--output", str(aux)]
    if cache:
        cmd += ["--cache", str(cache)]
    subprocess.run(cmd, cwd=app, env=env, check=True)
    paired = json.loads((aux/"receipt.json").read_text())
    assert paired["exit_code"] == 0
    print("事后对照", aux/"receipt.json")
""")
    add("""
DOWNLOAD = False #@param {type:"boolean"}
if DOWNLOAD:
    from google.colab import files
    files.download(str(dest/"receipt.json"))
print("Drive 已保存", dest/"receipt.json", dest/"comparison.png")
""")
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        colab=dict(name=NAME, provenance=[], gpuType="T4"), accelerator="GPU"), cells=cells)
    for folder in [ROOT/"notebooks", ROOT/"outputs/releases"]:
        folder.mkdir(exist_ok=True, parents=True)
        (folder/NAME).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")
        print(folder/NAME)


if __name__ == "__main__":
    build()
