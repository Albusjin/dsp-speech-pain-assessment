"""Self-contained round-nine notebook. Reuse only staging code from v8."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "TAME_Fusion_v9_0_0_Colab.ipynb"
FILES = ["src/__init__.py", "src/dsp_core/__init__.py", "src/dsp_core/preprocessing.py",
         "docs/FUSION_V8_PLAN.md", "docs/FUSION_V9_PLAN.md", "src/models/fusion_ref.json"] + [
    "src/models/"+s+".py" for s in ("__init__ cohort estimators evaluation folds panels splits "
                                  "synthetic fusion fusion_frames fusion_spectra fusion_v8_net fusion_v8_stats "
                                  "fusion_v8 fusion_v9 fusion_v9_models fusion_v9_stats").split()]


def pack():
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name in FILES:
            body = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def build():
    source = json.loads((ROOT/"notebooks/TAME_Fusion_v8_0_0_Colab.ipynb").read_text(encoding="utf8"))
    old = ["".join(c["source"]) for c in source["cells"] if c["cell_type"] == "code"]
    cells = []

    def add(body, md=False):
        key = f"v9-{len(cells):02}"
        c = dict(id=key, cell_type="markdown" if md else "code", metadata={"id": key},
                 source=body.strip().splitlines(True))
        if not md:
            compile(body.strip(), key, "exec")
            c.update(outputs=[], execution_count=None)
        cells.append(c)

    add("""
# TAME · 第九轮　整句频谱与浅层神经网络
**9.0.0　/　T4　/　主比较优先　/　五种子重复实验**

在获准的私人运行时选择 T4，全部运行，授权挂载 Drive 后无需逐步确认。沿用 MyDrive/TAME_SSL/TAME_private_v1.zip。第八轮默认目录 fusion-v800 只读。第九轮仅写入新的 fusion-v900 目录和临时工作区。不要同时运行两个副本。默认完成全部阶段，预算有限可勾选 PRIMARY_ONLY。

- 先保存 v9_primary.json，再训练四种网络 × 五种子 × 20 个子折。每完成一次拟合保存分数，种子阶段保存 v9_seed1.json 至 v9_seed4.json，最后为 v9_complete.json。
- Colab 可能因配额或断线提前结束。相同环境下重新全部运行可续跑。若运行环境变化导致版本校验失败，用新的 RUN_FOLDER，例如 fusion-v900-retry1。无需覆盖前几轮。
- 仅分享脱敏回执。原录音、逐条分数、权重与特征保留在私人目录。无需购买额度。程序不会自动重连。
""", True)
    setup = old[0].replace("fusion-v800", "fusion-v900").replace("tame-v8-", "tame-v9-")
    setup = setup.replace("dest = root/RUN_FOLDER", """assert Path(RUN_FOLDER).name == RUN_FOLDER and RUN_FOLDER.startswith("fusion-v900")
previous = root/"fusion-v800"
dest = root/RUN_FOLDER
assert not dest.is_symlink() and dest.resolve().parent == root.resolve()
assert not dest.exists() or not any(dest.iterdir()) or (dest/"v9_config.json").is_file(), "请换一个新的第九轮目录"
""")
    add(setup)
    add("## 1　校验内嵌源码，运行合成检查", True)
    blob = pack()
    add("""
payload = base64.b64decode("PAYLOAD")
assert hashlib.sha256(payload).hexdigest() == "CHECKSUM"
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(app)
print("第九轮代码校验通过")
""".replace("PAYLOAD", base64.b64encode(blob).decode()).replace("CHECKSUM", hashlib.sha256(blob).hexdigest()))
    add(old[2].replace("src.models.fusion_v8", "src.models.fusion_v9").replace("last_run.json", "v9_last.json"))
    add("## 2　检查数据和预训练权重", True)
    stage = old[3].replace('saved = dest/"weights"/name', 'saved = previous/"weights"/name')
    stage = stage.replace('        saved.parent.mkdir(exist_ok=True, parents=True)\n        shutil.copyfile(local, saved)', '')
    assert "saved.parent" not in stage and "copyfile(local, saved)" not in stage
    add(stage)
    add("""
## 3　主对照和长任务

预先指定的比较为七路融合再加入第八轮 LoRA，检验冷水人内 AUROC 的变化。优先复用核验通过的第八轮帧和同折分数。缺失时仅在本轮重建。四种新网络均采用前两层 LoRA，分别比较有无整句 DSP 及冷水同人配对损失。每次拟合 8 轮。进度显示已完成子折数和累计秒数。看到 Controls 或 Seed 即表示程序已进入正式阶段。
""", True)
    add("""
flags = ["--device", "cuda", "--bundle", bundle, "--weights", weights, "--previous", previous]
if PRIMARY_ONLY:
    flags.append("--primary")
report = launch(dest, flags)
stage = "primary" if PRIMARY_ONLY else "complete"
assert report["step"] == stage and report["config"]["stage"] == "formal"
assert report["fold"] == json.loads((app/"src/models/fusion_ref.json").read_text())["fold"]
assert report["results"]["support"] == [46,3542,1331,20,772,510,20,1133]
assert PRIMARY_ONLY or report["trained"] + report["resumed"] == 400
print("校验通过，已保存", "v9_"+stage+".json", report["frame_origin"], report["score_origin"])
""")
    add("## 4　主比较与探索结果。只取回 JSON 回执。", True)
    add("""
import pandas as pd
from google.colab import files
stats = report["results"]
display(pd.DataFrame([{"模型":k, "全集 BA":v["full_BA"][0], "普通准确率":v["full_accuracy"],
                       "冷水 BA":v["cold_BA"][0], "冷水人内 AUROC":v["cold_auc"][0],
                       "低分冷暖 AUROC":v["condition_auc"][0]} for k,v in stats["metrics"].items()]).round(4))
delta,lo,hi = stats["contrasts"]["plus_lora"]["cold_auc"]
print(f"主比较 ΔAUROC {delta:+.4f}  95% 区间 [{lo:+.4f}, {hi:+.4f}]")
print("支持正向增益" if lo > 0 else "未证实正向增益")
receipt = dest/("v9_"+stage+".json")
assert json.loads(receipt.read_text()) == report
files.download(str(receipt))
""")
    meta = source["metadata"]
    meta["colab"]["name"] = NAME
    body = json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=meta, cells=cells),
                      ensure_ascii=False, indent=1).encode()
    for folder in (ROOT/"notebooks", ROOT/"outputs/releases"):
        folder.mkdir(exist_ok=True, parents=True)
        (folder/NAME).write_bytes(body)
    print(NAME, hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    build()
