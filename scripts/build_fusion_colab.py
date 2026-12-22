"""Build the self-contained Drive-backed Colab fusion notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
out = root/"outputs/releases/TAME_SSL_Fusion_Colab.ipynb"
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for n in ["src/__init__.py","src/models/fusion_ref.json"]+[
        "src/models/"+s+".py" for s in "__init__ splits cohort estimators evaluation folds panels synthetic fusion".split()]:
        z.writestr(n,(root/n).read_bytes())
    z.writestr("requirements.txt",(root/"scripts/fusion_cpu/requirements.txt").read_bytes())
payload=buf.getvalue()
cells=[]
def cell(s,md=False):
    i=f"fusion-{len(cells):02}"
    x=dict(cell_type="markdown" if md else "code",metadata={"id":i},id=i,source=s.strip().splitlines(True))
    if not md:
        compile(s.strip(),i,"exec")
        x.update(outputs=[],execution_count=None)
    cells.append(x)

cell("""
# TAME Pain  ·  浅层语音表示与 DSP 融合
**Colab 1.0.0  /  T4 或 CPU  /  ge4  /  seed 42**

点击「运行时 → 全部运行」，授权挂载原来的 Google Drive。默认 2 个 CPU 工作线程，内存紧张时改成 1。已有 T4 可继续使用，本轮不调用 GPU，也不需要模型权重。

从 **MyDrive/TAME_SSL** 读取逐层探针的两份 NPZ 和 TAME_private_v1.zip 内的三份表。原始缓存保持只读。新结果保存在 **fusion-colab-v100**。请在获准的私人运行时使用，同一个输出目录只启动一次。断线后重跑全部单元格，会核对输入并复用相同配置下已完成的折任务。

比较 L0、L1、L2 与三层内自动选层。主比较为 Wav2Vec2 自动选层分组加权融合相对纯 SSL。冷水子集复用折外预测与阈值。按人配对的 95% 区间未做多重比较校正，本轮为探索性研究。
""",True)

cell("""
WORKERS = 2 #@param [1, 2, 3, 4] {type:"raw"}
DRIVE_DIR = "TAME_SSL" #@param {type:"string"}
import os, sys, io, json, hashlib, base64, zipfile, tempfile, shutil, subprocess, time
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
root = Path("/content/drive/MyDrive") / DRIVE_DIR
if not root.is_dir():
    raise FileNotFoundError(root)
work = Path(tempfile.mkdtemp(prefix="fusion-"))
app, data, cache, deps = [work/p for p in ("app","data","cache","deps")]
for p in (app,data,cache,deps):
    p.mkdir()
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
print("Drive 已挂载，CPU 线程数", WORKERS)
""")
cell("""
# 内嵌实验源码和参考摘要，无数据、权重、凭据
blob = base64.b64decode("PAYLOAD")
assert hashlib.sha256(blob).hexdigest()=="HASH"
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    z.extractall(app)
ref=json.loads((app/"src/models/fusion_ref.json").read_text())
print("实验代码校验通过")
""".replace("PAYLOAD",base64.b64encode(payload).decode()).replace("HASH",hashlib.sha256(payload).hexdigest()))
cell("""
# 从 Drive 读取到运行时临时盘，避免反复读取挂载目录
def stage_inputs(root, data, cache, ref):
    source=root/"resume-layers-v100/features/formal"
    files=["manifest_tame.csv","derived/tame_v1/16k_full/features.parquet","dev_pids.txt"]
    bundle=root/"TAME_private_v1.zip"
    if not bundle.is_file():
        bundle=root/"fusion-inputs-private-v1.zip"
    if not bundle.is_file():
        raise FileNotFoundError("原始 TAME_private_v1.zip 未在 "+str(root)+" 中找到")
    with zipfile.ZipFile(bundle) as z:
        for name,h in zip(files,ref["inputs"]):
            b=z.read(name)
            if hashlib.sha256(b).hexdigest()!=h:
                raise ValueError("冻结输入不匹配 "+name)
            p=data/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b)
    for enc,h in ref["cache"].items():
        name=enc+"_layers_L0_L12.npz"
        p=cache/name
        if not p.exists() or digest(p)!=h:
            print("正在读取",source/name,flush=True)
            shutil.copyfile(source/name,p)
        if digest(p)!=h:
            raise ValueError(name+" 与上次逐层回执不匹配，已停止")
        print(name, "SHA-256 通过")
stage_inputs(root,data,cache,ref)
""")
cell("""
# 仅安装到临时目录，计算用独立进程，不改变 Colab 内核的库
req=app/"requirements.txt"
if not (deps/".ready").exists():
    subprocess.run([sys.executable,"-m","pip","--isolated","install","-q","--disable-pip-version-check",
                    "--only-binary=:all:","--no-cache-dir","--no-compile","--target",str(deps),
                    "-r",str(req)],check=True)
    (deps/".ready").touch()
print("CPU 依赖准备完成")
""")
cell("""
def launch(stage, dest):
    dest.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    code="import sys,runpy;sys.path[:0]="+repr([str(app),str(deps)])+";runpy.run_module('src.models.fusion',run_name='__main__')"
    cmd=[sys.executable,"-I","-B","-u","-S","-c",code,"--output",str(dest),"--workers",str(WORKERS)]
    if stage=="smoke":
        cmd+=["--smoke"]
    else:
        cmd+=["--cache",str(cache),"--data",str(data)]
        if stage=="preflight":
            cmd+=["--preflight"]
    print("阶段",stage,"· 已保存折任务",len(list(dest.glob("part_*.sha256"))),flush=True)
    start=time.monotonic()
    with subprocess.Popen(cmd,env=env,cwd=app,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf-8",errors="replace") as proc:
        try:
            for line in proc.stdout:
                if stage!="smoke" or "/ 35" not in line:
                    print(f"[{(time.monotonic()-start)/60:.1f} min]",line.rstrip(),flush=True)
            if proc.wait():
                raise RuntimeError(f"{stage} 失败，检查上方输出和 {dest}/receipt.json")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    report=json.loads((dest/"receipt.json").read_text())
    assert report["stage"]==stage and report["exit_code"]==0 and report["step"]=="complete"
    return report
""")
cell("""
pre=launch("preflight",work/"preflight")
assert pre["samples"]==3542 and pre["pids"]==46 and pre["cold"]==[20,772] and not any(pre["overlaps"].values())
print("输入对齐通过 · 46 人 3542 句 · 冷水子集 20 人 772 句")
smoke=launch("smoke",work/"smoke")
assert len(smoke["full"]["metrics"])==41
print("41 个方案的合成测试完成，下一步运行正式数据")
""")
cell("""
# 35 个可恢复任务。最后还会计算全队列与冷水子集各 820 对差值。
dest=root/"fusion-colab-v100"/"formal"
report=launch("formal",dest)
assert report["caches"]==ref["cache"] and len(report["full"]["metrics"])==41
assert report["cold"]["rows"]==772 and report["full"]["rows"]==3542
print("正式结果与回执保存在",dest)
""")
cell("""
## 结果解读
**SSL** 为纯语音表示，**Concat** 为直接拼接，**Group** 为特征组归一化后给 DSP 加权，**Late** 为两路 SVM 分数融合，**PID Ridge** 为按人等权的手写岭分类器。Auto 在每个外折只用内层验证分数选择 L0–L2。图中列出按人等权 BA，数值单位为百分比。

详细误报率和漏报率见 summary.csv，配对差值见 contrasts.csv，冷水子集对应文件位于 cold/。保留折任务、预测及原始表在个人 Drive，仅分享脱敏回执和汇总图。
""",True)
cell("""
import numpy as np
import matplotlib.pyplot as plt
def draw(report,dest):
    cols=["ssl","concat","group","late","pid_ridge"]
    keys=[f"{m}_{l}" for m in ("m5","m7") for l in ("L0","L1","L2","auto")]
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    for ax,key,title in zip(axes,("full","cold"),("All speakers","Cold subset")):
        r=report[key]
        by={i["model"]:i for i in r["metrics"]}
        values=np.array([[by[k+"_"+m]["BA"]*100 for m in cols] for k in keys])
        base=by["m1_comb_37"]["BA"]*100
        ax.imshow(values,cmap="RdBu",vmin=40,vmax=70,aspect="auto")
        ax.set_xticks(range(5),["SSL","Concat","Group","Late","PID Ridge"])
        ax.set_yticks(range(8),[k.replace("m5_","Wav2Vec2 ").replace("m7_","WavLM ") for k in keys])
        ax.axhline(3.5,color="white",lw=3)
        ax.set_title(f"{title}  /  n={r['n_pids']}  /  DSP {base:.2f}%",pad=13)
        for (i,j),v in np.ndenumerate(values):
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if abs(v-55)>9 else "#12263a")
        pair=next(x for x in r["contrasts"] if x["model"]=="m5_auto_group" and x["reference"]=="m5_auto_ssl")
        print(title,"· Wav2Vec2 auto Group − SSL: %+.2f pp, 95%% CI [%+.2f, %+.2f]" %
              tuple(100*pair[t] for t in ("delta","low","high")))
        for name in ["m1_comb_37","m5_auto_ssl","m5_auto_group","m5_auto_pid_ridge"]:
            print(f"  {name:20s}", "  ".join(f"{t} {by[name][t]:.2%}" for t in ("BA","FPR","FNR")))
    fig.suptitle("TAME Pain   /   Shallow-layer fusion   •   Balanced accuracy (%)",size=16)
    fig.savefig(dest/"fusion_BA.png",dpi=180,bbox_inches="tight")
    plt.show()
draw(report,dest)
""")
cell("""
# 可选下载。即使不下载，Drive 也会保留回执和汇总图。
DOWNLOAD = False #@param {type:"boolean"}
if DOWNLOAD:
    from google.colab import files
    for name in ("receipt.json","fusion_BA.png"):
        files.download(str(dest/name))
else:
    print("结果位置",dest/"receipt.json",dest/"fusion_BA.png",sep="\\n")
""")
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=dict(
    kernelspec=dict(name="python3",display_name="Python 3",language="python"),
    colab=dict(name=out.name,provenance=[],gpuType="T4"),accelerator="GPU"),cells=cells),
    ensure_ascii=False,indent=1),encoding="utf8")
print(out,out.stat().st_size)
