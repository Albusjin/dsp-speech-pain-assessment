"""Build the self-contained Drive-backed Colab fusion notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
out = root/"outputs/releases/TAME_SSL_Fusion_Opt_v2_Colab.ipynb"
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for n in ["src/__init__.py","src/models/fusion_ref.json"]+[
        "src/models/"+s+".py" for s in "__init__ splits cohort estimators evaluation folds panels synthetic fusion fusion_opt".split()]:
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
**Colab 2.0.0  /  T4 或 CPU  /  ge4  /  seed 42**

点击「运行时 → 全部运行」，授权挂载原来的 Google Drive。默认 2 个 CPU 工作线程，内存紧张时改成 1。已有 T4 可继续使用，本轮不调用 GPU，也不需要模型权重。

从 **MyDrive/TAME_SSL** 读取逐层探针的两份 NPZ 和 TAME_private_v1.zip 内的三份表。原始缓存保持只读。新结果保存在 **fusion-opt-v200**。请在获准的私人运行时使用，同一个输出目录只启动一次。断线后重跑全部单元格，会核对输入并复用相同配置下已完成的折任务。

**主检验**　Wav2Vec2 L0 + 按人等权 Ridge，固定正则化 1，比较 DSP 权重 0.25 和 0；保留相同 SSL 尺度。按人配对 bootstrap 2,000 次，区间不校正多重比较。冷水子集复用原折外预测。

1. **优化目标**　m5_auto_fine 的全队列 BA 严格超过 70%。内层联合选 L0/L1/L2、13 种权重（含 0）与 9 种正则化。legacy 按旧网格复跑，zero 仅用 SSL。WavLM 重复实验。
2. **分类器**　固定 L0，SVM / Ridge × 逐句 / 按人等权，分别用 0 和 0.25 权重。每组各自内层调参。
3. **消融**　固定 L0 比较无 DSP、全部 37、核心 11、MFCC 26、去基频及谐噪比、去时序节奏。消融时固定归一化分母并移除对应缺失指示列。另在 L0 内选择特征组与超参数。

本轮为探索性研究。预检、合成验证、正式运行依次进行。正式阶段 65 个可续跑任务，最终 65 个评估方案。勿同时运行多个副本。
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
    code="import sys,runpy;sys.path[:0]="+repr([str(app),str(deps)])+";runpy.run_module('src.models.fusion_opt',run_name='__main__')"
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
                if stage!="smoke" or "/ 65" not in line:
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
assert len(smoke["full"]["metrics"])==65
print("65 个方案的合成测试完成，下一步运行正式数据")
""")
cell("""
# 65 个可恢复任务。最后还会计算全队列与冷水子集各 2,080 对差值。
dest=root/"fusion-opt-v200"/"formal"
report=launch("formal",dest)
assert report["caches"]==ref["cache"] and len(report["full"]["metrics"])==65
assert report["cold"]["rows"]==772 and report["full"]["rows"]==3542
print("正式结果与回执保存在",dest)
""")
cell("""
## 汇总与判读
图中区间表示加入 DSP 相对相同尺度的纯 SSL 模型的 BA 变化。固定消融只调整输入特征，阈值在各自训练折内重定。检查主比较、70% 目标和冷水误报后，再看探索排名。完整分数在 summary.csv，完整配对表在 model_differences.csv。仅分享 receipt.json 和 optimization.png。
""",True)
cell("""
import numpy as np
import matplotlib.pyplot as plt
def draw(report,dest):
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    panels=["full","core","mfcc","no_period","no_rhythm"]
    for j,key in enumerate(["full","cold"]):
        r=report[key]
        m={x["model"]:x for x in r["metrics"]}
        pairs={(x["model"],x["reference"]):x for x in r["contrasts"]}
        print("全队列" if j==0 else "冷水子集", r["n_pids"],"人",r["rows"],"句")
        primary=pairs["m5_L0_fixed_full","m5_L0_fixed_zero"]
        print("主比较 %+.2f pp  95%% CI [%+.2f, %+.2f]"%tuple(primary[t]*100 for t in ("delta","low","high")))
        for n in ["m1_comb_37","m5_L0_fixed_zero","m5_L0_fixed_full","m5_auto_legacy","m5_auto_zero","m5_auto_fine","m5_L0_adaptive","m7_auto_fine"]:
            print(f"{n:20s}", "  ".join(f"{t} {m[n][t]:.2%}" for t in ("BA","FPR","FNR")))
        if j==0:
            print("预指定优化方案","超过 70%" if m["m5_auto_fine"]["BA"]>.70 else "未超过 70%")
            print("探索性最高点（含重复配置，不能视为独立验证）",max(m.items(),key=lambda x:x[1]["BA"]))
        ax=axes[0,j]
        ax.axvline(0,color="#75889a",lw=1)
        for enc,off,col,label in [("m5",-.11,"#19598e","Wav2Vec2"),("m7",.11,"#008273","WavLM")]:
            rows=[pairs[enc+"_L0_fixed_"+p,enc+"_L0_fixed_zero"] for p in panels]
            y=np.arange(5)+off
            ax.hlines(y,[100*t["low"] for t in rows],[100*t["high"] for t in rows],color=col,lw=2)
            ax.scatter([100*t["delta"] for t in rows],y,c=col,s=35,label=label)
        ax.set_yticks(range(5),["Full DSP","Core","MFCC","No F0 / HNR","No timing"])
        ax.set_ylim(4.55,-.55)
        ax.set_title(("All speakers" if j==0 else "Cold subset")+f"  (n={r['n_pids']})")
        ax.set_xlabel("BA change vs. SSL alone (pp), 95% paired CI")
        ax.legend(fontsize=8,loc="best")
        ax=axes[1,j]
        table=np.array([[m[enc+"_L0_"+k+"_"+suffix]["BA"]*100 for enc in ("m5","m7") for suffix in ("zero","full")]
                        for k in ("svm_row","svm_pid","ridge_row","ridge_pid")])
        ax.imshow(table,aspect="auto",cmap="Blues",vmin=45,vmax=76)
        ax.set_xticks(range(4),["W2V SSL","W2V + DSP","WavLM SSL","WavLM + DSP"],fontsize=9)
        ax.set_yticks(range(4),["SVM / row","SVM / PID","Ridge / row","Ridge / PID"])
        for (a,b),value in np.ndenumerate(table):
            ax.text(b,a,f"{value:.2f}",ha="center",va="center",color="white" if value>63 else "#14263a")
        ax.set_xlabel("L0 balanced accuracy (%)")
    fig.suptitle("TAME Pain    /    Matched DSP ablations and classifier controls",fontsize=16)
    fig.savefig(dest/"optimization.png",dpi=170,bbox_inches="tight")
    plt.show()
if report.get("check_legacy") is False:
    print("注意，旧网格复现与 68.40% 偏离超过 0.5 个百分点，请先核对环境与配置。")
draw(report,dest)
""")
cell("""
# 可选下载。即使不下载，Drive 也会保留回执和汇总图。
DOWNLOAD = False #@param {type:"boolean"}
if DOWNLOAD:
    from google.colab import files
    for name in ("receipt.json","optimization.png"):
        files.download(str(dest/name))
else:
    print("结果位置",dest/"receipt.json",dest/"optimization.png",sep="\\n")
""")
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=dict(
    kernelspec=dict(name="python3",display_name="Python 3",language="python"),
    colab=dict(name=out.name,provenance=[],gpuType="T4"),accelerator="GPU"),cells=cells),
    ensure_ascii=False,indent=1),encoding="utf8")
print(out,out.stat().st_size)
