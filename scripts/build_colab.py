from pathlib import Path
import json,hashlib,base64,zipfile,io
base=Path("outputs/releases")
buf=io.BytesIO()
with zipfile.ZipFile(base/"analysis-b-ssl-1.0.0.zip") as original, zipfile.ZipFile(buf,'w',8) as archive:
 for file in original.namelist():
    name=file.split("/",1)[1]
    if not name.startswith('src/'):continue
    code=original.read(file).decode()
    if name.endswith('pretrained.py'):
        code=code.replace('analysis-b-ssl-1.0.0','analysis-b-ssl-colab-1.0.1')
        pos=code.index('def run(')
        code=code[:pos]+'''
import os, sklearn, scipy, subprocess
def cached(key, compute):
    if not os.environ.get('SSL_CACHE'):
        return compute()
    dest=Path(os.environ['SSL_CACHE'])/(key+'.parquet')
    marker=dest.with_suffix('.sha256')
    if dest.exists() and marker.exists() and digest(dest)==marker.read_text():
        print('Resume',key,flush=True)
        return pd.read_parquet(dest)
    print('Run',key,flush=True)
    frame=compute()
    temp=dest.with_suffix('.partial')
    frame.to_parquet(temp,index=False)
    temp.replace(dest)
    marker.write_text(digest(dest))
    return frame

def download(args):
    for key,(repo,revision,weights,config) in MODELS.items():
        folder=args.weights/key
        folder.mkdir(parents=True,exist_ok=True)
        for filename,expected in [('config.json',config),('pytorch_model.bin',weights)]:
            path=folder/filename
            if path.exists() and digest(path)==expected:continue
            temp=path.with_suffix('.partial')
            print('Download',key,filename,flush=True)
            subprocess.run(['curl','-q','-fL','--retry','3','--connect-timeout','30','-o',str(temp),
                            f'https://huggingface.co/{repo}/resolve/{revision}/{filename}'],check=True)
            check(digest(temp)==expected,'checkpoint digest '+key+' '+filename)
            temp.replace(path)

'''+code[pos:]
        code=code.replace('    torch.manual_seed(42)','''    torch.set_num_threads(1)
    receipt.update(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,cuda=torch.version.cuda)
    if args.device=='cuda':
        receipt['gpu']=torch.cuda.get_device_name()
        x=torch.ones((8,8),device='cuda')
        check((x@x).sum().item()==512,'GPU test')
    torch.manual_seed(42)''')
        code=code.replace('    choices = []','''    if not args.smoke:
        receipt['step']='PCM'
        for row in rows.itertuples():
            waveform(args.data / row.wav_path,row.pcm_hash)
        receipt['pcm_verified']=len(rows)
    if not args.tiny:
        receipt['step']='weights'
        download(args)
    if os.environ.get('SSL_CACHE'):
        key=hashlib.sha256(json.dumps([receipt, digest(Path(__file__)),rows.sample_id.tolist()],sort_keys=True).encode()).hexdigest()
        directory=Path(os.environ['SSL_CACHE'])/key
        directory.mkdir(parents=True,exist_ok=True)
        os.environ['SSL_CACHE']=str(directory)
    choices = []''')
        a=code.index('        return fit_oof(')
        b=code.index('    reference =',a)
        code=code[:a]+'''        parts=[]
        for model in panels:
            for fold in sorted(folds.outer_fold.unique()):
                def fit():
                    params=[]
                    part=fit_oof(table,folds[folds.outer_fold.eq(fold)],(0,1),'ge4',42,
                                 {model:model},output=params,feature_panels=panels)
                    part['params']=json.dumps(params[0])
                    return part
                part=cached(f'{model}_fold{fold}',fit)
                choices.append(json.loads(part.pop('params').iloc[0]))
                parts.append(part)
        return pd.concat(parts,ignore_index=True)

    receipt['step']='M1'
'''+code[b:]
        code=code.replace('vectors = extract(rows, name, args)','''vectors = pd.concat([cached(f'{name}_features_{i}',lambda: extract(rows.iloc[i:i+600],name,args))
                             for i in range(0,len(rows),600)],ignore_index=True)''')
        code=code.replace('    first, differences = evaluate(combined)','''    receipt['completed_folds']=combined.groupby('model').outer_fold.nunique().to_dict()
    check(len(combined)==5*len(rows) and list(receipt['completed_folds'].values())==[5]*5,'OOF coverage')
    first, differences = evaluate(combined)''')
    archive.writestr(name,code)
payload=base64.b64encode(buf.getvalue()).decode()
cells=[]
def cell(s,md=False):
    cells.append(dict(cell_type='markdown' if md else 'code',metadata={},source=s.strip().splitlines(True),**({} if md else dict(outputs=[],execution_count=None))))
cell("""
# TAME Pain  /  单句疼痛二分类
**Colab 1.0.1 · ge4 · seed 42 · 5 折按人隔离**
M1 手工基线 · M5 Wav2Vec2 · M6 HuBERT · M7 WavLM · M8 WavLM + 37 项 DSP。编码器冻结，分类器在训练折内调参。M0–M4 历史实验无需全部重训。

使用有 NVIDIA GPU 的独立 Python 3.11+ 环境和 CUDA PyTorch ≥ 2.6。先核对 [TAME 使用协议](https://physionet.org/content/tame-pain/1.0.0/)。只有确认托管计算与 Drive 持久存储均获准，才可把私有包放进 MyDrive/TAME_SSL 并选择 hosted。否则使用获准的本地 GPU 运行时，将 ZIP 放进用户主目录下 TAME_SSL，或填写绝对路径。不要公开分享含输出的笔记本。缓存含受限数据。

按序运行。第一次安装和下载需要网络。中断后使用相同环境和目录从头执行，正式结果按 600 句和单折恢复。合成测试仅验证程序。
""",True)
cell('''
MODE = "local" #@param ["local","hosted"]
APPROVED = False #@param {type:"boolean"}
LOCAL_DIR = "" #@param {type:"string"}
import sys, os, tempfile, subprocess, json, hashlib, zipfile, base64, io
from pathlib import Path
if MODE=="hosted":
    if not APPROVED: raise RuntimeError("请先确认有权在 Colab 和 Drive 处理及保存受限数据")
    from google.colab import drive
    drive.mount("/content/drive")
    root=Path("/content/drive/MyDrive/TAME_SSL")
else:
    if Path('/content').is_dir() and 'COLAB_RELEASE_TAG' in os.environ: raise RuntimeError("托管环境请先核对授权并选择 hosted")
    root=Path(LOCAL_DIR).expanduser() if LOCAL_DIR else Path.home()/"TAME_SSL"
bundle=root/"TAME_private_v1.zip"
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
if not bundle.is_file(): raise FileNotFoundError("请检查 TAME_private_v1.zip 的目录")
if sha(bundle)!="571c44fb28c2c0c6fce08c1f0c601cfa89e6deb033ba6da17c9e1f7e12b83304": raise ValueError("输入包校验失败")
work=Path(tempfile.mkdtemp(prefix="tame_ssl_"))
data=work/"data"
with zipfile.ZipFile(bundle) as z: z.extractall(data)
print("输入包通过校验，WAV 数量",len(list(data.rglob("*.wav"))))
''')
cell('''
# 独立依赖目录，不覆盖运行时的 PyTorch
import torch
from packaging.version import Version
assert Version(torch.__version__.split("+")[0])>=Version("2.6") and torch.cuda.is_available(), "请连接支持 CUDA 的 GPU 运行时"
print(torch.__version__,torch.cuda.get_device_name())
deps=work/"deps"
subprocess.check_call([sys.executable,"-m","pip","install","--quiet","--target",str(deps),"--only-binary=:all:",
 "transformers==4.57.3","huggingface-hub==0.36.0","tokenizers==0.22.1","numpy==2.2.6","scipy==1.15.3",
 "scikit-learn==1.7.2","pandas==2.3.3","pyarrow==20.0.0","fsspec==2025.3.2"])
env=dict(os.environ,PYTHONPATH=str(deps),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2",
         USE_TF="0",USE_FLAX="0",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
env.pop("SSL_CACHE",None)
''')
cell('''# 内嵌运行包，仅含 Python 源码
source=base64.b64decode("'''+payload+'''")
with zipfile.ZipFile(io.BytesIO(source)) as z:z.extractall(work)
def launch(stage,*flags):
    import uuid
    dest=root/"runs"/(stage+"-"+uuid.uuid4().hex[:10])
    settings=env.copy()
    if stage=="formal": settings["SSL_CACHE"]=str(root/"resume-v101")
    print("运行目录",dest.name,flush=True)
    result=subprocess.run([sys.executable,"-B","-s","-u","-m","src.models.pretrained","--device","cuda",
        "--weights",str(root/"weights"),"--data",str(data),"--output",str(dest),*flags],cwd=work,env=settings)
    result.check_returncode()
    report=json.loads((dest/"receipt.json").read_text())
    assert report["exit_code"]==0 and not any(report["overlaps"].values())
    print(stage,report["pids"],report["samples"],report["folds"],report["overlaps"])
    return dest,report
launch("smoke","--smoke","--tiny")
launch("preflight","--preflight")
print("环境、五折、原始 PCM 通过")
''')
cell('''
# 正式运行。自动下载并检查 3 组权重，M8 复用 M7 表征
dest,report=launch("formal")
assert report["pcm_verified"]==3542 and report["pids"]==46
print(report["completed_folds"])
print("配对比较",len(report["differences"]))
''')
cell('''
import matplotlib.pyplot as plt
scores={r["model"]:r["value"]*100 for r in report["metrics"]}
fig,ax=plt.subplots(figsize=(8,4.4))
bars=ax.barh(["M1 DSP","M5 Wav2Vec2","M6 HuBERT","M7 WavLM","M8 WavLM + DSP"],
             [scores[k] for k in ("m1_comb_37","m5","m6","m7","m8")],color=["#67788c"]+["#236e94"]*3+["#138475"])
ax.invert_yaxis()
ax.bar_label(bars,fmt="%.2f%%",padding=4)
ax.axvline(50,ls="--",color="#ca8035")
ax.set(xlim=(0,110),xticks=range(0,101,20),xlabel="Balanced accuracy (%)",title="TAME Pain    /    NRS >= 4    /    46 speakers, 5 folds")
fig.tight_layout()
fig.savefig(dest/"BA.png",dpi=200)
plt.show()
print("仅回传聚合回执",dest.name+"/receipt.json")
if MODE=="hosted":
    from google.colab import files
    files.download(str(dest/"receipt.json"))
''')
nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
for c in cells[1:]:compile(''.join(c['source']),'cell','exec')
(base/'TAME_SSL_Colab.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
with zipfile.ZipFile(buf) as z:z.extractall("outputs/colab-test")
