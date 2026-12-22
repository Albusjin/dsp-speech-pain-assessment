"""Standalone CPU launcher. Uses system Python with isolated project-local wheels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

APP = Path(__file__).resolve().parent
ROOT = APP.parent
NAME = "tame-fusion-1.0.0"
FILES = ["manifest_tame.csv","derived/tame_v1/16k_full/features.parquet","dev_pids.txt"]
REF = json.loads((APP/"src/models/fusion_ref.json").read_text())


def ensure(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs(cache):
    for key,h in REF["cache"].items():
        p = cache/(key+"_layers_L0_L12.npz")
        ensure(p.is_file() and digest(p)==h, "missing_or_changed_"+p.name)
    data = ROOT/"inputs/tame-frozen-v1"
    if all((data/n).is_file() and digest(data/n)==h for n,h in zip(FILES,REF["inputs"])):
        return data
    data = APP/"frozen"
    ensure(data.resolve()==data,"redirected_data")
    with zipfile.ZipFile(ROOT/"fusion-inputs-private-v1.zip") as z:
        for name,h in zip(FILES,REF["inputs"]):
            dest = data/name
            ensure(dest.resolve()==dest, "redirected_input")
            buf = z.read(name)
            ensure(hashlib.sha256(buf).hexdigest()==h,"invalid_private_input")
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                with dest.open("xb") as stream:
                    stream.write(buf)
            ensure(digest(dest)==h,"changed_private_input")
    return data


def setup(env):
    ensure((3,10)<=sys.version_info[:2]<=(3,13),"use_system_python_3.10_to_3.13")
    ensure(Path(sys.executable).resolve().is_relative_to(Path("/usr")) and sys.flags.isolated
           and sys.flags.no_site and sys.dont_write_bytecode, "use_system_python_-I_-B_-S")
    deps = APP/("cpu-deps-"+sys.implementation.cache_tag)
    ensure(deps.resolve()==deps,"redirected_deps")
    key = digest(APP/"requirements.txt")
    if not deps.exists():
        pip = ROOT/".install_tools/pip.pyz"
        ensure(pip.resolve()==pip and pip.is_file(),"need_project_pip.pyz")
        tmp = Path(tempfile.mkdtemp(prefix="install-",dir=APP))
        cmd = [sys.executable,"-I","-B","-S",str(pip),"--isolated","--no-cache-dir",
               "install","--no-compile","--only-binary=:all:","--target",str(tmp),
               "-r",str(APP/"requirements.txt")]
        if (APP/"wheels").is_dir():
            cmd.extend(["--no-index","--find-links",str(APP/"wheels")])
        subprocess.run(cmd,check=True,env=env)
        ensure(not any(p.name.startswith(("torch","nvidia","triton")) for p in tmp.iterdir()),"unexpected_cuda")
        (tmp/".ready").write_text(key)
        tmp.rename(deps)
    ensure((deps/".ready").read_text()==key,"deps_mismatch")
    return deps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-test",action="store_true")
    parser.add_argument("--workers",type=int,choices=range(1,9),default=2)
    parser.add_argument("--cache",type=Path,default=ROOT)
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(APP)
    if not args.local_test:
        ensure(APP==ROOT/NAME and Path(__file__).absolute()==APP/"start.py","unexpected_app_path")
    runs = APP/"runs"
    ensure(runs.resolve()==runs, "redirected_runs")
    runs.mkdir(exist_ok=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1",
               TMPDIR=str(runs),XDG_CACHE_HOME=str(runs),PYTHONDONTWRITEBYTECODE="1")
    info = dict(package=NAME,step="files",exit_code=1,local_test=args.local_test)
    def save():
        (runs/"launcher.json").write_text(json.dumps(info,indent=2))
    try:
        import contextlib
        with contextlib.ExitStack() as stack:
            if sys.platform.startswith("linux"):
                import fcntl
                lock=stack.enter_context((runs/".lock").open("a"))
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    info["busy"]=True
                    raise
            for path,h in json.loads((APP/"files.json").read_text()).items():
                ensure(digest(APP/path)==h,"package_mismatch")
            command = [sys.executable,"-I","-B"]
            if args.local_test:
                paths=[str(APP)]
            else:
                info["step"]="inputs"
                data=check_inputs(args.cache)
                info["step"]="environment"
                deps=setup(env)
                command.append("-S")
                paths=[str(APP),str(deps)]
            command += ["-c","import sys,runpy;sys.path[:0]="+repr(paths)+
                        ";runpy.run_module('src.models.fusion',run_name='__main__')"]
            def stage(name,extra):
                info["step"]=name
                save()
                dest=runs/name
                ensure(dest.resolve()==dest,"redirected_stage")
                print("Starting",name,flush=True)
                subprocess.run(command+["--output",str(dest),"--workers",str(args.workers)]+extra,
                               env=env,check=True)
                report=json.loads((dest/"receipt.json").read_text())
                ensure(report["stage"]==name and report["exit_code"]==0 and report["step"]=="complete","stage_failed")
                info[name]=digest(dest/"receipt.json")
            if not args.local_test:
                common=["--cache",str(args.cache),"--data",str(data)]
                stage("preflight",common+["--preflight"])
            stage("smoke",["--smoke"])
            if not args.local_test:
                stage("formal",common)
                print("Return runs/formal/receipt.json only")
            info.update(step="complete",exit_code=0)
    except Exception as exc:
        info["error_type"]=type(exc).__name__
        if isinstance(exc,RuntimeError):
            info["error"]=str(exc)
        raise
    finally:
        if not info.get("busy"):
            save()


if __name__=="__main__":
    main()
