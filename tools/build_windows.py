"""Build the KRUPP-NEURAL V9 firmware and verify the published package digest."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {
    "cc":"clang.exe", "pi32v2/bin/ld":"pi32v2-ld.exe", "common/bin/objcopy":"llvm-objcopy.exe",
    "common/bin/objdump":"llvm-objdump.exe", "common/bin/llvm-ar":"llvm-ar.exe", "common/bin/llvm-link":"llvm-link.exe"
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_repo(repo, pin, target, overlay):
    target.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git","-C",repo,"archive","--format=tar",pin],stdout=stream,check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            archive.extractall(target,filter="data")
    shutil.copytree(overlay,target,dirs_exist_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fm1-base",type=Path,required=True)
    parser.add_argument("--felucca-bsp",type=Path,required=True)
    parser.add_argument("--toolchain",type=Path,required=True,help="JieLi 2.5.3 pi32 directory containing bin/clang.exe")
    args=parser.parse_args()
    meta=json.loads((ROOT/"FIRMWARE_SOURCE.json").read_text())
    for rel,expected in meta["files"].items():
        if digest(ROOT/rel)!=expected:
            raise SystemExit(f"Release source digest mismatch: {rel}")
    chain=args.toolchain.resolve()
    if digest(chain/"bin/clang.exe")!=meta["compiler_sha256"]:
        raise SystemExit("Expected JieLi Windows 2.5.3 pi32v2 compiler.")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.environ.update(PYTHONUTF8="1",X0X_FONTSET="terminus")
    # Create the two git snapshots inside the release root. The platform compiler
    # emits paths relative to the common root of firmware and platform.
    with tempfile.TemporaryDirectory(prefix="build-deps-",dir=ROOT) as temp:
        platform=Path(temp)/"fm1-base"
        deps=ROOT/"build-support"
        extract_repo(args.fm1_base,meta["platform"]["commit"],platform,deps/"platform-overrides")
        extract_repo(args.felucca_bsp,meta["bsp"]["commit"],platform/"bsp",deps/"bsp-overrides")
        sdk=deps/"sdk-resources"
        sys.path.insert(0,str(platform/"tools"))
        spec=importlib.util.spec_from_file_location("fm1_base_build",platform/"tools/build.py")
        upstream=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        def windows_tool(tool,*arguments):
            rel=[str(a.resolve().relative_to(upstream.ROOT)) if isinstance(a,Path) else str(a) for a in arguments]
            if tool=="cc":
                rel=["-target","pi32v2",*rel]
            result=subprocess.run([chain/"bin"/TOOLS[tool],*rel],cwd=upstream.ROOT,capture_output=True,
                                  text=True,encoding="utf-8",errors="replace")
            if result.stderr: sys.stderr.write(result.stderr)
            if result.returncode: raise SystemExit(result.stdout or f"{tool} failed")
            return result.stdout
        upstream.tc=windows_tool
        upstream.toolchain=lambda:chain
        upstream.use_docker=lambda:False
        app=ROOT/"firmware/source"
        sys.argv=[str(platform/"tools/build.py"),str(app),"--no-ble","--sdk",str(sdk),"--release",meta["version"]]
        result=upstream.main()
        if result not in (None,0):raise SystemExit(result)
    fw=app/"build"/("krupp-"+meta["version"]+".fwsc")
    actual=digest(fw)
    print(f"{actual}  {fw}")
    if actual!=meta["package_sha256"]:
        raise SystemExit("Build succeeded but differs from the release package.")


if __name__=="__main__":
    main()
