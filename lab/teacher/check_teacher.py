"""Compile the original Faust body and desk; exercise one synthetic excitation in memory."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from atlas32_field import Field,OWNERS

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True,help="Fresh scratch directory for emitted C++ and native library")
    args=ap.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    faust=Path(shutil.which("faust") or "missing")
    if not faust.is_file():raise SystemExit("Faust 2.85.5 must be on PATH.")
    for name in ("body","studio"):
        subprocess.run([faust,"-lang","cpp","-double","-ftz","1","-I",HERE, "-o",out/(name+".generated.cpp"),HERE/(name+".dsp")],check=True)
    cxx=shutil.which("clang++") or shutil.which("g++")
    if not cxx:raise SystemExit("A C++17 compiler is required.")
    lib=out/("atlas.dll" if sys.platform=="win32" else "libatlas.so")
    subprocess.run([cxx,"-O2","-std=c++17","-ffp-contract=off","-shared","-fPIC",
        *(["-static"] if sys.platform=="win32" else []),"-I",out,"-I",HERE,"-I",faust.parent.parent/"include",
        HERE/"body.cpp",HERE/"recording.cpp","-o",lib],check=True)
    engine=ctypes.CDLL(str(lib))
    arr=np.ctypeslib.ndpointer(dtype="f4",flags="C")
    engine.kr_landmark.argtypes=[arr]*6+[ctypes.c_uint]+[arr]*4
    engine.kr_studio.argtypes=[arr]*5+[ctypes.c_uint,ctypes.c_float,arr]
    field=Field(HERE/"atlas.json",HERE/"physical_bank.json")
    clips=[]
    for name in ("glock","marimba","acoustic_guitar","flute","vowel"):
        n=260
        xy=field.centers[field.ids.index(name)];p=np.tile([*xy,30/127,0,220],(n,1)).astype("f4")
        theta,route=field.evaluate(p,0)
        shares=np.ascontiguousarray(route@OWNERS,"f4")
        picture=np.ascontiguousarray(shares@np.power(10.,np.array([-3,0,-3,3])/20),"f4")
        tuning=json.loads((HERE/"atlas32_tuning.json").read_text())["cents"]
        trim=np.full(n,tuning[name],"f4");gate=np.zeros(n,"f4");gate[:160]=.7
        strike=np.zeros(n,"f4");strike[0]=.7
        u=np.zeros(64*n,"f4");u[:100]=.035*np.exp(-np.arange(100)/16)
        u[:160*64]+=.002*xy[1]*np.sin(2*np.pi*220*np.arange(160*64)/44100)
        body=np.empty_like(u);charge=np.empty(n,"f4")
        if engine.kr_landmark(body,charge,u,p,gate,strike,n,np.ascontiguousarray(theta,"f4"),route,picture,trim):
            raise RuntimeError("Faust body rejected its controls")
        target=np.empty_like(u);close=np.empty_like(u);send=np.empty(n,"f4")
        if engine.kr_studio(target,close,send,body,p,n,1.,shares):raise RuntimeError("Desk rejected its controls")
        master=json.loads((HERE.parent/"PROVENANCE.json").read_text())["corpus"]["capture_gain"]
        peak=float(np.max(abs(target)))*master
        if not 0.<peak<1. or not np.all(np.isfinite(target)) or np.any(send):
            raise RuntimeError(f"{name} produced peak={peak:.5g}, send={np.max(abs(send)):.5g}")
        clips.append((name,peak))
    print("44.1 kHz output; clean chamber send is zero; scratch pulse/sine force",clips)


if __name__=="__main__":main()
