"""Specialize a reverse-mode VJP for the physical modal junction's exact scalar graph."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE = PROJECT / "source/v9"
DEST = PROJECT / "verification/v9-training"


def source_id(*names):
    paths = [CORE/"bridge_step.h", HERE/"topology9.h", *[HERE/n for n in names]]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def build(file, shared):
    directory = DEST / "build"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (Path(file).stem+"-"+source_id(file)[:18]+(".dll" if shared else ".exe"))
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            temp = Path(tmp)/target.name
            subprocess.run([shutil.which("clang++"), "-std=c++17", "-O2", "-ffp-contract=off",
                            "-static", *(["-shared"] if shared else []), "-I", str(CORE),
                            str(HERE/file), "-o", str(temp)], check=True)
            try:
                temp.rename(target)
            except FileExistsError:
                pass
    return target


@lru_cache
def graph(voices, half):
    data = subprocess.check_output([build("trace9.cpp",False),str(voices),str(int(half))],text=True)
    lines = data.splitlines()
    outputs = list(map(int,lines.pop().split()[1:]))
    nodes = []
    for line in lines:
        op,a,b,value = line.split()
        nodes.append((op,int(a),int(b),float(value)))
    return nodes,outputs


def device_step(voices, half, reverse):
    nodes, outputs = graph(voices,half)
    needed=set(outputs)
    for i in reversed(range(len(nodes))):
        op,a,b,_=nodes[i]
        if i in needed and op not in ("c","i"):
            needed.add(a)
            if op not in ("n","a","s","k"):
                needed.add(b)
    code=[]
    def ref(i):
        op,a,_,value=nodes[i]
        if op=="c": return f"T({value:.17g})"
        if op=="i": return f"x[{a}]"
        return f"z{i}"
    for i,(op,a,b,_) in enumerate(nodes):
        if i not in needed or op in ("c","i"):
            continue
        expr={"n":f"(-{ref(a)})","a":f"fabs({ref(a)})","s":f"sqrt({ref(a)})",
              "k":f"fmin(T(1),fmax(T(0),{ref(a)}))"}.get(op,f"({ref(a)} {op} {ref(b)})")
        code.append(f"const T z{i}={expr};")
    if not reverse:
        code.extend(f"y[{j}]={ref(i)};" for j,i in enumerate(outputs))
    else:
        terms={}
        def add(i,t):
            if nodes[i][0]!="c":
                terms.setdefault(i,[]).append(t)
        for j,i in enumerate(outputs):
            add(i,f"dy[{j}]")
        for i in reversed(range(len(nodes))):
            op,a,b,_=nodes[i]
            if op=="i":
                code.append(f"dx[{a}]=" + (" + ".join(terms[i]) if i in terms else "T(0)")+";")
                continue
            if i not in terms:continue
            g=f"d{i}"
            code.append(f"const T {g}=" + " + ".join(terms[i])+";")
            if op=="+":add(a,g);add(b,g)
            elif op=="-":add(a,g);add(b,f"(-{g})")
            elif op=="n":add(a,f"(-{g})")
            elif op=="a":add(a,f"({g}*(({ref(a)}>T(0))-({ref(a)}<T(0))))")
            elif op=="s":add(a,f"({ref(i)}>T(0)?{g}/(T(2)*{ref(i)}):T(0))")
            elif op=="k":add(a,f"(({ref(a)}>T(0) && {ref(a)}<T(1))?{g}:T(0))")
            elif op=="*":add(a,f"({g}*{ref(b)})");add(b,f"({g}*{ref(a)})")
            elif op=="/":add(a,f"({g}/{ref(b)})");add(b,f"(-{g}*{ref(i)}/{ref(b)})")
    name="backward_step(const T*x,const T*dy,T*dx)" if reverse else "forward_step(const T*x,T*y)"
    return "__device__ __forceinline__ void "+name+"{\n"+"\n".join(code)+"\n}"


@lru_cache
def native_library():
    lib=ctypes.CDLL(str(build("replay9.cpp",True)))
    byte=np.ctypeslib.ndpointer(np.uint8, flags="C")
    for typ,name,c in ((np.float32,"replay32",ctypes.c_float),(np.float64,"replay64",ctypes.c_double)):
        f=np.ctypeslib.ndpointer(typ,flags="C")
        fn=getattr(lib,name)
        fn.argtypes=[f,f,byte,byte,f,*([ctypes.c_int]*4),c]
        fn.restype=None
    return lib


def native(frames,drive,alive,resets,half=False,radiation=1.):
    b,h,p=frames.shape
    v=drive.shape[-1]
    k=32 if half else 64
    if p!=53*v+15 or drive.shape!=(b,h*k,v) or alive.shape!=(b,h,v) or resets.shape!=alive.shape:
        raise ValueError("Inconsistent native scene")
    y=np.empty((b,h*k),dtype=frames.dtype)
    fn=getattr(native_library(), {np.dtype("float32"):"replay32",np.dtype("float64"):"replay64"}[frames.dtype])
    fn(np.ascontiguousarray(frames),np.ascontiguousarray(drive,dtype=frames.dtype),
       np.ascontiguousarray(alive,dtype="u1"),np.ascontiguousarray(resets,dtype="u1"),y,b,h,v,int(half),radiation)
    return y


