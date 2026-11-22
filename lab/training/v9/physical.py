"""Read exact warm controls, trainable readout Jacobians and motion state."""
import ctypes
from functools import lru_cache
import hashlib
import shutil
import subprocess
import numpy as np
import torch
from common import CORE, HERE, DEST, H2, PROJECT, PLATFORM
from condition import warm


@lru_cache
def helpers():
    folder=DEST/"build";folder.mkdir(parents=True,exist_ok=True)
    s=(HERE/"metadata.c",HERE/"trace_readout.cpp",CORE/"bridge_step.h")
    sig=hashlib.sha256(b"".join(p.read_bytes() for p in s)).hexdigest()[:14]
    md=folder/f"meta-{sig}.dll"; tape=folder/f"trace-{sig}.dll"
    if not md.exists():
        subprocess.run([shutil.which("clang"),"-O2","-ffp-contract=off","-std=c11","-shared","-I",str(H2),
                        "-I",str(PLATFORM),str(s[0]),str(H2/"bridge.c"),str(H2/"exciter.c"),str(H2/"krupp.c"),"-o",str(md)],check=True)
    if not tape.exists():
        subprocess.run([shutil.which("clang++"),"-static","-O3","-ffp-contract=off","-std=c++17","-shared","-I",str(CORE),
                        str(s[1]),"-o",str(tape)],check=True)
    a=ctypes.CDLL(str(md));b=ctypes.CDLL(str(tape))
    arr=np.ctypeslib.ndpointer(np.float32,flags="C")
    a.meta.argtypes=[arr,arr,ctypes.c_int,ctypes.c_int]
    b.tap.argtypes=[arr,arr,arr,ctypes.c_int]
    return a,b


def controls(c,half=False):
    c=np.ascontiguousarray(c,"f4");base=warm(c[None],half)[0]
    meta=np.empty((len(c),16),"f4");helpers()[0].meta(c,meta,len(c),int(half))
    return base,meta


def motion(c,half=False):
    delta=np.max(np.abs(np.diff(c[:,:3],axis=0,prepend=c[:1,:3])),axis=-1)
    from scipy.signal import lfilter
    energy=lfilter([1.],[1.,-np.exp(-64/(.09*44100))],delta)
    z=np.clip((energy-.10)/.30,0,1); keep=1-.0002*z*z*(3-2*z)
    return (keep**(2 if half else 1)).astype("f4")


def nominal(base,c):
    if np.max(c[:,2])>30.0001/127:raise ValueError("Nominal trace requested above the physical branch")
    return np.column_stack((base[:,:51],np.ones((len(c),2)),base[:,51:],np.zeros(len(c)),np.ones(len(c)),motion(c))).astype("f4")


def trace(base,c,u):
    out=np.empty((len(u),14),"f4")
    helpers()[1].tap(nominal(base,c),np.ascontiguousarray(u,"f4"),out,len(c))
    return out
