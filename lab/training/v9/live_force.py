"""Match the 7-bit held key, transient and deterministic noise seed of the V9 keyboard."""
import ctypes
from functools import lru_cache
import shutil
import subprocess
import numpy as np
from common import CORE,DEST,H2,PLATFORM,sha


@lru_cache
def exciter():
    stage=CORE
    dll=DEST/"build"/("live-"+sha(stage/"exciter.c")[:16]+".dll")
    if not dll.exists():
        subprocess.run([shutil.which("clang"),"-O2","-ffp-contract=off","-shared","-DKN9_EXCITER_HOST",
                        "-I",str(H2),"-I",str(PLATFORM),str(stage/"exciter.c"),"-o",str(dll)],check=True)
    lib=ctypes.CDLL(str(dll));p=np.ctypeslib.ndpointer(np.float32,flags="C");i=ctypes.c_uint
    lib.kr9_played_force.argtypes=[p,p,p,p,i,i,i]
    return lib


def played(c,g,s):
    keys=(69+12*np.log2(c[:,4]/440)).round().astype(int)
    if np.ptp(keys):raise ValueError("Expected single played key")
    held=0.;gate=np.zeros(len(g),"f4");strike=np.zeros_like(gate)
    for h in range(len(g)):
        if g[h]>0 and (not held or s[h]>0):
            held=np.round(127*(s[h] if s[h]>0 else g[h]))/127;strike[h]=held
        if g[h]<=0:held=0.
        gate[h]=held
    u=np.zeros(len(g)*64,"f4");on=np.flatnonzero(gate)
    if len(on):
        h=int(on[0]);seed=(0x42a151+int(keys[0])*0x9e3779b9)&0xffffffff
        exciter().kr9_played_force(u[h*64:],np.ascontiguousarray(c[h:],"f4"),gate[h:],strike[h:],len(g)-h,seed,0)
    return u
