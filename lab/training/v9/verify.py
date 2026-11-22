"""Finite-difference each new parameter, real staged C frame/control and closed-loop PCM."""
import ctypes
import shutil
import subprocess
import time
import numpy as np
import torch
from common import *
from field import Field
from physical import helpers,trace
from played import prepare_arrays,frame
from render9 import render
from codegen9 import native
from kernel_clock import KernelClock

DRIVER=r'''
#include "voices.c"
__declspec(dllexport) void direct(const float *c,float *out,int n,int half){
    kr_boot();KNBridge board;kn_bridge_reset_board(&board);
    for(int i=0;i<n;++i,c+=5,out+=68){
        kr_set_controls(c[0],c[1],c[2],c[3]);
        KNFrame body;float f[57];kr_bridge_frame(&banks[selected],c[4],&body,f);
        kn_bridge_prepare(f,c,half,out,out+53);kn_bridge_panel(&board,c[0],c[1],c[2],64,half);
        out[67]=board.retention;
    }
}
__declspec(dllexport) void packed(const float *f,const float *u,float *out,int h,int v,int half){
    KNBridge board;KNBridgeVoice voices[8];KNBridgeVoice *bank[8];kn_bridge_reset_board(&board);
    for(int i=0;i<v;++i){kn_bridge_reset_voice(&voices[i]);bank[i]=&voices[i];}
    int k=half?32:64;
    for(int i=0;i<h;++i,f+=53*v+15){
        const float *b=f+53*v,*drive[8];float src[8][64],dst[8][64],*ret[8];
        for(int slot=0;slot<v;++slot){
            kn_bridge_target_prepared(&voices[slot],f+53*slot,b,half);
            for(int j=0;j<k;++j)src[slot][j]=u[(i*k+j)*v+slot];
            drive[slot]=src[slot];ret[slot]=dst[slot];
        }
        kn_bridge_render(&board,bank,drive,ret,v,k,half,0);
        for(int j=0;j<k;++j){float s=0;for(int t=0;t<v;++t)s+=dst[t][j];out[k*i+j]=s;}
    }
}
'''


def build_stage(stage):
    folder=DEST/"build";folder.mkdir(parents=True,exist_ok=True)
    src=folder/"staged.c";src.write_text(DRIVER,encoding="ascii")
    sig=hashlib.sha256(b"".join(p.read_bytes() for p in [src,*sorted(p for p in stage.iterdir() if p.suffix in (".h",".inc",".c"))])).hexdigest()
    dest=folder/("staged-"+sig[:20]+".dll")
    if not dest.exists():
        subprocess.run([shutil.which("clang"),"-O2","-ffp-contract=off","-shared","-I",str(stage),
                    "-I",str(PLATFORM),str(src),str(stage/"krupp.c"),str(stage/"exciter.c"),str(stage/"bridge.c"),"-o",str(dest)],check=True)
    lib=ctypes.CDLL(str(dest));p=np.ctypeslib.ndpointer(np.float32,flags="C");i=ctypes.c_int
    lib.direct.argtypes=[p,p,i,i];lib.packed.argtypes=[p,p,p,i,i,i]
    return lib


def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1.e-12))


def verify():
    stage=Path(os.environ.get("KN9_VERIFY_STAGE",PROJECT/"verification/v9-endpoint/cap-0002-fixture/source"))
    model=Field();torch.manual_seed(911)
    # Match field.py main initialization exactly, including its MLP's consumed RNG.
    model=Field()
    with torch.no_grad():model.local.uniform_(-.1,.1);model.hot.uniform_(-.2,.2);model.register_trim.uniform_(-.3,.3)
    out=model.export(DEST/"gradient-fixture")
    if any(v!=sha(stage/n) for n,v in out.items()):raise ValueError("Staged fixture differs")
    lib=build_stage(stage);rng=np.random.default_rng(945);clock=KernelClock();start=time.monotonic()
    checks=[];moved=[]
    for voices,half in ((1,False),(3,True)):
        h=93;k=32 if half else 64;t=np.linspace(0,1,h);raw=[]
        for v in range(voices):
            c=np.column_stack((.45+.4*np.sin(4*t),.55+.4*np.cos(3*t),.56+.40*np.sin(t*5),
                               .43+.38*np.sin(4*t+.17),np.ones(h)*[330.,247.,392.][v])).astype("f4")
            base,meta,mo,taper=prepare_arrays(c,half)
            with torch.no_grad():p=frame(model,torch.tensor(c),torch.tensor(base),torch.tensor(meta),torch.tensor(mo),
                                          torch.tensor(taper)).numpy()
            actual=np.empty_like(p);lib.direct(c,actual,h,int(half));moved.append(float(np.abs(actual-p).max()))
            raw.append(p)
        f=np.ascontiguousarray(np.concatenate([x[:,:53] for x in raw]+[raw[0][:,53:]],axis=-1)[None])
        u=(rng.normal(0,.011,(1,h*k,voices))).astype("f4")
        on=np.ones((1,h,voices),"u1");reset=np.zeros_like(on);reset[:,0]=1
        actual=np.empty((1,h*k),"f4");lib.packed(f,u,actual,h,voices,int(half))
        tensor=lambda x:torch.as_tensor(x,device="cuda")
        fd=tensor(f.astype("f8")).requires_grad_();ud=tensor(u.astype("f8")).requires_grad_()
        clock.begin()
        pred=render(fd,ud,tensor(on),tensor(reset),half=half,seam=11)
        weights=rng.normal(0,1,pred.shape);weights[:,:int(h*k*.65)]=0
        (pred*tensor(weights)).sum().backward();pred=pred.detach().cpu().numpy()
        torch.cuda.synchronize();elapsed=clock.end()
        fs=f.astype("f8");us=u.astype("f8");groups={}
        for name,ids in (("pickup",[36,37]),("gain",[48]),("junction",[49]),("H2_observation",[51]),("reciprocal_port",[52]),
                         ("series",[53*voices+12]),("level",[53*voices+13]),("motion",[53*voices+14])):
            direction=np.zeros_like(fs)
            for idx in ids:direction[...,idx]=rng.normal(size=(1,h))*.1
            e=1.e-6
            plus=native(fs+e*direction,us,on,reset,half);minus=native(fs-e*direction,us,on,reset,half)
            numeric=float(((plus-minus)*weights).sum()/(2*e));analytic=float((fd.grad.cpu().numpy()*direction).sum())
            groups[name]=dict(relative=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1.e-9),
                              numerical=numeric,analytic=analytic)
        checks.append(dict(voices=voices,half=half,pcm_relative=relative(actual,pred),
                           max_pcm=float(np.abs(actual-pred).max()),derivatives=groups,active_seconds=elapsed))
    passed=(max(moved)<1.5e-4 and all(r["pcm_relative"]<.001 and max(g["relative"] for g in r["derivatives"].values())<.002
                                       for r in checks))
    doc=dict(passed=passed,fixtures=out,frame_max=moved,checks=checks,seconds=time.monotonic()-start,
             gpu_seconds=sum(r["active_seconds"] for r in checks),source={p.name:sha(p) for p in (
                 CORE/"bridge_step.h",CORE/"bridge.c",HERE/"bptt9.cu",HERE/"topology9.h",HERE/"verify.py")})
    save(DEST/"ADJOINT.json",doc);print(doc,flush=True);return passed


if __name__=="__main__":raise SystemExit(0 if verify() else 1)
