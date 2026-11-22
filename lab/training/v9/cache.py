"""Cache original, force-matched full-history modal readouts at four played windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import *
from physical import controls,trace,helpers
from stored_npz import fields
from teacher_levels import TeacherLevelSurface

WINDOW=6144
HOPS=WINDOW//64
KEYS=("controls","u","target","gate","strike","clip_id","variant","forge_specimen","forge_offset","landmark")
LEVEL=None


def init():
    global LEVEL
    torch.set_num_threads(1)
    LEVEL=TeacherLevelSurface()


def jobs(count,held):
    doc=read(SEAL);manifest=Path(doc["manifest_path"])
    if sha(manifest)!=doc["manifest_sha256"]:raise ValueError("Sealed manifest changed")
    m=read(manifest);out=[]
    rng=np.random.default_rng(900077)
    for split,max_rows in (("train",count),("train_long",max(12,count//4)),("val",held),("val_long",max(6,held//4))):
        candidates={}
        for sh in m["splits"][split]["shards"]:
            p=manifest.parent/sh["path"]; data=fields(p,("controls","forge_specimen","landmark","variant"))
            c=data["controls"]
            good=(c[:,:,2].max(1)<=32.001/127)&(np.ptp(c[:,:,4],axis=1)<.01)
            for i in np.flatnonzero(good):
                tag=(str(data["landmark"][i]),int(data["forge_specimen"][i]),str(data["variant"][i]))
                candidates.setdefault(tag,[]).append((str(p),int(i),split))
        keys=list(candidates);rng.shuffle(keys)
        for k in keys:rng.shuffle(candidates[k])
        rows=[]
        while len(rows)<max_rows and keys:
            for key in keys:
                if candidates[key] and len(rows)<max_rows:rows.append(candidates[key].pop())
            keys=[k for k in keys if candidates[k]]
            rng.shuffle(keys)
        out.extend(rows)
    return out


def extract(item):
    directory,force_kind,job=item;p,i,split=job;d=fields(Path(p),KEYS)
    cid=str(d["clip_id"][i]); dest=Path(directory)/f"{cid}.npz"
    c=d["controls"][i].copy();u=d["u"][i];y=d["target"][i];gate=d["gate"][i]
    true_k3=float(c[:,2].max()*127);c[:,2]=np.minimum(c[:,2],30/127)
    c[:,3]=np.clip(d["forge_specimen"][i]+d["forge_offset"][i],0,5)/5
    if force_kind=="played":
        from live_force import played
        u=played(c,gate,d["strike"][i])
    base,meta=controls(c);tape=trace(base,c,u)
    y=LEVEL(torch.tensor(y[None].copy()),torch.from_numpy(c[None,:,:2]))[0].numpy()[0]
    on=np.flatnonzero(gate>1.e-5)
    if not len(on):raise ValueError("Unplayed nominal source "+cid)
    a,b=int(on[0]),int(on[-1]);max_h=len(c)-HOPS
    starts=np.clip([max(0,a-2),(a+b-HOPS)//2,max(a,b-HOPS//4),b+max(6,min(130,(max_h-b)//2))],0,max_h)
    out={k:[] for k in ("c","b","m","x","y","ref","g","start")}
    for h in starts:
        ii=np.maximum(0,np.arange(h-1,h+HOPS));sl=slice(h*64,h*64+WINDOW)
        out["c"].append(c[ii]);out["m"].append(meta[ii]);out["b"].append(np.column_stack((base[ii,36:48],base[ii,48])))
        out["x"].append(tape[sl,:13]);out["ref"].append(tape[sl,13])
        out["y"].append(y[sl]);out["g"].append(gate[h:h+HOPS]);out["start"].append(h)
    np.savez(dest,**{k:np.array(v) for k,v in out.items()})
    return dict(id=cid,path=dest.name,input_force=force_kind,split=split,landmark=str(d["landmark"][i]),head=int(d["forge_specimen"][i]),
                kind=str(d["variant"][i]),source=str(p),source_row=i,source_samples=len(u),teacher_k3=true_k3,
                moving=bool(np.ptp(c[:,:2],axis=0).max()>.025),midi=round(69+12*np.log2(c[0,4]/440)))


def main():
    p=argparse.ArgumentParser();p.add_argument("--rows",type=int,default=960);p.add_argument("--held",type=int,default=96)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--out",type=Path,default=DEST/"cache")
    p.add_argument("--force",choices=("sealed","played"),default="sealed")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    init();helpers()
    if a.force=="played":
        from live_force import exciter
        exciter()
    plan=jobs(a.rows,a.held);start=time.monotonic()
    print("Preparing",len(plan),"sealed single-key performances",flush=True)
    output=[]
    with ProcessPoolExecutor(a.workers,initializer=init) as ex:
        for row in ex.map(extract,[(str(a.out),a.force,j) for j in plan],chunksize=4):
            output.append(row)
            if len(output)%100==0: print("cached",len(output),round(time.monotonic()-start,1),flush=True)
    save(a.out/"CACHE.json",dict(manifest=read(SEAL)["manifest_sha256"],rows=output,window=WINDOW,
        source_sha256={p.name:sha(p) for p in (HERE/"cache.py",HERE/"physical.py",HERE/"trace_readout.cpp",CORE/"bridge_step.h",
                                                 H2/"v7_atlas.h",HERE/"metadata.c",TEACH/"LEVEL_SURFACE.json",CORE/"exciter.c")},
        input_force=a.force,
        workers=a.workers,seconds=time.monotonic()-start))


if __name__=="__main__":main()
