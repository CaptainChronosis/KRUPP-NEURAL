"""One deadline-limited, without-replacement supervised pass over the original Faust targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import math
import time
import numpy as np
import torch
from common import *
from field import Field
from stored_npz import fields
from physical import controls,motion
from played import frame
from render9 import render
from telemetry import Meter
from kernel_clock import KernelClock
from teacher_levels import TeacherLevelSurface
from codegen9 import native
from train_hot import global_guards,merit

REASON="internal: final operator-deadline Faust pass"


def digest_rows():
    stamp=read(SEAL);mf=Path(stamp["manifest_path"])
    if sha(mf)!=stamp["manifest_sha256"]:raise RuntimeError("Sealed manifest identity mismatch")
    return mf,read(mf)


def planned(mf,doc,splits,seen,seed):
    groups={};lookup={};rng=np.random.default_rng(seed)
    for fold in splits:
        for sh in doc["splits"][fold]["shards"]:
            p=mf.parent/sh["path"];c=fields(p,("clip_id",))["clip_id"]
            for i,name in enumerate(c):
                id_=str(name)
                if id_ in lookup:raise RuntimeError("Duplicate source identity")
                record=(id_,str(p),i,fold);lookup[id_]=record
                groups.setdefault((id_ in seen,fold),[]).append(record)
    batches=[]
    for visited in (False,True):
        part=[]
        for fold in splits:
            records=groups.get((visited,fold),[]);rng.shuffle(records)
            n=48 if fold.endswith("long") else 128
            part.extend(records[j:j+n] for j in range(0,len(records),n))
        rng.shuffle(part);batches.extend(part)
    return batches,lookup


def load_batch(records):
    rows=[]
    for id_,p,i,fold in records:
        d=fields(Path(p),("controls","u","target","forge_specimen","forge_offset"))
        c=d["controls"][i].copy();c[:,3]=np.clip(d["forge_specimen"][i]+d["forge_offset"][i],0,5)/5.
        b,m=controls(c)
        rows.append((c,b,m,motion(c),d["u"][i].copy(),d["target"][i].copy()))
    return [torch.from_numpy(np.stack(col)) for col in zip(*rows)]


def spectral_env(w,y):
    # Full performance from cold onset through its actual release, at original level.
    def features(a,n,hop):
        f=a.unfold(-1,n,hop)*torch.hann_window(n,device=a.device)
        p=torch.fft.rfft(f).abs()
        p=p.mean(-2)
        return torch.log1p(12*p/(p.mean(-1,keepdim=True)+1.e-5))
    shapes=[(features(w,n,n//2)-features(y,n,n//2)).abs().mean(-1) for n in (512,2048)]
    n=1024
    power=lambda a:10*(a.square().unfold(-1,n,n).mean(-1)+1.e-10).log10()
    a,b=power(w),power(y)
    use=(b>torch.maximum(b.amax(-1,keepdim=True)-55,torch.full_like(b[:,:1],-82)))
    env=((a-b).abs().clamp_max(45)*use).sum(-1)/use.sum(-1).clamp_min(1)
    lev=(10*(w.square().mean(-1)+1.e-10).log10()-10*(y.square().mean(-1)+1.e-10).log10()).abs()
    return torch.stack(shapes).mean(0),env,lev,w.abs().amax(-1)


def projection(model,baseline):
    with torch.no_grad():
        model.body_level.copy_(torch.clip(model.body_level,baseline["body_level"]-.022,baseline["body_level"]+.022))
        model.local.copy_(torch.clip(model.local,baseline["local"]-.048,baseline["local"]+.048))
        model.local[...,12].copy_(baseline["local"][...,12])


def forward(model,batch,level,runtime):
    c,b,m,mo,u,y=[a.cuda() for a in batch];f=frame(model,c,b,m,mo)
    on=torch.ones((*c.shape[:2],1),dtype=torch.uint8,device="cuda");reset=torch.zeros_like(on);reset[:,0]=1
    w=runtime(f.contiguous(),u[:,:,None].contiguous(),on,reset,seam=32)*1.365
    with torch.no_grad():goal=level(y,c[:,:,:2])[0]
    shape,env,lev,pk=spectral_env(w,goal)
    loss=(shape+.014*env+.012*lev+.25*(pk-.90).relu().square()).mean()
    return loss,(shape,env,lev,pk)


def body_sets():
    return {r["id"] for folder in ("cache","cache-played") for r in read(DEST/folder/"CACHE.json")["rows"] if r["split"].startswith("train")}


def main():
    p=argparse.ArgumentParser();p.add_argument("--deadline",required=True)
    args=p.parse_args();end=datetime.fromisoformat(args.deadline).timestamp()
    run=DEST/"run-01";mark=run/"PAUSE";lock=run/"HOT.lock"
    if lock.exists() or not mark.exists() or mark.read_text().strip()!=REASON or read(run/"STATUS.json")["status"]!="paused":
        raise RuntimeError("Only the operator-authorized transition from a fully saved learner is allowed")
    with lock.open("x") as f:f.write(str(os.getpid()))
    mark.unlink()
    start=time.monotonic();torch.set_num_threads(2);os.environ["KN9_LANES"]="8"
    state=torch.load(run/"broad-latest.pt",map_location="cpu",weights_only=False)
    sel=state["best"];inc=Path(sel["checkpoint"])
    if sha(inc)!=sel["checkpoint_sha256"]:raise RuntimeError("Lost selected incumbent")
    ck=torch.load(inc,map_location="cpu",weights_only=False)
    model=Field();model.load_state_dict(ck["model"]);model.cuda().requires_grad_(False)
    model.local.requires_grad_(True);model.body_level.requires_grad_(True)
    base={k:v.detach().clone() for k,v in model.state_dict().items() if k in ("body_level","local")}
    opt=torch.optim.AdamW([model.local,model.body_level],lr=.0009,weight_decay=0.)
    level=TeacherLevelSurface().cuda();clock=KernelClock();cuda_seconds=0.;meter=Meter()
    mf,doc=digest_rows();body=body_sets();hot=set(state["seen"]);previous=body|hot
    batches,sources=planned(mf,doc,("train","train_long"),previous,84201)
    eligible={r["id"] for r in read(DEST/"BROAD_SOURCES.json")["rows"] if r["split"].startswith("train")}
    used=set();samples=0;bcount=0;progress=[];stage=run/"faust-deadline";stage.mkdir(exist_ok=True)
    valplan,vl=planned(mf,doc,("val","val_long"),set(),5731)
    vrng=np.random.default_rng(723);vsets=[]
    for fold,n in (("val",48),("val_long",16)):
        ids=[r for r in vl.values() if r[3]==fold]
        vsets.append([ids[i] for i in vrng.choice(len(ids),n,replace=False)])
    val_data=[load_batch(a) for a in vsets]
    @torch.no_grad()
    def validate():
        parts=[forward(model,b,level,render)[1] for b in val_data]
        items=[torch.cat(v).cpu().numpy() for v in zip(*parts)]
        return {k:dict(mean=float(v.mean()),p90=float(np.percentile(v,90)),maximum=float(v.max()))
                for k,v in zip(("shape","envelope_db","absolute_db","peak"),items)}
    val_before=validate()
    def summary():
        s=state["step"]
        hot_draws=sum(192 if j<5 or j%7!=6 else 24 for j in range(s))
        n=len(sources);union=(body|hot|used)&sources.keys()
        full_sec=(27648*65536+5136*196608)/44100
        return dict(whole_train_rows=n,initial_body_unique=len(body),preceding_hot_unique=len(hot),body_plus_hot_unique=len(previous),
            total_source_unique=len(union),eligible_unique=len(set(union)&eligible),eligible_denominator=len(eligible),
            before_final_real_audio_target_unique=len(body),final_real_audio_target_unique=len(body|used),
            true_full_performance_supervised_this_phase=len(used),pitch_changing_or_other_previously_ineligible=len(used-eligible),
            partial_exposure_union_fraction=len(union)/n,full_original_sample_fraction_this_phase=samples/(44100*full_sec),
            body_source_draws=320*112,hot_source_draws=hot_draws,final_source_draws=len(used),
            cumulative_draws=320*112+hot_draws+len(used),performance_draw_equivalents=(320*112+hot_draws+len(used))/n,
            rendered_source_seconds_this_phase=samples/44100,complete_epoch_this_phase=(len(used)==n and samples==27648*65536+5136*196608),
            excluded_validation=True,source_views="Each sampled performance counts once per update. Paired heads and validation do not count. Body windows and shorter hot crops differ from full-length supervised performances.")
    def store(status):
        save(stage/"STATUS.json",dict(status=status,batches=bcount,pid=os.getpid(),deadline=args.deadline,
                  elapsed=time.monotonic()-start,cuda_seconds=cuda_seconds,counts=summary(),last=progress[-1] if progress else None))
    try:
        store("running");print("Full-Faust supervised pass",len(sources),"start-union",len(previous),"pid",os.getpid(),flush=True)
        workers=ThreadPoolExecutor(3)
        pending={j:workers.submit(load_batch,batches[j]) for j in range(min(3,len(batches)))}
        interrupted=False
        for j,records in enumerate(batches):
            if time.time()>end-10 or mark.exists():interrupted=True;break
            tick=time.monotonic();batch=pending.pop(j).result()
            if j+3<len(batches):pending[j+3]=workers.submit(load_batch,batches[j+3])
            clock.begin()
            try:
                opt.zero_grad(set_to_none=True)
                loss,z=forward(model,batch,level,render)
                trust=.1*(model.local-base["local"]).square().mean()+.1*(model.body_level-base["body_level"]).square().mean()
                (loss+trust).backward();g=torch.nn.utils.clip_grad_norm_([model.local,model.body_level],.4)
                if not torch.isfinite(g) or not torch.isfinite(loss):raise FloatingPointError("Nonfinite Faust supervisory gradient")
                opt.step();projection(model,base);torch.cuda.synchronize()
            finally:cuda_seconds+=clock.end()
            ids=[r[0] for r in records]
            if used.intersection(ids):raise RuntimeError("Course repeated a source")
            used.update(ids);samples+=batch[-1].numel();bcount+=1
            if bcount in (1,5) or bcount%20==0:
                progress.append(dict(batch=bcount,loss=float(loss),grad=float(g),duration=time.monotonic()-tick,seen=len(used),
                                     wall=time.monotonic()-start,cuda=cuda_seconds));store("running");print(progress[-1],flush=True)
        for job in pending.values():job.cancel()
        workers.shutdown(wait=True,cancel_futures=True)
        val_after=validate();folder=run/f"faust-shadow-{state['step']+bcount:06d}";folder.mkdir()
        wt=folder/"checkpoint.pt";save(wt,dict(model=model.state_dict(),optimizer=opt.state_dict(),selected_parent=sel["checkpoint_sha256"],
                 step=state["step"]+bcount,phase="original actual waveform full-length supervisory pass",cuda_seconds=state["cuda_seconds"]+cuda_seconds,
                 productive_wall=state["wall_seconds"]+time.monotonic()-start))
        heads=model.export(folder)
        trials=dict(corpus=doc.get("schema"),seal=read(SEAL)["manifest_sha256"],source_sha=sha(HERE/"deadline_pass.py"),counts=summary(),
             key=state["step"]+bcount,checkpoint=str(wt),checkpoint_sha256=sha(wt),weights=heads,incumbent=sel,
             before=val_before,after=val_after,validation_ids=[[r[0] for r in v] for v in vsets],wall=time.monotonic()-start,
             cuda=cuda_seconds,trained_fields="Only physical modal pickup and compact static level corrections. Frozen H2 network and hot control table. Original per-sample Faust targets, original force, note, controls, complete onset-to-tail waveform. Maximum signed raw pickup change .01344; static observation trim under .20dB per basis coefficient.",
             selected_rows=sorted(used),deadline_limited=interrupted,pause_requested=mark.exists(),gpu=meter.report())
        save(stage/"RESULT.json",trials);store("completed")
        print("Full-Faust completion",summary(),flush=True)
    finally:
        meter.stop();lock.unlink(missing_ok=True)


if __name__=="__main__":main()
