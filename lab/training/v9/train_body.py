"""Train nominal V9 on the sealed Faust body, stopping on held performance plateaus."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import *
from field import Field
from readout_fit import CorpusWindows,loss,assess,WINDOW
from kernel_clock import KernelClock
from telemetry import Meter


def guards(now,ref):
    """Independent group guards retain shape/level headroom in all played windows."""
    a,b=now["groups"],ref["groups"]
    return dict(level=all(a[k]["level_mae"]<=b[k]["level_mae"]+.42 for k in b),
                shape=all(a[k]["shape"]<=b[k]["shape"]+.007 for k in b),
                peaks=a["all"]["peak"]<=max(.99,b["all"]["peak"]*1.04))


def merit(doc):
    a=doc["groups"];return a["all"]["shape"]+.012*a["all"]["level_mae"]+.005*a["release_windows"]["level_mae"]


def main():
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=2000);p.add_argument("--batch",type=int,default=112)
    p.add_argument("--out",type=Path,default=DEST/"run-01");p.add_argument("--cache",type=Path,default=DEST/"cache")
    p.add_argument("--played-cache",type=Path,default=DEST/"cache-played")
    args=p.parse_args();dest=args.out;dest.mkdir(parents=True,exist_ok=True)
    if (dest/"BODY.json").exists() or (dest/"BODY.lock").exists():raise RuntimeError("Completed or active body learner exists")
    if not read(DEST/"ADJOINT.json")["passed"]:raise ValueError("V9 grad proof required")
    (dest/"BODY.lock").write_text(str(os.getpid()))
    torch.manual_seed(902);np.random.seed(903);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats()
    meter=Meter();clock=KernelClock();device="cuda";active=read(DEST/"ADJOINT.json")["gpu_seconds"];t0=time.monotonic()
    rng=np.random.default_rng(913);model=Field().to(device)
    opt=torch.optim.AdamW([dict(params=model.generator.parameters(),lr=.0015),dict(params=[model.local],lr=.004)],
                          betas=(.9,.98),weight_decay=.0005)
    try:
        if read(args.played_cache/"CACHE.json")["source_sha256"]["exciter.c"]!=sha(CORE/"exciter.c"):
            raise RuntimeError("True instrument exciter differs from played-force corpus")
        dataset=CorpusWindows([args.cache,args.played_cache])
        clock.begin()
        sample=dataset.batch(np.arange(0,4*len(dataset.rows),max(1,len(dataset.rows)//37)))
        with torch.no_grad():
            initial=dataset.synth(model,sample);res=(initial-sample["ref"]).abs()
            parity=dict(max=float(res.max()),relative=float(res.norm()/sample["ref"].norm()))
        torch.cuda.synchronize();active+=clock.end()
        if parity["relative"]>.0003 or parity["max"]>.0003:raise RuntimeError("Causal readout mismatch "+str(parity))
        clock.begin();baseline=assess(dataset,model);torch.cuda.synchronize();active+=clock.end()
        save(dest/"NOMINAL_BASE.json",baseline)
        print("V9 readout tape parity",parity,"held baseline",baseline["groups"],flush=True)
        def checkpoint(step,report):
            folder=dest/f"body-{step:06d}";folder.mkdir(exist_ok=True)
            weights=folder/"checkpoint.pt"
            save(weights,dict(model=model.state_dict(),optimizer=opt.state_dict(),phase="body",step=step,active_seconds=active,
                              torch_rng=torch.get_rng_state(),numpy_state=rng.bit_generator.state))
            hashes=model.export(folder)
            data=dict(step=step,path=str(weights),checkpoint_sha256=sha(weights),export=hashes,groups=report["groups"],
                      guards=guards(report,baseline),merit=merit(report),active_seconds=active)
            save(folder/"SCORE.json",data);return data
        best=checkpoint(0,baseline);history=[best];seen=set()
        pools=[[i for i in dataset.training if dataset.rows[i]["input_force"]==name] for name in ("sealed","played")]
        orders=[np.array([],int),np.array([],int)];pointers=[0,0]
        measurements=[];unimproved=0;last_loss=0.;step=0;stamp=time.monotonic()
        for step in range(1,args.steps+1):
            ids=[]
            for n,pool in enumerate(pools):
                size=args.batch//2 if n==0 else args.batch-args.batch//2
                if pointers[n]+size>len(orders[n]):
                    orders[n]=rng.permutation(pool);pointers[n]=0
                ids.extend(orders[n][pointers[n]:pointers[n]+size].tolist());pointers[n]+=size
            rows=np.array(ids);seen.update(rows.tolist())
            sampleids=rows*4+rng.integers(0,4,size=len(rows))
            tick=time.monotonic();clock.begin()
            err,_,_,_=loss(dataset,model,sampleids)
            residual=(model.body_table()-model.original)/model.span
            regular=.002*residual.square().mean()+.003*model.local.square().mean()
            objective=err+regular;opt.zero_grad(set_to_none=True);objective.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
            if not torch.isfinite(grad):raise FloatingPointError("Nonfinite readout gradient")
            opt.step();torch.cuda.synchronize();seconds=clock.end();active+=seconds
            measurements.append((time.monotonic()-tick,seconds))
            last_loss=float(err.detach())
            if step in (1,20) or step%160==0 or step==args.steps:
                clock.begin();check=assess(dataset,model);torch.cuda.synchronize();active+=clock.end()
                picked=checkpoint(step,check);history.append(picked)
                if all(picked["guards"].values()) and picked["merit"]<best["merit"]-1.e-4:
                    best=picked;unimproved=0
                elif step>=160:unimproved+=1
                stats=dict(status="training-nominal",step=step,best=best["step"],active_seconds=active,
                           wall_seconds=time.monotonic()-t0,consumed_rows=len(seen),loss=last_loss,gradient=float(grad),
                           all=check["groups"]["all"],gpu=meter.report())
                save(dest/"STATUS.json",stats)
                print(json.dumps(stats),flush=True)
                if step>=640 and unimproved>=4:break
            if active>=540 or time.monotonic()-t0>=900:break
        elapsed=time.monotonic()-stamp
        record=dict(status="completed-nominal",fresh_optimizer=True,trained_step=step,selected=best,history=history,
                    active_seconds_total=active,original_source_rows=len(dataset.training),original_validation_rows=len(dataset.validation),
                    observed_unique_rows=len(seen),unique_gestures_per_step=args.batch,window_samples=WINDOW,windows_per_gesture=4,
                    scored_clip_seconds=step*args.batch*WINDOW/44100,nominal_fit_seconds=elapsed,data_upload_seconds=dataset.upload_seconds,
                    end_to_end_clip_seconds_per_wall_second=step*args.batch*WINDOW/44100/(time.monotonic()-t0),
                    update_clip_seconds_per_wall_second=step*args.batch*WINDOW/44100/sum(t[0] for t in measurements),
                    median_gpu_ms_per_step=float(1000*np.median([r[1] for r in measurements])),
                    gpu=meter.report(),tape_fidelity=parity,manifest=read(SEAL)["manifest_sha256"])
        save(dest/"BODY.json",record);save(dest/"STATUS.json",dict(status="nominal-complete",active_seconds=active,
             selected_body=best["step"],last=step));print("Selected body",best["step"],"active seconds",active,flush=True)
    finally:
        meter.stop();(dest/"BODY.lock").unlink(missing_ok=True)


if __name__=="__main__":main()
