"""One bounded V9 hot-control run. CPU corpus identity, checkpoint and active-time accounting."""
import argparse
import contextlib
import time
import numpy as np
import torch
from common import *
from field import Field
from hot import Scenes,audit
from kernel_clock import KernelClock
from telemetry import Meter


def merit(a):
    g=a["all"]
    return (.10*g["gain_p90"]+.06*g["gain_max"]+.12*max(0,.6-a["min_K4_ratio"])+
            .40*a["K4_fails"]/max(1,a["eligible"])+.025*a["octave_excess_p90_db"]+
            .008*a["octave_excess_worst_db"]+.45*a["new_ripple"]+.30*g["compression_over_3db_fraction"])


def global_guards(a,b):
    return dict(peak=a["played"]["peak"]<=max(.98,b["played"]["peak"]*1.035),
                sealed_peak=a["sealed"]["peak"]<=max(.99,b["sealed"]["peak"]*1.035),
                K4=a["min_K4_ratio"]>=min(.60,b["min_K4_ratio"])-.028,
                K4_count=a["K4_fails"]<=b["K4_fails"]+1,
                gain=a["all"]["gain_p90"]<=b["all"]["gain_p90"]+.16,
                amplitude_modulation=a["new_ripple"]<=b["new_ripple"]+.018,
                octave=a["octave_excess_worst_db"]<=b["octave_excess_worst_db"]+.55,
                strength=a["median_tv"]>=.72*b["median_tv"])


def fingerprint():
    paths=[read(SEAL)["manifest_sha256"]]
    return dict(manifest=paths[0],exciter=sha(CORE/"exciter.c"),kernel=sha(CORE/"bridge_step.h"),
                prep=sha(CORE/"bridge.c"),loss=sha(HERE/"hot.py"),trainer=sha(HERE/"train_hot.py"),
                adjoint=sha(DEST/"ADJOINT.json"),bake=sha(HERE/"field.py"))


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,default=DEST/"run-01")
    p.add_argument("--pilot-only",action="store_true");p.add_argument("--resume",action="store_true")
    args=p.parse_args();run=args.run;lock=run/"HOT.lock"
    if lock.exists() or (run/"SELECTION.json").exists():raise RuntimeError("Active or completed hot learner exists")
    lock.write_text(str(os.getpid()));torch.set_num_threads(2);torch.manual_seed(9011)
    meter=Meter();clock=KernelClock();torch.cuda.reset_peak_memory_stats()
    doc=read(run/"preburn-register/FIT.json");body=read(run/"BODY.json")
    secured=Path(doc["checkpoint"]);sig=fingerprint()
    if sha(secured)!=doc["checkpoint_sha256"] or not read(DEST/"ADJOINT.json")["passed"]:raise RuntimeError("Gate mismatch")
    ck=torch.load(secured,weights_only=False,map_location="cpu")
    model=Field();model.load_state_dict(ck["model"]);model.requires_grad_(False);model.hot.requires_grad_(True)
    warm=Field().requires_grad_(False);device="cuda";rng=np.random.default_rng(19382)
    state=run/"hot-latest.pt";resume=None
    if args.resume:
        resume=torch.load(state,weights_only=False,map_location="cpu")
        if resume["identity"]!=sig:
            predecessor=dict(sig,trainer=sha(run/"pilot-policy/train_hot.py"))
            if (resume["identity"]!=predecessor or resume["step"]!=5 or
                    read(run/"STATUS.json")["status"]!="hot-pilot-passed" or not read(run/"HOT_PILOT.json")["passed"]):
                raise RuntimeError("Cannot resume altered source/loss")
            save(run/"POLICY_TRANSITION.json",dict(prior=predecessor,current=sig,retained="step 5; AdamW, RNG, all six heads, Q12 bake, objective, clock",
                 policy="Evaluate one physically masked damped least-squares candidate after three rolling checks. Global and neighboring guards can independently reject it."))
        model.load_state_dict(resume["model"]);rng.bit_generator.state=resume["random"]
    elif state.exists():raise RuntimeError("Use --resume for this known lineage")
    active=resume["cuda_seconds"] if resume else body["active_seconds_total"]
    wall_start=time.monotonic();previous_wall=resume["wall_seconds"] if resume else 0.
    def elapsed():return previous_wall+time.monotonic()-wall_start
    def packed(split,count,hops,epoch=0):
        cpu=Field().requires_grad_(False);cpu.load_state_dict({k:v.detach().cpu() for k,v in model.state_dict().items()})
        return Scenes(run,cpu,warm,split,count,hops,epoch)
    def timed(f,*a,**kw):
        nonlocal active
        clock.begin();begin=time.monotonic()
        try:result=f(*a,**kw);torch.cuda.synchronize()
        finally:
            d=clock.end();active+=d
        return result,d,time.monotonic()-begin
    try:
        train=packed("train",224,384);test=packed("val",48,512)
        model=model.to(device);opt=torch.optim.AdamW([model.hot],lr=.012,betas=(.8,.98),weight_decay=.001)
        if resume:opt.load_state_dict(resume["optimizer"])
        history=resume["history"] if resume else []
        step=resume["step"] if resume else 0;best=resume["best"] if resume else None
        traces=[];batches=[];seen=set(resume["seen"] if resume else ());diagnostic={}
        base=read(run/"HOT_BASE.json") if resume else timed(audit,test,model)[0]
        if not resume:save(run/"HOT_BASE.json",base)
        checkstats=[];long=None;last=None
        def snapshot(store,tag):
            folder=run/tag;folder.mkdir(exist_ok=True);wt=folder/"checkpoint.pt"
            save(wt,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,base=doc["checkpoint_sha256"],
                         phase="closed-loop-BPTT",cuda_seconds=active,productive_wall=elapsed()))
            return dict(directory=str(folder),selected_step=step,checkpoint=str(wt),checkpoint_sha256=sha(wt),
                        weights=model.export(folder),validation=store,guards=global_guards(store,base),merit=merit(store),
                        wall_minutes=elapsed()/60,cuda_seconds=active)
        if best is None:
            best=snapshot(base,"hot-000000");history.append(best)
        def durable(status):
            save(state,dict(identity=sig,step=step,model=model.state_dict(),optimizer=opt.state_dict(),wall_seconds=elapsed(),
                            cuda_seconds=active,best=best,history=history,seen=sorted(seen),random=rng.bit_generator.state,
                            configuration=diagnostic.get("chosen")))
            save(run/"STATUS.json",dict(status=status,step=step,selected=best["selected_step"],cuda_seconds=active,
                 productive_wall_minutes=elapsed()/60,checks=len(history),recent=last,gpu=meter.report(),pid=os.getpid()))
        def trial(ids,do_step,scenes):
            opt.zero_grad(set_to_none=True)
            loss,z=scenes.measure(model,ids)
            field=model.hot.tanh()
            objective=loss+.012*field.square().mean()+.004*field.diff(dim=0).square().mean()
            objective.backward();grad=torch.nn.utils.clip_grad_norm_([model.hot],.75)
            if not torch.isfinite(grad) or not torch.isfinite(objective):raise FloatingPointError("Invalid recurrent gradient")
            if do_step:opt.step()
            return float(objective.detach()),float(grad),float(z["peak"].max().detach())
        if not resume:
            # All configurations backpropagate through genuine distinct performances and both adjacent heads.
            # Kernels advance chronologically; shorter row groups spread more blocks across the 80 SMs.
            for batch,lanes in ((8,32),(64,32),(128,16),(128,4),(192,8)):
                os.environ["KN9_LANES"]=str(lanes);ids=np.arange(batch)
                result,gpu,wall=timed(trial,ids,False,train)
                row=dict(cases=batch,rows=2*batch,lanes=lanes,blocks=(2*batch+lanes-1)//lanes,
                         wall=wall,gpu=gpu,sample_seconds_per_wall_second=2*batch*train.hops*64/44100/wall,
                         gradient=result[1],peak=result[2],resources=meter.report())
                traces.append(row);print("GPU microbatch",row,flush=True)
            good=[r for r in traces if r["gradient"]>0 and np.isfinite(r["gradient"])]
            chosen=max(good,key=lambda r:r["sample_seconds_per_wall_second"])
            config=chosen["cases"],chosen["lanes"]
            save(run/"THROUGHPUT.json",dict(device=meter.report(),tests=traces,chosen=chosen,
                 measured="Two actual waveforms per distinct gesture; includes objective/backward; excludes one-time pose loading; no claimed occupancy."))
        else:config=resume["configuration"]
        batch,lanes=map(int,config);os.environ["KN9_LANES"]=str(lanes);diagnostic["chosen"]=config
        if not resume:
            # A short reversible numerical pilot precedes sustained training.
            for j in range(5):
                ids=rng.choice(len(train.ids),min(batch,len(train.ids)),replace=False)
                result,gpu,wall=timed(trial,ids,True,train);step+=1;seen.update(train.ids[i] for i in ids)
                batches.append((len(ids),train.hops,wall,gpu));print("hot pilot",step,result,flush=True)
            held=timed(audit,test,model)[0];pilot=snapshot(held,f"hot-pilot-{step:06d}")
            history.append(pilot)
            if all(pilot["guards"].values()) and pilot["merit"]<best["merit"]:best=pilot
            passed=all(np.isfinite(v) for v in result) and result[1]>0 and (pilot["guards"]["peak"] and pilot["guards"]["octave"])
            save(run/"HOT_PILOT.json",dict(passed=bool(passed),baseline=base,proposed=pilot,
                                          independent_full_audition=doc["checkpoint_sha256"],source=sig))
            if not passed:
                model.load_state_dict(torch.load(best["checkpoint"],map_location=device,weights_only=False)["model"])
                opt.state.clear();opt.param_groups[0]["lr"]*=.22
                # Fail closed on an actual nonfinite value; the protected acoustic checkpoint remains available.
                if not np.isfinite(result[0]) or not np.isfinite(result[1]):raise RuntimeError("Nonfinite pilot")
                for j in range(4):
                    ids=rng.choice(len(train.ids),min(batch,len(train.ids)),replace=False)
                    result,gpu,wall=timed(trial,ids,True,train);step+=1;seen.update(train.ids[i] for i in ids)
                held=timed(audit,test,model)[0];pilot=snapshot(held,f"hot-pilot-{step:06d}");history.append(pilot)
                passed=pilot["guards"]["peak"] and pilot["guards"]["octave"] and np.isfinite(result[1]) and result[1]>0
                save(run/"HOT_PILOT_RETRY.json",dict(passed=bool(passed),proposed=pilot))
                if not passed:durable("hot-pilot-held");return
            durable("hot-pilot-passed")
            if args.pilot_only:return
        last=history[-1];interval=11*60
        next_check=elapsed()+interval;last_notify=0;epoch=0;budget=120*60;hard=150*60
        print("Sustained stage admitted",dict(step=step,config=config,productive_target_min=120,max_min=150),flush=True)
        durable("training-hot")
        while elapsed()<budget and elapsed()<hard:
            if (run/"PAUSE").exists():durable("paused");return
            using_long=(step%7==6)
            if using_long and long is None:long=packed("train_long",40,1024,epoch)
            current=long if using_long else train
            take=min(24,batch,len(current.ids)) if using_long else min(batch,len(current.ids))
            ids=rng.choice(len(current.ids),take,replace=False)
            result,gpu,wall=timed(trial,ids,True,current)
            step+=1;seen.update(current.ids[i] for i in ids);batches.append((take,current.hops,wall,gpu))
            if elapsed()-last_notify>90:
                save(run/"HEARTBEAT.json",dict(step=step,productive_minutes=elapsed()/60,cuda_minutes=active/60,
                    objective=result[0],gradient=result[1],seen=len(seen),resources=meter.report()));last_notify=elapsed()
            if elapsed()<next_check:continue
            if epoch==2 and not (run/"MASKED_SOLVE.json").exists():
                from trust import masked_solve
                timed(masked_solve,train,test,model,opt,run,global_guards,step)
            held=timed(audit,test,model)[0]
            last=snapshot(held,f"hot-{step:06d}");history.append(last)
            if all(last["guards"].values()) and last["merit"]<best["merit"]-.001:best=last
            if len(history)>=5 and not all(last["guards"].values()):
                # The whole-model checkpoint and the optimizer on which it was made travel together.
                restored=torch.load(best["checkpoint"],map_location=device,weights_only=False)
                model.load_state_dict(restored["model"]);opt.load_state_dict(restored["optimizer"])
                opt.param_groups[0]["lr"]*=.72
            if elapsed()>107*60 and elapsed()<120*60 and len(history)>=5 and best is last:
                prior=min(r["merit"] for r in history[:-2])
                if prior-best["merit"]>.018 and all(best["guards"].values()):budget=hard
            durable("training-hot");print("Rolling selection",step,best["selected_step"],held,flush=True)
            epoch+=1;del train,long
            train=packed("train",224,384,epoch);long=None;next_check+=interval
        held=timed(audit,test,model)[0];last=snapshot(held,f"hot-final-{step:06d}");history.append(last)
        if all(last["guards"].values()) and last["merit"]<best["merit"]-.001:best=last
        durable("completed-awaiting-native")
        save(run/"SELECTION.json",dict(**best,phase="V9 complete; independent native qualification pending",source=sig,
             training_steps_total=step,productive_wall_minutes=elapsed()/60,cuda_minutes=active/60,
             seen_train_ids=len(seen),history=[{k:r[k] for k in ("selected_step","merit","guards","wall_minutes")} for r in history],
             resources=meter.report(),exact_clip_seconds=sum(2*n*h*64/44100 for n,h,_,_ in batches),protected=doc["checkpoint_sha256"],
             sealed_training_only=True,limits="Exact hot BPTT spans 384 hops normally or 1024 on long pairs. Native mixed stereo and larger held atlas own final election."))
    finally:
        meter.stop();lock.unlink(missing_ok=True)


if __name__=="__main__":main()
