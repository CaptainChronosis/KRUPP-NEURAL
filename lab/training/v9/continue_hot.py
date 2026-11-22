"""Generalization recovery for the same V9 run, including original epochs and CUDA time."""
import time
import argparse
import numpy as np
import torch
from common import *
from field import Field
from hot import Scenes,audit
from kernel_clock import KernelClock
from telemetry import Meter
from train_hot import global_guards,merit,fingerprint
from trust import masked_solve

PAUSE_REASON="internal: two held cohorts rejected; rotate full sealed training sources"
SPARSE_REASON="internal: continue same optimizer at sparse natural checkpoint"


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--sparse",action="store_true")
    sparse=parser.parse_args().sparse
    run=DEST/"run-01";old=run/"hot-latest.pt";latest=run/"broad-latest.pt"
    marker=run/"PAUSE";lock=run/"HOT.lock"
    if (run/"SELECTION.json").exists() or lock.exists():raise RuntimeError("A learner or final election already exists")
    if marker.exists() and marker.read_text().strip()!=(SPARSE_REASON if sparse else PAUSE_REASON):raise RuntimeError("Operator pause is still active")
    state=torch.load(latest if latest.exists() else old,map_location="cpu",weights_only=False)
    previous=run/"pre-cohort-policy";sig=fingerprint()
    sig.update(supervisor=sha(HERE/"continue_hot.py"),sources=sha(DEST/"BROAD_SOURCES.json"),solver=sha(HERE/"trust.py"))
    transition=False
    if sparse:sig["validation"]=sha(HERE/"final_elect.py")
    if latest.exists():
        if state["identity"]!=sig:
            oldsig=dict(sig,supervisor=sha(run/"pre-sparse-policy/continue_hot.py"));oldsig.pop("validation",None)
            if not sparse or state["identity"]!=oldsig or not marker.exists() or read(run/"STATUS.json")["status"]!="paused":
                raise RuntimeError("Broad resume identity mismatch")
            transition=True
            save(run/"SPARSE_POLICY.json",dict(original_learner=oldsig,continued=sig,cumulative_step=state["step"],
                 saved_optimizer_and_rng=sha(latest),productive_seconds_inherited=state["wall_seconds"],cuda_seconds_inherited=state["cuda_seconds"],
                 policy="One optimization process. Same AdamW, exact field, RNG, short/long cohort seeds and within-cohort position. Complete updates only. Numeric checks at 30 productive minutes, no intermediate audio. Two disjoint held suites confirm election. Stop on measured plateau or clean multiple coverage, max 240 aggregate productive minutes."))
        starting=state;origin=state["origin"]
    else:
        predecessor=fingerprint();predecessor["loss"]=sha(previous/"hot.py");predecessor["trainer"]=sha(previous/"train_hot.py")
        if state["identity"]!=predecessor or read(run/"STATUS.json")["status"]!="paused":
            raise RuntimeError("Must start from the stopped, fingerprinted preceding learner")
        if len(state["history"])<4 or any(all(r["guards"].values()) for r in state["history"][-2:]):
            raise RuntimeError("Need two independent training-source cohorts with rejected held gates")
        selected=state["best"]
        if sha(selected["checkpoint"])!=selected["checkpoint_sha256"]:raise RuntimeError("Incumbent checkpoint mismatch")
        starting=torch.load(selected["checkpoint"],map_location="cpu",weights_only=False)
        origin=selected["checkpoint_sha256"]
        save(run/"BROAD_POLICY.json",dict(predecessor=predecessor,identity=sig,accepted_input=selected["checkpoint"],origin=origin,
             branch_after_global_step=state["step"],inherited_cuda_seconds=state["cuda_seconds"],inherited_wall_seconds=state["wall_seconds"],
             admission="Two consecutive rejected held checks from distinct short-gesture source cohorts. Resume incumbent with its own optimizer; carry forward total elapsed time and sample RNG.",
             change="30,304 single-key original training performances eligible. Reference source index at header hash. Replace each short cohort after 48 gradient updates, each long cohort after 144. Project the physical hot table within +/-0.26 of accepted values, lower LR sixfold and add proximal regularization. Cached dry controls and objective are the same as before.",
             immutable=("32-source base, register, native exciter, +6dB output stage, original training and evaluation folds")))
    with lock.open("x") as handle:handle.write(str(os.getpid()))
    if marker.exists():marker.unlink()
    torch.manual_seed(9011);torch.set_num_threads(2)
    meter=Meter();clock=KernelClock();torch.cuda.reset_peak_memory_stats()
    wall0=time.monotonic();elapsed=lambda:state["wall_seconds"]+time.monotonic()-wall0
    active=float(state["cuda_seconds"])
    def timed(f,*args):
        nonlocal active
        clock.begin()
        try:
            result=f(*args);torch.cuda.synchronize()
        finally:active+=clock.end()
        return result
    model=Field();model.load_state_dict(starting["model"]);model.requires_grad_(False)
    model.hot.requires_grad_(True);model.cuda()
    opt=torch.optim.AdamW([model.hot],lr=.0018,betas=(.8,.98),weight_decay=.001)
    opt.load_state_dict(starting["optimizer"])
    if not latest.exists():opt.param_groups[0]["lr"]=.0018
    rng=np.random.default_rng();rng.bit_generator.state=state["random"]
    ids_seen=set(state["seen"]);history=state["history"];best=state["best"];step=state["step"]
    base=read(run/"HOT_BASE.json");origin_ck=read(run/"preburn-register/FIT.json")["checkpoint_sha256"]
    corpus=read(DEST/"BROAD_SOURCES.json");warm=Field().requires_grad_(False)
    static=Field().requires_grad_(False)
    static.load_state_dict(torch.load(run/"preburn-register/checkpoint.pt",weights_only=False,map_location="cpu")["model"])
    def pack(fold,count,hops,epoch):
        return Scenes(run,static,warm,fold,count,hops,epoch,
                      source_rows=corpus["rows"] if fold.startswith("train") else None)
    def model_in(tag):
        return torch.load(tag["checkpoint"],map_location="cuda",weights_only=False)
    anchor=model_in(best)["model"]["hot"].tanh().detach()
    lr_start=.0018
    def update(batch,which):
        opt.zero_grad(set_to_none=True)
        acoustic,g=which.measure(model,batch)
        z=model.hot.tanh();d=z-anchor
        reg=.012*z.square().mean()+.004*z.diff(dim=0).square().mean()+.20*d.square().mean()+.025*d.square().max()
        loss=acoustic+reg;loss.backward()
        grad=torch.nn.utils.clip_grad_norm_([model.hot],.65)
        if not torch.isfinite(grad) or not torch.isfinite(loss):raise FloatingPointError("Nonfinite V9 cohort gradient")
        opt.step()
        with torch.no_grad():
            projected=torch.clip(model.hot.tanh(),anchor-.26,anchor+.26).clamp(-.99975,.99975)
            model.hot.copy_(torch.atanh(projected))
        return float(loss.detach()),float(grad)
    last=None;last_notify=0;counts=state.get("sample_seconds",0.);epoch=state.get("source_epoch",61)
    next_check=state.get("next_check",elapsed()+11*60)
    budget=state.get("budget",120*60);common=state.get("since_refresh",0)
    interval=30*60 if sparse else 11*60
    hard=(240 if sparse else 150)*60
    if sparse:
        budget=hard
        if transition:next_check=elapsed()+interval
    sparse_rows=state.get("sparse_rows",[]);stop_reason=""
    exposures=state.get("conservative_exposures",{k:1 for k in ids_seen}) if sparse else {}
    eligible_ids={r["id"] for r in corpus["rows"] if r["split"].startswith("train")}
    def durable(status):
        save(latest,dict(identity=sig,origin=origin,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
             wall_seconds=elapsed(),cuda_seconds=active,best=best,history=history,seen=sorted(ids_seen),
             source_epoch=epoch,since_refresh=common,random=rng.bit_generator.state,next_check=next_check,budget=budget,sample_seconds=counts,
             sparse_rows=sparse_rows,conservative_exposures=exposures))
        save(run/"STATUS.json",dict(status=status,step=step,selected=best["selected_step"],cuda_seconds=active,
             productive_wall_minutes=elapsed()/60,checks=len(history),recent=last,gpu=meter.report(),pid=os.getpid(),
             source_cohorts_since_transition=epoch-60,source_ids=len(ids_seen),policy="30-minute two-suite numerical checks" if sparse else "broad-source physical trust region"))
    def snapshot(tag,held):
        folder=run/tag
        if folder.exists():raise RuntimeError("Immutable checkpoint name collision")
        folder.mkdir();p=folder/"checkpoint.pt"
        save(p,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,base=origin_ck,
             phase="closed-loop-BPTT-broad",parent=origin,cuda_seconds=active,productive_wall=elapsed()))
        return dict(directory=str(folder),checkpoint=str(p),checkpoint_sha256=sha(p),selected_step=step,
             weights=model.export(folder),validation=held,guards=global_guards(held,base),merit=merit(held),
             wall_minutes=elapsed()/60,cuda_seconds=active)
    try:
        os.environ["KN9_LANES"]="8"
        test=pack("val",48,512,0)
        train=pack("train",256,384,epoch);long=pack("train_long",48,1024,max(61,epoch-epoch%3))
        if sparse:
            from final_elect import metrics
            taken=set(test.ids)
            other=[r for r in corpus["rows"] if r["split"]=="val" and r["id"] not in taken]
            independent=Scenes(run,static,warm,"val",48,384,0,source_rows=other)
            if set(independent.ids)&taken:raise RuntimeError("Overlapping validation identities")
            train_curve=pack("train",48,384,0)
            at_entry={k:v.detach().clone() for k,v in model.state_dict().items()}
            def score_pair():
                return [metrics(s,model) for s in (test,independent)]
            model.load_state_dict(model_in(history[0])["model"])
            protected_scores=timed(score_pair)
            def combined(scores):
                return float(np.mean([.6*a["audio_loss"]/max(.02,b["audio_loss"])+.4*a["merit"]/max(.02,b["merit"])
                                  for a,b in zip(scores,protected_scores)]))
            model.load_state_dict(model_in(best)["model"])
            best_scores=timed(score_pair)
            model.load_state_dict(at_entry)
            if not sparse_rows:
                sparse_rows.append(dict(step=step,selected=best["selected_step"],score=combined(best_scores),wall_minutes=elapsed()/60,
                     action="initial retained incumbent",suites=best_scores))
            save(run/"SPARSE_FOLDS.json",dict(primary=test.ids,secondary=independent.ids,train_curve=train_curve.ids,
                 held_duplicate_ids=0,protected=protected_scores))
        digest=corpus["counts"];print("Sustained broader source training admitted",step,origin,digest,"PID",os.getpid(),flush=True)
        durable("training-sparse" if sparse else "training-broad")
        while elapsed()<budget and elapsed()<hard:
            if marker.exists():durable("paused");return
            if common>=48:
                epoch+=1;common=0
                del train
                train=pack("train",256,384,epoch)
                if epoch%3==0:
                    del long
                    long=pack("train_long",48,1024,epoch)
            chosen=long if step%7==6 else train;n=24 if chosen is long else 192
            idx=rng.choice(len(chosen.ids),n,replace=False)
            loss,grad=timed(update,idx,chosen);step+=1;common+=1
            counts+=2*n*chosen.hops*64/44100;ids_seen.update(chosen.ids[i] for i in idx)
            if sparse:
                for i in idx:
                    id_=chosen.ids[i];exposures[id_]=exposures.get(id_,0)+1
            if elapsed()-last_notify>=90:
                save(run/"HEARTBEAT.json",dict(step=step,productive_minutes=elapsed()/60,cuda_minutes=active/60,
                     objective=loss,gradient=grad,seen=len(ids_seen),source_epoch=epoch,lr=opt.param_groups[0]["lr"],
                     resources=meter.report(),pid=os.getpid()));last_notify=elapsed()
            if elapsed()<next_check:continue
            if not (run/"MASKED_SOLVE.json").exists() and elapsed()>=32*60:
                timed(masked_solve,train,test,model,opt,run,global_guards,step)
            if sparse:
                tested=timed(score_pair);held=tested[0]["guards_input"]
            else:held=timed(audit,test,model)
            last=snapshot(f"hot-broad-{step:06d}",held);history.append(last)
            accepted=all(last["guards"].values())
            improvement=last["merit"]<best["merit"]-.001
            if sparse:
                accepted=accepted and all(global_guards(tested[1]["guards_input"],protected_scores[1]["guards_input"]).values())
                accepted=accepted and all(a["audio_loss"]<=b["audio_loss"]+.025 and a["merit"]<=b["merit"]+.022 for a,b in zip(tested,best_scores))
                improvement=combined(tested)<combined(best_scores)-.001
            if accepted and improvement:
                best=last;anchor=model.hot.tanh().detach().clone()
                if sparse:best_scores=tested
            elif not accepted:
                ck=model_in(best);model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
                failures=sum(not all(r["guards"].values()) for r in history[-4:])
                opt.param_groups[0]["lr"]=lr_start*max(.38,.85**failures)
                anchor=model.hot.tanh().detach().clone()
            if not sparse and 107*60<elapsed()<120*60 and best is last:
                if min(r["merit"] for r in history[:-2])-best["merit"]>.018:budget=150*60
            if sparse:
                with torch.no_grad():
                    ix=np.arange(1,48,2)
                    train_curve_loss=timed(lambda: float(train_curve.measure(model,ix)[0]))
                    val_curve_loss=timed(lambda: float(independent.measure(model,ix)[0]))
                coverage=sum(k in ids_seen for k in eligible_ids);twice=sum(exposures.get(k,0)>=2 for k in eligible_ids)
                sparse_rows.append(dict(step=step,selected=best["selected_step"],score=combined(best_scores),candidate_score=combined(tested),
                     candidate_suites=tested,wall_minutes=elapsed()/60,unique_training_sources=coverage,eligible=len(eligible_ids),
                     conservatively_seen_twice=twice,fixed_24_train=train_curve_loss,fixed_24_held=val_curve_loss,
                     curve_state_step=best["selected_step"] if not accepted else step,accepted=bool(accepted and improvement)))
                save(run/"SPARSE_CURVE.json",sparse_rows)
                plateau=(len(sparse_rows)>=3 and elapsed()>108*60 and
                         sparse_rows[-3]["score"]-sparse_rows[-1]["score"]<.0035 and
                         sparse_rows[-1]["wall_minutes"]-sparse_rows[-3]["wall_minutes"]>=58)
                complete=(twice==len(eligible_ids) and accepted and len(sparse_rows)>=3)
                if plateau:stop_reason="No meaningful protected two-suite improvement over two full 30-minute intervals"
                elif complete:stop_reason="All eligible single-key sealed sources seen at least twice; both held suites qualified"
            next_check+=interval;durable("training-sparse" if sparse else "training-broad")
            print("Rolling broad",step,best["selected_step"],len(ids_seen),last["guards"],last["merit"],flush=True)
            if stop_reason:break
        if not stop_reason:
            if sparse:
                tested=timed(score_pair);held=tested[0]["guards_input"]
            else:held=timed(audit,test,model)
            last=snapshot(f"hot-final-{step:06d}",held);history.append(last)
            final_ok=all(last["guards"].values()) and last["merit"]<best["merit"]-.001
            if sparse:final_ok=final_ok and all(global_guards(tested[1]["guards_input"],protected_scores[1]["guards_input"]).values()) and combined(tested)<combined(best_scores)-.001
            if final_ok:best=last
            stop_reason="Aggregate productive wall-time ceiling"
        durable("completed-awaiting-native")
        save(run/"SELECTION.json",dict(**best,source=sig,phase="V9 complete; native qualification pending",
             training_steps_total=step,productive_wall_minutes=elapsed()/60,cuda_minutes=active/60,
             seen_train_ids=len(ids_seen),eligible_source_ids=sum(a["eligible"] for a in digest.values()),stop_reason=stop_reason,
             history=[{k:r[k] for k in ("selected_step","merit","guards","wall_minutes")} for r in history],
             resources=meter.report(),exact_clip_seconds_broad_phase=counts,protected=origin_ck,
             sealed_training_only=True,limits="Exact hot BPTT normally 384 hops; 1024 on long pairs. Only genuine Faust audio was used as a synthesis target; counterfactual K3 learns control behavior. Final independent stereo/emulator election remains separate."))
    finally:
        meter.stop();lock.unlink(missing_ok=True)


if __name__=="__main__":main()
