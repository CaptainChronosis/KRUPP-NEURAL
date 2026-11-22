"""Confirm selected physical bytes across two disjoint control suites and original held Faust audio."""
import argparse
import numpy as np
import torch
from common import *
from field import Field
from fixed_roll import HostAllocations,host_forward
import hot
from final_elect import metrics
from train_hot import merit,global_guards
from deadline_pass import digest_rows,planned,load_batch,frame,native,spectral_env
from teacher_levels import TeacherLevelSurface


def network(wt):
    m=Field().requires_grad_(False);m.load_state_dict(torch.load(wt,map_location="cpu",weights_only=False)["model"])
    return m


def suites(run,m):
    a=hot.Scenes(run,m,Field().requires_grad_(False),"val",48,512,0)
    remaining=[r for r in read(DEST/"cache/CACHE.json")["rows"] if r["split"]=="val" and r["id"] not in set(a.ids)]
    b=hot.Scenes(run,m,Field().requires_grad_(False),"val",48,384,0,source_rows=remaining)
    if set(a.ids)&set(b.ids):raise RuntimeError("Validation intersection")
    return [a,b]


def aggregate(rows,base):
    return float(np.mean([.60*r["audio_loss"]/max(.02,b["audio_loss"])+.40*r["merit"]/max(.02,b["merit"])
                          for r,b in zip(rows,base)]))


def guards(rows,base,prior):
    gate=[global_guards(r["guards_input"],b["guards_input"]) for r,b in zip(rows,base)]
    near=[r["audio_loss"]<=p["audio_loss"]+.025 and r["merit"]<=p["merit"]+.022 for r,p in zip(rows,prior)]
    return all(all(v.values()) for v in gate) and all(near),gate,near


@torch.no_grad()
def select_prior(run,state):
    folder=run/"faust-deadline";result=folder/"PRIOR_ELECTION.json"
    if result.exists():return read(result)
    history=state["history"];hot.render=host_forward
    filtered=[r for r in history if all(r["guards"].values())]
    cand=[];base=best=None
    with HostAllocations():
        pair=suites(run,network(history[0]["checkpoint"]))
        for r in filtered:
            model=network(r["checkpoint"]);rows=[metrics(s,model) for s in pair]
            if base is None:base=rows
            promoted,gates,near=guards(rows,base,best["scores"] if best else base)
            candidate=dict(scores=rows,merit=aggregate(rows,base),checkpoint=r["checkpoint"],
                     checkpoint_sha256=r["checkpoint_sha256"],selected_step=r["selected_step"],
                     weights=r["weights"],suite_guards=gates,per_suite_nonregression=near)
            if best is None or promoted and candidate["merit"]<best["merit"]-.001:best=candidate
            cand.append(candidate)
    doc=dict(elected=best,base=base,candidates=cand,test_ids=[s.ids for s in pair],all_checkpoints=len(history),
             excluded=[r["selected_step"] for r in history if not all(r["guards"].values())])
    save(result,doc);return doc


@torch.no_grad()
def genuine(m,target_ids):
    mf,doc=digest_rows();_,lookup=planned(mf,doc,("val","val_long"),set(),5731)
    chunks=[];level=TeacherLevelSurface()
    for names in target_ids:
        for start in range(0,len(names),12):
            c,b,meta,mo,u,y=load_batch([lookup[k] for k in names[start:start+12]])
            f=frame(m,c,b,meta,mo).contiguous().numpy();live=np.ones((*f.shape[:2],1),"u1");reset=np.zeros_like(live);reset[:,0]=1
            wav=torch.from_numpy(native(f,u.numpy()[:,:,None].copy(),live,reset))*1.365
            parts=spectral_env(wav,level(y,c[:,:,:2])[0]);chunks.append(parts)
    allstats=[torch.cat(x).numpy() for x in zip(*chunks)]
    return {k:dict(mean=float(x.mean()),p90=float(np.percentile(x,90)),maximum=float(x.max()))
               for k,x in zip(("shape","envelope_db","absolute_db","peak"),allstats)}


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument("--prior-only",action="store_true");args=p.parse_args()
    run=DEST/"run-01";folder=run/"faust-deadline";torch.set_num_threads(2)
    state=torch.load(run/"broad-latest.pt",map_location="cpu",weights_only=False)
    archive=select_prior(run,state)
    if args.prior_only:
        print("Two-suite prior incumbent",archive["elected"]["selected_step"],flush=True);return
    if (run/"HOT.lock").exists() or (run/"PAUSE").exists():raise RuntimeError("Learner still running or operator pause active")
    result=read(folder/"RESULT.json")
    if result["pause_requested"]:raise RuntimeError("External pause takes precedence")
    best=archive["elected"];prior=network(best["checkpoint"]);candidate=network(result["checkpoint"])
    original=genuine(prior,result["validation_ids"])
    score=lambda t:t["shape"]["mean"]+.014*t["envelope_db"]["mean"]+.012*t["absolute_db"]["mean"]
    options=[("full_faust_as_trained",candidate)]
    if not torch.equal(candidate.hot,prior.hot):
        fused=network(result["checkpoint"])
        for key,val in prior.state_dict().items():
            if key not in ("local","body_level","hot") and not torch.equal(val,fused.state_dict()[key]):
                raise RuntimeError("Unexpected branch difference before physical table assembly")
        fused.hot.copy_(prior.hot)
        options.append(("full_faust_readout_with_elected_hot_table",fused))
    reports=[]
    for label,network_ in options:
        with HostAllocations():
            hot.render=host_forward
            pair=suites(run,network_)
            measured=[metrics(s,network_) for s in pair]
        actual=genuine(network_,result["validation_ids"])
        ok,gg,nn=guards(measured,archive["base"],best["scores"])
        g2=dict(original_target_improved=score(actual)<score(original)-.00005,
             original_level=actual["absolute_db"]["mean"]<=original["absolute_db"]["mean"]+.15,
             tail=actual["envelope_db"]["p90"]<=original["envelope_db"]["p90"]+.22,
             peak=actual["peak"]["maximum"]<=max(.97,original["peak"]["maximum"]*1.025),
             control_consensus=aggregate(measured,archive["base"])<=best["merit"]+.012)
        reports.append(dict(label=label,held_audio=actual,control_suites=measured,control_guards=gg,guard_band=nn,
             audio_guards=g2,qualified=bool(ok and all(g2.values())),
             rank=.65*score(actual)/score(original)+.35*aggregate(measured,archive["base"])/best["merit"]))
    passing=[i for i,r in enumerate(reports) if r["qualified"]];promoted=bool(passing)
    which=min(passing or range(len(reports)),key=lambda i:reports[i]["rank"])
    chosen=reports[which];scores=chosen["control_suites"];after=chosen["held_audio"]
    gates=chosen["control_guards"];near=chosen["guard_band"];guards2=chosen["audio_guards"]
    selected_step=result["key"] if promoted else best["selected_step"]
    wt=Path(result["checkpoint"] if promoted else best["checkpoint"])
    expected=result["weights"] if promoted else best["weights"]
    if promoted and which:
        elected=run/f"faust-elected-{selected_step:06d}";elected.mkdir(exist_ok=True);wt=elected/"checkpoint.pt"
        m=options[which][1];save(wt,dict(model=m.state_dict(),step=selected_step,phase="qualified assembly of independently learned physical tables",
              readout_checkpoint=result["checkpoint_sha256"],hot_checkpoint=best["checkpoint_sha256"]))
        expected=m.export(elected)
    hashes={n:sha(wt.parent/n) for n in ("v7_atlas.h","kn9_field.h")}
    if hashes!=expected:raise RuntimeError("Selected staged headers drifted")
    wall=state["wall_seconds"]+result["wall"];cuda=state["cuda_seconds"]+result["cuda"]
    selection=dict(selected_step=selected_step,training_steps_total=result["key"],phase="Complete; independent native and device checks pending",
                   directory=str(wt.parent),checkpoint=str(wt),checkpoint_sha256=sha(wt),weights=hashes,
                   supervised_candidate=result["checkpoint"],candidate_promoted=promoted,prior=best["checkpoint"],
                   selected_variant=chosen["label"] if promoted else "retained_incumbent",candidate_comparisons=reports,
                   validation={"original_target_prior":original,"original_target_candidate":after,"control_prior":best["scores"],"control_candidate":scores,
                   "original_loss_prior":score(original),"original_loss_candidate":score(after),"two_suite_guards":gates,
                   "per_suite_nonregression":near,"target_guards":guards2,"teacher_holdout":sum(len(a) for a in result["validation_ids"])},
                   source=state["identity"],coverage=result["counts"],productive_wall_minutes=wall/60,cuda_minutes=cuda/60,
                   protected=sha(run/"preburn-register/checkpoint.pt"),seen_train_ids=result["counts"]["total_source_unique"],
                   full_epoch_applies_to_selected=bool(promoted and result["counts"]["complete_epoch_this_phase"]),
                   excludes="External acoustic recordings never entered supervised targets. Rejected updates are not attributed to the winning lineage.",
                   receipts=[str(folder/p) for p in ("PRIOR_ELECTION.json","RESULT.json")])
    save(run/"SELECTION.json",selection)
    save(run/"STATUS.json",dict(status="completed-awaiting-native",selected=selected_step,step=result["key"],
                  productive_wall_minutes=wall/60,cuda_seconds=cuda,coverage=selection["coverage"]))
    print("Final V9 election",selected_step,"supervised candidate selected:",promoted,wt,flush=True)


if __name__=="__main__":main()
