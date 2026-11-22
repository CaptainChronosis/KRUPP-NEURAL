"""Independent two-suite election for the V9 offline export."""
from pathlib import Path
import shutil
import numpy as np
import torch
from common import *
from field import Field
from fixed_roll import HostAllocations,host_forward
import hot
from train_hot import global_guards,merit


@torch.no_grad()
def metrics(scene,model):
    ids=np.arange(len(scene.ids))
    objective,z=scene.measure(model,ids)
    dry=scene.dry[0];warm=scene.warm[0]
    def adjacent(x):return .5*(x[::2]-x[1::2]).abs().sum(-1)
    denominator=torch.maximum(adjacent(dry),adjacent(warm)).clamp_min(.02)
    wet=z["ratio"]*denominator
    groups={}
    for i in range(5):
        sel=np.array(scene.xyz)[:,2]==i;mask=torch.tensor(sel,device=z["ratio"].device)
        valid=mask&z["eligible"]
        ratios=z["ratio"][valid].cpu().numpy()
        groups[f"{i}-{i+1}"]=dict(n=int(mask.sum()),eligible=int(valid.sum()),
             nominal_total_variation=float(adjacent(dry)[mask].median()),
             hot_total_variation=float(wet[mask].median()),minimum_eligible_ratio=float(ratios.min()) if len(ratios) else None,
             p10_eligible_ratio=float(np.percentile(ratios,10)) if len(ratios) else None)
    g=hot.audit(scene,model)
    return dict(audio_loss=float(objective),diversity=groups,guards_input=g,merit=merit(g))


@torch.no_grad()
def main():
    run=DEST/"run-01";prior=run/"SELECTION.json";backup=run/"TRAINER_SELECTION.json";score=run/"ELECTION_TWO_SUITES.json"
    if score.exists():raise RuntimeError("Consensus election already sealed")
    if read(run/"STATUS.json")["status"]!="completed-awaiting-native":raise RuntimeError("Training has not finished")
    if not backup.exists():shutil.copy2(prior,backup)
    source=read(backup)
    torch.set_num_threads(2);hot.render=host_forward
    learned=Field().requires_grad_(False)
    fixed=read(run/"preburn-register/FIT.json")
    learned.load_state_dict(torch.load(fixed["checkpoint"],map_location="cpu",weights_only=False)["model"])
    warm=Field().requires_grad_(False)
    with HostAllocations():
        first=hot.Scenes(run,learned,warm,"val",48,512,0)
        taken=set(first.ids)
        remaining=[r for r in read(DEST/"cache/CACHE.json")["rows"] if r["split"]=="val" and r["id"] not in taken]
        second=hot.Scenes(run,learned,warm,"val",48,384,0,source_rows=remaining)
        if taken.intersection(second.ids) or len(set(second.ids))!=48:raise RuntimeError("Validation suites overlap")
        candidates=[];held_baseline=None;best=None
        folders=sorted(run.glob("hot*/checkpoint.pt"),key=lambda x:x.stat().st_mtime)
        for wt in folders:
            ck=torch.load(wt,map_location="cpu",weights_only=False);learned.load_state_dict(ck["model"])
            suites=[metrics(s,learned) for s in (first,second)]
            if held_baseline is None:held_baseline=suites
            gates=[global_guards(row["guards_input"],ref["guards_input"]) for row,ref in zip(suites,held_baseline)]
            current=dict(step=ck["step"],path=str(wt),sha256=sha(wt),scores=suites,guards=gates)
            def norm(q):
                return float(np.mean([.6*e["audio_loss"]/max(.02,r["audio_loss"])+.4*e["merit"]/max(.02,r["merit"])
                                      for e,r in zip(q["scores"],held_baseline)]))
            def harmless(c,b):
                return c["audio_loss"]<=b["audio_loss"]+.025 and c["merit"]<=b["merit"]+.022
            current["consensus_score"]=norm(current)
            if best is None:
                best=current;decision="protected baseline"
            elif all(all(g.values()) for g in gates) and all(harmless(q,b) for q,b in zip(suites,best["scores"])) and norm(current)<norm(best)-.001:
                best=current;decision="improved consensus; passed both unchanged guard sets and per-suite regression limits"
            else:decision="retained prior incumbent"
            current["decision"]=decision;candidates.append(current)
    assert not torch.cuda.is_initialized()
    out=Path(best["path"]).parent;bestwt=Path(best["path"])
    hashes={name:sha(out/name) for name in ("v7_atlas.h","kn9_field.h")}
    for name,digest in hashes.items():
        if len(digest)!=64:raise RuntimeError("Invalid export digest")
    save(score,dict(algorithm="Chronological guarded incumbent, 60% normalized actual audio objective and 40% normalized engineering merit. Each independent loss may regress by at most 0.025; each merit by at most 0.022, with all fixed physical and K4 guards compared to the protected body. Improvement must exceed 0.001 in normalized aggregate.",
         primary_ids=first.ids,independent_ids=second.ids,primary_hops=512,independent_hops=384,no_shared_ids=True,weights=hashes,
         selected=best["step"],selected_checkpoint=best["sha256"],trainer_elected=source["selected_step"],
         score_source=sha(HERE/"hot.py"),election_source=sha(HERE/"final_elect.py"),candidates=candidates,
         limits="Both suites contribute to checkpoint selection. The native 81-region playback and reserved live-note evaluation remain untouched final tests."))
    source.update(directory=str(out),checkpoint=str(bestwt),checkpoint_sha256=best["sha256"],
        selected_step=best["step"],weights=hashes,validation=best["scores"][0]["guards_input"],
        guards=best["guards"][0],merit=best["scores"][0]["merit"],consensus_score=best["consensus_score"],
        dual_validation=str(score),dual_validation_sha256=sha(score),trainer_choice=source["selected_step"],
        phase="V9 independent two-suite election complete; native qualification pending")
    save(prior,source)
    st=read(run/"STATUS.json");st.update(selected=best["step"],dual_validation_sha256=sha(score));save(run/"STATUS.json",st)
    print("Final independent suites",source["trainer_choice"],"->",best["step"],best["sha256"],flush=True)


if __name__=="__main__":main()
