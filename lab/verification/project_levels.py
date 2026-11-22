"""Independent CPU shadow fit of the existing gain output, with fixed neighboring bodies."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import lsq_linear
import torch

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/"training/v9"))
import register_fit as register
from field import Field,basis

TARGETS=("harpsichord","cello","clarinet")
DB=20*np.log10(2.)


def levels(model,rows,split):
    c,db,peak=register.measures(model,rows)
    ref=register.reference_levels()
    names=np.array([r["site"] for r in rows])
    key=np.array([r["key"] for r in rows])
    vel=np.array([r["velocity"] for r in rows])
    k3=np.array([r["k3"] for r in rows])
    k4=np.array([r["k4"] for r in rows])
    use=(key%2==split)&(vel==96)
    nominal=use&(k3==30)&(k4==32)
    error=db-np.array([ref[n] for n in names])
    scores={}
    for site in sorted(set(names)):
        pos=nominal&(names==site)
        scores[site]=dict(nominal_median_db=float(np.median(error[pos])),
              nominal_spread_p90_p10_db=float(np.ptp(np.quantile(db[pos],[.1,.9]))),
              all_settings_mae=float(np.mean(abs(error[use&(names==site)]))),
              nominal_keys=key[pos].tolist())
    return scores,dict(mae=float(np.mean(abs(error[use]))),p90=float(np.quantile(abs(error[use]),.9)),
                       projected_extrema=float(np.max(peak[use]))),c,names


def fit_delta(model,rows):
    train=[r for r in rows if r["key"]%2==0 and r["velocity"]==96]
    stats,_,c,names=levels(model,train,0)
    controls=torch.stack([c[np.nonzero(names==n)[0][0]] for n in stats])
    W=basis(controls[:,:2],model.sites,model.inv).numpy().astype("f8")
    kind=np.array([n in TARGETS for n in stats])
    # Use a conservative 2 dB acoustic dead band. An aim of 2.1 dB leaves
    # room for natural differences in the independent odd-key median.
    off=np.array([stats[n]["nominal_median_db"] for n in stats])
    target=np.where(kind,np.clip(off,-2.1,2.1)-off,0.)
    # Geometric interior sites constrain excursions, without observing an
    # interior WAV or using an odd MIDI key in selection.
    inner=basis(model.sites[32:],model.sites,model.inv).numpy().astype("f8")
    I=np.eye(81)
    lo,hi=reachable(model)
    ls=lsq_linear(np.vstack((W[kind]*100,W[~kind]*350,inner*50,I*.65)),
                  np.r_[target[kind]*100,target[~kind]*350,np.zeros(len(inner)+81)],
                  bounds=(np.maximum(lo,-8),np.minimum(hi,8)),tol=1.e-11)
    if not ls.success:raise ValueError(ls.message)
    # Accommodate the positive cello correction while suppressing positive
    # interpolation sidelobes elsewhere. This dense geometry uses no scored
    # audio. Keep the best fit under the same acoustic constraints.
    gx=np.linspace(0.,1.,65,dtype="f4")
    grid=np.stack(np.meshgrid(gx,gx),axis=-1).reshape(-1,2)
    cello=controls[list(stats).index("cello"),:2].numpy()
    away=np.linalg.norm(grid-cello,axis=1)>.34
    G=basis(torch.from_numpy(grid[away]),model.sites,model.inv).numpy()
    left=np.vstack((W[kind]*120,W[~kind]*400,inner*5,I*.65))
    right=np.r_[target[kind]*120,target[~kind]*400,np.zeros(len(inner)+81)]
    solution=ls.x
    for _ in range(8):
        mask=G@solution>-.008
        clipped=lsq_linear(np.vstack((left,G[mask]*1.5)),np.r_[right,np.full(mask.sum(),-.01)*1.5],
                           bounds=(np.maximum(lo,-8),np.minimum(hi,8)),tol=1.e-9)
        if not clipped.success:raise ValueError(clipped.message)
        solution=.5*(solution+clipped.x)
    # A small headroom margin covers quantized interpolation between probe sites.
    # It remains inside the 0.05 dB neighbor tolerance on the unmodified bodies.
    solution=np.clip(solution-.025,lo,hi)
    return solution,dict(target_db={n:float(t) for n,t in zip(stats,target) if n in TARGETS},
                     max_abs_predicted_other_anchor_db=float(abs(W[~kind]@solution).max()),
                     max_abs_predicted_interior_db=float(abs(inner@solution).max()),
                     max_positive_away_from_cello_db=float(np.max(G@solution)),
                     headroom_margin_db=.025,
                     train_rows=len(train),method="One analytic bounded fit on even nominal medians. All other anchor rows constrained; interior geometry regularizes off-site movement.")


def coords(model):
    with torch.no_grad():
        active=(model.generator(model.inputs)+model.local)[:,:,12]
        return model.body_level.tanh().numpy()*1.5,active.tanh().numpy(),active.numpy()


def reachable(model):
    body,amp,_=coords(model)
    return DB*((-1.4999-body)+.9*(-.999-amp.min(0))),DB*((1.4999-body)+.9*(.999-amp.max(0)))


def apply_delta(model,delta):
    body,amp,oldraw=coords(model)
    new_body=np.clip(body+delta/DB,-1.4999,1.4999)
    new_amp=amp+(delta/DB-(new_body-body))/.9
    if abs(new_amp).max()>.99901:raise ValueError("Proposed change outside six-head bounds")
    with torch.no_grad():
        model.body_level.copy_(torch.tensor(np.arctanh(new_body/1.5)))
        model.local[:,:,12].add_(torch.tensor(np.arctanh(new_amp)-oldraw))


def run(weights,data,out):
    if out.exists():raise ValueError("Choose a fresh shadow directory")
    out.mkdir(parents=True)
    ck=torch.load(weights,map_location="cpu",weights_only=False)
    dataset=torch.load(data,map_location="cpu",weights_only=False)
    if dataset["force"]!=register.sha(PROJECT/"source/v9/exciter.c"):
        raise ValueError("The register Gram dataset belongs to a different played exciter")
    rows=dataset["rows"]
    model=Field();model.load_state_dict(ck["model"]);model.eval()
    old=model.body_table().detach().numpy()
    delta,fit=fit_delta(model,rows)
    # Select the sole proposal using training measurements only. Odd keys are
    # evaluated once after the coefficients have been fixed.
    shadow=copy.deepcopy(model);apply_delta(shadow,delta)
    new=shadow.body_table().detach().numpy()
    drift=(new-old)[:,:,12]*DB
    if not (np.array_equal(old[:,:,:12],new[:,:,:12]) and np.ptp(drift,axis=0).max()<.003):
        raise ValueError("Shadow projection disturbed pickup or K4 geometry")
    scores={}
    for name,part in (("even_train",0),("odd_held",1)):
        before,bstat,_,_=levels(model,rows,part);after,astat,_,_=levels(shadow,rows,part)
        scores[name]=dict(before=before,after=after,global_before=bstat,global_after=astat,
                         other_max_change_db=max(abs(after[n]["nominal_median_db"]-before[n]["nominal_median_db"])
                                                 for n in before if n not in TARGETS))
    held=scores["odd_held"]
    accepted=(all(abs(held["after"][s]["nominal_median_db"])<=3 for s in TARGETS)
              and held["global_after"]["mae"]<=held["global_before"]["mae"]
              and held["other_max_change_db"]<.05)
    fresh=dict(model=shadow.state_dict(),step=ck.get("step"),parent_checkpoint=str(weights),
               selection="bounded-shadow-gain-projection",parent_checkpoint_sha256=register.sha(weights))
    torch.save(fresh,out/"checkpoint.pt");export=shadow.export(out)
    doc=dict(schema="v9-cpu-local-level-projection-v1",source_checkpoint_sha256=register.sha(weights),
             gram_sha256=register.sha(data),force_sha256=dataset["force"],weights=export,nominal_odd_gate=accepted,
             max_k4_gain_delta_difference_db=float(np.ptp(drift,axis=0).max()),
             curve_delta_db=delta.tolist(),fit=fit,scores=scores,
             scope="Shadow export only. Stored extrema sample the modal-tape peaks. Full staged motion and stereo checks independently determine acceptance.")
    (out/"PROJECTION.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    print("odd gate",accepted,[(s,before[s]["nominal_median_db"],after[s]["nominal_median_db"]) for s in TARGETS],
          "other max dB",held["other_max_change_db"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,default=register.DEST/"register-train.pt")
    a=p.parse_args();torch.set_num_threads(1)
    run(a.checkpoint.resolve(),a.data.resolve(),a.out.resolve())
