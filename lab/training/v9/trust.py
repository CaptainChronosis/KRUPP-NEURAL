"""One quantized, locally constrained Levenberg–Marquardt attempt during V9 fitting."""
import numpy as np
import torch
from common import HERE, save, sha
from field import Field, basis
from hot import Scenes, audit, frames_np, stats
from codegen9 import native
from physical import controls, motion


@torch.no_grad()
def sample_scores(scenes,model,indices):
    values={}
    for start in range(0,len(indices),32):
        _,raw=scenes.measure(model,indices[start:start+32])
        for name,data in raw.items():
            values.setdefault(name,[]).append(data.detach().cpu().numpy())
    return {name:np.concatenate(parts) for name,parts in values.items()}


def residual(scores):
    # Individual components retain their sign/direction across finite-difference probes.
    g=scores
    return np.column_stack((
        1.5*np.maximum(0.,.74-g["ratio"])*g["eligible"],
        np.maximum(0.,g["gain"].reshape(-1,2)-.65)*.24,
        np.maximum(0.,g["peak"].reshape(-1,2)*1.995262315-.94)*.35,
        np.maximum(0.,g["octave_excess"].reshape(-1,2))*.065,
        g["pulse"].reshape(-1,2)*.30
    ))


@torch.no_grad()
def coverage(scenes,model):
    # Each column is the mean contribution of a particular compact XY basis over
    # a whole played gesture. The two adjacent memory heads have identical XY.
    c=scenes.c[::2,::8,:2]
    return basis(c,model.sites[:32],model.inv[:32]).mean(1).cpu().numpy()


@torch.no_grad()
def held_nearby(test,model,site,head):
    """Replay six disjoint validation forces at controlled neighboring XY positions."""
    chosen=np.linspace(0,len(test.ids)-1,6).round().astype(int)
    base_model=Field().requires_grad_(False)
    base_model.load_state_dict({k:v.detach().cpu() for k,v in model.state_dict().items()})
    warm=Field().requires_grad_(False)
    xy=model.sites[site].cpu().numpy()
    frames=[];source=[];dry=[]
    offsets=((.014,.018),(-.023,.025),(.026,-.018),(-.035,-.021),(.04,.008),(-.009,.034))
    for i,d in zip(chosen,offsets):
        a=test.c[2*i].cpu().numpy()
        for h in (head,head+1):
            c=a.copy()
            c[:,:2]=np.clip(xy+np.float32(d),0,1)
            c[:,2]=(98 if i%2 else 124)/127;c[:,3]=h/5
            b,m=controls(c);frames.append((c,b,m,motion(c)))
            cc=c.copy();cc[:,2]=30/127
            b,m=controls(cc);dry.append((cc,b,m,motion(cc)))
            source.append(test.u[2*i].cpu().numpy())
    packed=[np.stack(v).astype("f4") for v in zip(*frames)]
    drypack=[np.stack(v).astype("f4") for v in zip(*dry)]
    new=object.__new__(Scenes);new.hops=test.hops
    new.ids=[test.ids[i] for i in chosen]
    new.c,new.base,new.meta,new.motion=[torch.from_numpy(v).cuda() for v in packed]
    u=np.stack(source).astype("f4")
    new.u=torch.from_numpy(u).cuda()
    on=np.ones((*u[:,::64].shape,1),"u1");reset=np.zeros_like(on);reset[:,0]=1
    out=[]
    for obj in (base_model,warm):
        f=frames_np(obj,*drypack)
        y=native(f,u[:,:,None].copy(),on,reset)*1.365
        out.append(stats(torch.from_numpy(y).cuda(),new.c[:,-1,4]))
    new.dry,new.warm=out
    return new


@torch.no_grad()
def masked_solve(train,test,model,opt,run,global_guards,step):
    train_ids=np.arange(len(train.ids))
    train_all=sample_scores(train,model,train_ids)
    faults=np.mean(residual(train_all)**2,axis=1)
    xy=coverage(train,model); pair=np.array(train.xyz)[:,2].astype(int)
    site,head=None,None;score=-1
    for h in range(5):
        w=xy*(pair==h)[:,None]
        real=(w>.17).sum(0)>=4
        for col in np.flatnonzero(real):
            value=float(w[:,col]@faults/max(w[:,col].sum(),1.e-9))
            if value>score:site,head,score=int(col),h,value
    log=dict(step=step,source=sha(HERE/"trust.py"),domain="Only adjacent heads at one of 32 compact XY sites, all four physical hot coordinates. Modal poles, pickups, register map and nominal readout are frozen.",
             target_uses="Training source rows alone choose site, adjacent heads and proposed delta. Unseen validation rows decide whether to retain it.",accepted=False)
    def finish(**kwargs):
        save(run/"MASKED_SOLVE.json",{**log,**kwargs})
    if site is None or score<.0005:
        finish(reason="No repeatable training residual at a site supported by four performances.");return
    same=(pair==head)&(xy[:,site]>.15);idx=np.flatnonzero(same)
    idx=idx[np.argsort(-xy[idx,site])[:14]]
    val_indices=np.arange(len(test.ids));vxy=coverage(test,model)[:,site]
    vp=np.array(test.xyz)[:,2].astype(int)
    # Both the same head pair and pairs sharing one head can depend on this edit.
    touched=np.abs(vp-head)<=1
    near=np.flatnonzero(touched&(vxy>.03))
    # Neighbor protections are deliberately disjoint from the locally scored cases.
    far=np.flatnonzero(~touched|(vxy<=.03))
    near_same=near[vp[near]==head]
    log.update(site_index=site,site_xy=model.sites[site].cpu().tolist(),head_pair=[head,head+1],
               train_ids=[train.ids[i] for i in idx],held_local_ids=[test.ids[i] for i in near],
               held_local_same_pair=len(near_same),held_neighbor_count=len(far))
    if len(idx)<4 or len(far)<8:
        finish(reason="Insufficient independent local and disjoint neighbor support for accepting a surgical update.");return
    controlled=held_nearby(test,model,site,head)
    log["held_conditioned_ids"]=controlled.ids
    log["held_conditioned_method"]="Same held excitation at six fixed neighboring XY offsets; two untrained hot settings; identical dry/hot force, pitch and elapsed time."
    raw=model.hot[head:head+2,site,:].clone()
    incumbent=(raw.tanh()*4096).round().cpu().numpy().reshape(-1)/4096.
    def install(z):
        z=np.clip(np.rint(z*4096)/4096,-.99975,.99975)
        model.hot[head:head+2,site,:].copy_(torch.as_tensor(np.arctanh(z),device=raw.device,dtype=raw.dtype).reshape(2,4))
        return z
    try:
        r0=residual(sample_scores(train,model,idx)).ravel().astype("f8")
        if np.linalg.norm(r0)<1.e-4:
            finish(reason="Negligible train residual on the selected joint mask.");return
        jac=np.zeros((len(r0),len(incumbent)))
        for j in range(len(incumbent)):
            delta=np.zeros_like(incumbent);delta[j]=.01953125
            zp=install(incumbent+delta);rp=residual(sample_scores(train,model,idx)).ravel()
            zm=install(incumbent-delta);rm=residual(sample_scores(train,model,idx)).ravel()
            jac[:,j]=(rp-rm)/max(zp[j]-zm[j],1.e-7)
        install(incumbent)
        diag=np.sum(jac*jac,axis=0)
        damping=max(.025,float(np.mean(diag))*.3)
        move=np.linalg.solve(jac.T@jac+damping*np.eye(8),-jac.T@r0)
        move=np.clip(move,-.060,.060)
        before=sample_scores(test,model,val_indices);before_global=audit(test,model)
        conditioned_before=sample_scores(controlled,model,np.arange(len(controlled.ids)))
        trial_coeff=install(incumbent+move);actual=trial_coeff-incumbent
        r1=residual(sample_scores(train,model,idx)).ravel().astype("f8")
        after=sample_scores(test,model,val_indices);after_global=audit(test,model)
        conditioned_after=sample_scores(controlled,model,np.arange(len(controlled.ids)))
        def m(a):return float(np.mean(a*a))
        predicted=m(r0)-m(r0+jac@actual);gain=m(r0)-m(r1)
        agreement=gain/max(1.e-12,predicted)
        def subset(g,i):
            return {k:v[i] if k in ("ratio","eligible") else v.reshape(-1,2)[i].ravel() for k,v in g.items()}
        local0=m(residual(conditioned_before));local1=m(residual(conditioned_after))
        natural_harm=(m(residual(subset(after,near_same)))-m(residual(subset(before,near_same)))) if len(near_same) else 0.
        other0=subset(before,far);other1=subset(after,far)
        guards=global_guards(after_global,before_global)
        def up(k):return float(np.max(other1[k]-other0[k]))
        eligible=other0["eligible"]
        ratio_drop=float(np.max(other0["ratio"][eligible]-other1["ratio"][eligible])) if np.any(eligible) else 0.
        neighbors=dict(gain_db=up("gain"),new_octave_db=up("octave_excess"),new_ripple=up("pulse"),
                       peak_up=up("peak"),adjacent_contrast_ratio_drop=ratio_drop)
        okay=(all(guards.values()) and predicted>0 and agreement>.20 and gain>max(1.e-7,.005*m(r0))
              and local1<local0-max(1.e-8,.004*local0) and natural_harm<=.00025 and neighbors["gain_db"]<.12
              and neighbors["new_octave_db"]<.30 and neighbors["new_ripple"]<.008
              and neighbors["peak_up"]<.012 and ratio_drop<.035)
        log.update(damping=damping,clamped_limit=.06,q12_units=np.rint(4096*actual).astype(int).tolist(),
                   half_lsb=.5/4096,held_global=guards,held_neighbors=neighbors,held_global_before=before_global,
                   held_global_after=after_global,train_loss_before=m(r0),train_loss_after=m(r1),
                   local_held_before=local0,local_held_after=local1,natural_local_error_increase=natural_harm,model_predicted_drop=predicted,
                   actual_drop=gain,agreement=agreement,accepted=bool(okay))
        if okay:
            for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
                moment=opt.state.get(model.hot,{}).get(key)
                if moment is not None:moment[head:head+2,site,:].zero_()
        finish(reason="All independent checks passed." if okay else "Incumbent restored after independent held and trust-region checks.")
    finally:
        if not log["accepted"]:model.hot[head:head+2,site,:].copy_(raw)
