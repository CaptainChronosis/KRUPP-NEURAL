"""Batched sample-exact nominal observation learning from a causal modal tape."""
import json
import time
import numpy as np
import torch
from common import DEST,read
from cache import HOPS,WINDOW


class CorpusWindows:
    def __init__(self,folder,device="cuda"):
        start=time.monotonic()
        folders=folder if isinstance(folder,(list,tuple)) else [folder]
        self.rows=[dict(row,folder=src,input_force=row.get("input_force","sealed")) for src in folders for row in read(src/"CACHE.json")["rows"]]
        self.training=np.array([i for i,r in enumerate(self.rows) if r["split"].startswith("train")])
        self.validation=np.array([i for i,r in enumerate(self.rows) if r["split"].startswith("val")])
        self.device=device;self.arr={}
        fields=("c","b","m","x","y","ref","start","g")
        for start_row in range(0,len(self.rows),30):
            pack={k:[] for k in fields}
            for row in self.rows[start_row:start_row+30]:
                with np.load(row["folder"]/row["path"],allow_pickle=False) as f:
                    for k in fields:pack[k].append(f[k])
            for k,pieces in pack.items():
                target=np.concatenate(pieces);s=start_row*4
                if k not in self.arr:
                    self.arr[k]=torch.empty((4*len(self.rows),)+target.shape[1:],device=device,dtype=torch.from_numpy(target).dtype)
                self.arr[k][s:s+len(target)].copy_(torch.from_numpy(target))
        torch.cuda.synchronize()
        self.upload_seconds=time.monotonic()-start
        self.window=torch.arange(1,65,device=device).view(1,1,64,1)/64
        self.samples=torch.arange(WINDOW,device=device)
        self.feedback_basis_errors=[]

    def batch(self,ids):
        idx=torch.as_tensor(ids,device=self.device)
        return {k:v.index_select(0,idx) for k,v in self.arr.items()}

    def synth(self,model,b):
        d=model.correction(b["c"])
        q=b["m"][...,:12]
        pickup=b["b"][...,:12]+.82*((q+d[...,:12]).clamp(-1,1)-q.clamp(-1,1))*b["m"][...,13:16].repeat_interleave(4,-1)
        gain=b["b"][...,12]*torch.exp2((b["m"][...,12]+d[...,12]).clamp(-3,6)-b["m"][...,12].clamp(-3,6)
                                       +model.register_db(b["c"])/6.020599913)
        # Sample 64 lands on the new coefficients. The first two hops open the cold gain.
        gain_prior=gain[:,:-1];gain_now=gain[:,1:]
        hops=b["start"][:,None]+torch.arange(HOPS,device=self.device)
        gain_prior=torch.where(hops==0,0.,torch.where(hops==1,.5*gain_prior,gain_prior))
        gain_now=torch.where(hops==0,.5*gain_now,gain_now)
        ramp=self.window.squeeze(-1)
        g=torch.lerp(gain_prior[...,None],gain_now[...,None],ramp)
        p=torch.lerp(pickup[:,:-1,None,:],pickup[:,1:,None,:],self.window)
        taps=b["x"].reshape(-1,HOPS,64,13)
        dry=(g*((p*taps[...,:12]).sum(-1)+taps[...,12])).reshape(-1,WINDOW)
        return dry

    def mix(self,b):
        # Played single-voice stereo mid before side image and the .5 knee, nominal output setting 75%.
        age=b["start"][:,None]*64+self.samples+1
        return 1.365*(-torch.expm1(age*(-.00400802139754)))


def features(w):
    eps=1.e-12; levels=[]; spectra=[]
    # Independent time scales make false equality between an onset and a tail expensive.
    for n in (384,1536,3072):
        frames=w.reshape(len(w),-1,n)
        win=torch.hann_window(n,device=w.device)
        power=torch.fft.rfft(frames*win).abs().square()
        idx=(torch.tensor([0,90,190,340,570,890,1300,1870,2650,3800,5400,7800,11300,16400,22051],
                          device=w.device)*n/44100).ceil().long().clamp(max=power.shape[-1])
        integral=torch.nn.functional.pad(power.cumsum(-1),(1,0))
        bands=(integral.index_select(-1,idx[1:])-integral.index_select(-1,idx[:-1])).clamp_min(0)
        profile=((bands+1.e-8)/(bands.sum(-1,keepdim=True)+bands.shape[-1]*1.e-8)).sqrt()
        spectra.append(profile)
    env=w.reshape(len(w),-1,384).square().mean(-1)
    db=10*torch.log10(env.clamp_min(1.e-11))
    return spectra,db


def errors(w,target):
    spectra,env=features(w)
    with torch.no_grad():refs,ref_db=features(target)
    shape=torch.zeros(len(w),device=w.device)
    for p,r in zip(spectra,refs):
        eligible=(ref_db.reshape(len(w),p.shape[1],-1).amax(-1)>-75).float()
        shape+=(((p-r).square().mean(-1)+1.e-8).sqrt()*eligible).sum(-1)/eligible.sum(-1).clamp_min(1)/3
    valid=((ref_db>-76)|(env.detach()>-76)).float()
    level=((env-ref_db).abs()*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    tiny=(env-ref_db).abs().clamp_max(28)
    fit_level=(tiny*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    crest=(w.abs().amax(-1)-.84).relu()
    return shape,level,fit_level,crest


def loss(dataset,model,ids):
    batch=dataset.batch(ids);wave=dataset.synth(model,batch)*dataset.mix(batch)
    shape,level,fit_level,crest=errors(wave,batch["y"])
    # Absolute level remains a fit target on well-audible teacher windows. Each row gets equal vote.
    loss=shape.mean()+.014*fit_level.mean()+.007*fit_level.topk(max(1,len(ids)//8)).values.mean()+1.2*crest.mean()
    onset=torch.as_tensor(np.asarray(ids)%4==0,device=wave.device)
    bow=onset*(batch["c"][:,1,1].clamp(0,1)**2)*(1-batch["c"][:,1,0]).clamp(0,1)**2
    first=(batch["g"]>1.e-6).float().argmax(-1)*64
    n=torch.arange(WINDOW,device=wave.device)[None,:]-first[:,None]
    def rms(y,a,b):
        use=(n>=a)&(n<b);return 10*((y.square()*use).sum(-1)/use.sum(-1).clamp_min(1)+1.e-10).log10()
    def attack(y):
        yhp=torch.nn.functional.pad(y.diff(dim=-1),(1,0))
        ref=rms(y,3528,5292)
        return torch.stack([rms(y,0,length)-ref for length in (221,662,1764,4410)]
                           +[rms(yhp,0,662)-rms(yhp,2205,4410)],-1)
    difference=attack(wave)-attack(batch["y"])
    bow_loss=(bow*(difference.relu().clamp_max(30).mean(-1)+.25*difference.abs().clamp_max(20).mean(-1))).sum()/bow.sum().clamp_min(1)
    loss=loss+.007*bow_loss
    return loss,shape,level,wave


@torch.no_grad()
def assess(dataset,model,batch_size=112):
    ids=np.ravel(dataset.validation[:,None]*4+np.arange(4))
    shape=[];level=[];peak=[];rr=[];match=[]
    for k in range(0,len(ids),batch_size):
        batch=dataset.batch(ids[k:k+batch_size]);dry=dataset.synth(model,batch);wave=dry*dataset.mix(batch)
        s,l,_,_=errors(wave,batch["y"])
        shape.extend(s.tolist());level.extend(l.tolist());peak.extend(wave.abs().amax(-1).tolist())
        rr.extend((10*wave.square().mean(-1).clamp_min(1.e-12).log10()).tolist())
        match.extend((10*batch["y"].square().mean(-1).clamp_min(1.e-12).log10()).tolist())
    unique=np.array([dataset.rows[i//4]["kind"]=="xy_fixed" for i in ids])
    row_kind=[dataset.rows[i//4] for i in ids]
    def stats(mask):
        ix=np.array(mask,bool)
        return dict(windows=int(ix.sum()),shape=float(np.mean(np.array(shape)[ix])),level_mae=float(np.mean(np.array(level)[ix])),
            level_p90=float(np.percentile(np.array(level)[ix],90)),peak=float(np.array(peak)[ix].max()),
            output_median_dbfs=float(np.median(np.array(rr)[ix])),teacher_median_dbfs=float(np.median(np.array(match)[ix])))
    # The fixed member of every intervention is an exact landmark; traversing rows move between local mixtures.
    groups={"all":stats(np.ones(len(ids),bool)),"fixed_landmarks":stats(unique),
            "xy_traversing":stats([r["kind"]=="xy_traversing" for r in row_kind]),
            "moving_xy":stats([r["moving"] for r in row_kind]),"release_windows":stats(ids%4>=2),
            "long_originals":stats([r["split"]=="val_long" for r in row_kind])}
    for kind in ("sealed","played"):
        mask=[r["input_force"]==kind for r in row_kind]
        if any(mask):groups[kind+"_force"]=stats(mask)
    return {"groups":groups,"levels":np.array(level).tolist(),"shape":np.array(shape).tolist(),
            "peak":np.array(peak).tolist(),"index":ids.tolist()}
