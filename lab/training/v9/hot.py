"""Real V9 recurrent upper-range learning on matched genuine and archived forces."""
import numpy as np
import torch
from common import *
from played import frame
from physical import controls,motion
from live_force import played
from stored_npz import fields
from render9 import render
from codegen9 import native

FS=44100


def spectral(w):
    n=1024
    windows=w.unfold(-1,n,512)*torch.hann_window(n,device=w.device)
    fft=torch.fft.rfft(windows).abs().square().mean(-2)
    edges=(torch.logspace(np.log10(70.),np.log10(20000.),34,device=w.device)*n/FS).round().long()
    cuts=edges.unique(); total=torch.nn.functional.pad(fft.cumsum(-1),(1,0))
    levels=(total.index_select(-1,cuts[1:])-total.index_select(-1,cuts[:-1])).clamp_min(0)
    p=levels/(levels.sum(-1,keepdim=True)+1.e-12)
    return p


def stats(w,frequency):
    s=spectral(w)
    db=10*torch.log10(w.square().mean(-1).clamp_min(1.e-12))
    peak=w.abs().amax(-1)
    # 2–40 Hz sustained ripple on 25-ms energy windows; a matched nominal
    # reference separates intentional mallet articulations from new flutter.
    env=(w.square().unfold(-1,1102,220).mean(-1)+1.e-10).sqrt()
    env=env/env.mean(-1,keepdim=True).clamp_min(1.e-5)-1
    win=torch.hann_window(env.shape[-1],device=w.device)
    freq=torch.fft.rfftfreq(len(win),1/(FS/220),device=w.device)
    bins=(freq>=2)&(freq<=40)
    am=(2*torch.fft.rfft(env*win).abs().square()[...,bins].sum(-1)/(len(win)*win.square().sum())+1.e-9).sqrt()
    # Salience at the keyed note and its octave on the unfolded audio; the keyed
    # modal pole is fixed, but a very bright H2 readout can still mislead the ear.
    n=min(w.shape[-1],8192);tail=w[...,-n:]*torch.hann_window(n,device=w.device)
    pw=torch.fft.rfft(tail).abs().square()
    hz=torch.fft.rfftfreq(n,1/FS,device=w.device)[None,:]
    def band(f):
        delta=(hz-f[:,None])/(f*.025+FS/n)[:,None]
        return (pw/(1+delta.square().square())).sum(-1)
    octave=10*torch.log10((band(2*frequency)+1.e-8)/(band(frequency)+1.e-8))
    return s,db,peak,am,octave


def frames_np(model,c,base,meta,mo):
    with torch.no_grad():return frame(model,*map(torch.from_numpy,(c,base,meta,mo))).numpy().astype("f4")


class Scenes:
    def __init__(self,run,model,warm,split,count,hops,epoch=0,source_rows=None):
        self.hops=hops
        records=read(DEST/"cache/CACHE.json")["rows"] if source_rows is None else source_rows
        pool=[r for r in records if r["split"]==split]
        seed=9071+137*epoch if split=="train" else 9082
        if source_rows is not None and split=="train_long":seed+=137*epoch
        rng=np.random.default_rng(seed);rng.shuffle(pool)
        # One group contains the same readout heads, note, force and gesture in both settings.
        rows=[];sources=[];self.ids=[];self.sealed=[];self.trajectories=[];self.gates=[];self.xyz=[]
        if split=="train":
            manifest=Path(read(SEAL)["manifest_path"]);entries=read(manifest)["splits"]["train"]["shards"]
            sent=read(PROJECT/"verification/v9-endpoint/preburn-0160-plus6/MOTION.json")["rows"]
            flagged={}
            for r in sent:
                if r["fold"]=="train_sentinel" and r["mode"]=="native_exciter" and r["k3"]>30:
                    flagged.setdefault(r["clip"],[]).append(r)
            for name,examples in flagged.items():
                slot=int(name.split("-")[2]);idx=slot*4
                sh=next(z for z in entries if z["first_index"]<=idx<z["first_index"]+z["rows"])
                file=manifest.parent/sh["path"];ident=fields(file,("clip_id",))["clip_id"]
                row=int(np.flatnonzero(ident==name)[0]);e=examples[0]
                for is_sealed in (True,False):
                    pool.insert(0,dict(id=name,source=str(file),source_row=row,sentinel=(e["k3"],round(e["k4"]*5),is_sealed)))
        for i,rec in enumerate(pool[:count]):
            a=fields(Path(rec["source"]),("controls","u","gate","strike","forge_specimen","forge_offset"))
            j=rec["source_row"];panel=a["controls"][j,:hops].copy()
            gate=a["gate"][j,:hops].copy();strike=a["strike"][j,:hops].copy()
            key=int(rng.choice([53,67,82,98,112,127]));head=int((i*7+2)%5)
            kind=i%4;panel[:,2]=30/127
            start=min(hops//3,max(12,int(np.flatnonzero(gate)[0])+20))
            duration=[0,50,150,300][kind]
            if kind:
                ramp=np.clip(np.arange(hops)-start,0,round(duration*.001*FS/64))/max(round(duration*.001*FS/64),1)
                end=1-panel[0,:2]
                panel[:,:2]=panel[:,:2]+ramp[:,None]*(end-panel[:,:2])
            else:ramp=np.ones(hops)
            # Alternate the archive's same-force intervention and the actual played source.
            is_sealed=bool((i//4)%2)
            if "sentinel" in rec:
                key,head,is_sealed=rec["sentinel"];head=min(4,head)
                panel[:,:2]=a["controls"][j,:hops,:2];ramp=np.ones(hops);duration=-1
            u=a["u"][j,:hops*64].copy() if is_sealed else played(panel,gate,strike)
            self.ids.append(rec["id"]);self.sealed.append(is_sealed);self.trajectories.append(duration);self.gates.append(gate)
            self.xyz.append((float(panel[-1,0]),float(panel[-1,1]),head))
            for heat in (False,True):
                for h in (head,head+1):
                    c=panel.copy();c[:,3]=h/5;c[:,2]=(30+(key-30)*ramp)/127 if heat else 30/127
                    base,m=controls(c);rows.append((c,base,m,motion(c)));sources.append(u)
        c,base,m,mo=[np.stack(a).astype("f4") for a in zip(*rows)];u=np.stack(sources)
        n=len(self.ids);indices=np.arange(n)[:,None]*4+np.arange(2)
        dry=[]
        for obj in (model,warm):
            idx=indices.flatten()
            f=frames_np(obj,c[idx],base[idx],m[idx],mo[idx]);live=np.ones((len(idx),hops,1),"u1");reset=np.zeros_like(live);reset[:,0]=1
            wave=native(f,u[idx,:,None].copy(),live,reset)*1.365
            dry.append(tuple(v.detach() for v in stats(torch.from_numpy(wave).to("cuda"),torch.from_numpy(c[idx,-1,4]).to("cuda"))))
        hot=(indices+2).flatten()
        self.c,self.base,self.meta,self.motion,self.u=[torch.from_numpy(np.ascontiguousarray(arr[hot])).to("cuda")
                                                     for arr in (c,base,m,mo,u)]
        self.dry,self.warm=dry

    def measure(self,model,ids,scoring=False):
        pair=torch.as_tensor(np.array(ids)[:,None]*2+np.arange(2),device="cuda").flatten()
        c=self.c[pair]
        f=frame(model,c,self.base[pair],self.meta[pair],self.motion[pair])
        on=torch.ones((*f.shape[:2],1),dtype=torch.uint8,device="cuda");reset=torch.zeros_like(on);reset[:,0]=1
        w=1.365*render(f,self.u[pair,:,None].contiguous(),on,reset,seam=32)
        s,db,pk,am,octave=stats(w,c[:,-1,4])
        sd,dd,pd,ad,od=[z[pair] for z in self.dry];sw,_,_,_,ow=[z[pair] for z in self.warm]
        tv=(s-sd).abs().sum(-1)*.5
        gain=(db-dd).abs()
        def adjacent(a):return .5*(a[::2]-a[1::2]).abs().sum(-1)
        dry=adjacent(sd);initial=adjacent(sw);wet=adjacent(s)
        eligible=torch.maximum(dry,initial)>.02
        ratio=wet/torch.maximum(dry,initial).clamp_min(.02)
        retention=(.68-ratio).relu()*eligible
        vector=(s[::2]-s[1::2]);orig=sd[::2]-sd[1::2]
        direction=(vector*orig).sum(-1)/orig.square().sum(-1).clamp_min(1.e-8)
        # Both generated and inherited nominal body separation constrain hot K4.
        hold=c[:,0,1]>.55
        pulse=(am-torch.maximum(1.6*ad,ad+.04)).relu()*hold
        target=.07*((c[:,:,2].amax(-1)*127-30)/97).clamp(0,1)
        upper=.22+.31*((c[:,:,2].amax(-1)*127-30)/97).clamp(0,1)
        # Pressure above the line threshold is measured before fixed terminal gain or any safety knee.
        terminal=1.995262315
        peakpen=(terminal*pk-torch.maximum(terminal*pd,.90*torch.ones_like(pd))).relu()
        compress=(terminal*w.abs()-.5).relu().square().mean()
        octave_excess=(octave-torch.maximum(od,ow).clamp_min(-1.)-1.5).relu()
        loss=(.20*(gain-.65).relu().mean()+.20*(gain-2.4).relu().amax()+.7*retention.mean()+
              .35*retention.amax()+.12*((.15-direction).relu()*(ratio.detach()<.68)*eligible).mean()+
              2.5*((target-tv).relu()+(tv-upper).relu()).mean()+.22*pulse.mean()+
              .55*peakpen.amax()+.45*peakpen.mean()+.04*compress+.08*octave_excess.mean()+.025*octave_excess.max())
        return loss,dict(gain=gain,ratio=ratio,eligible=eligible,pulse=pulse,tv=tv,peak=pk,
                         octave_excess=octave_excess,stronger_than_3db=(terminal*w.abs()>.84).float().mean(-1))


@torch.no_grad()
def audit(scenes,model,batch=32):
    groups={}
    for i in range(0,len(scenes.ids),batch):
        _,output=scenes.measure(model,np.arange(i,min(i+batch,len(scenes.ids))))
        for k,v in output.items():groups.setdefault(k,[]).append(v.cpu().numpy())
    groups={k:np.concatenate(v) for k,v in groups.items()}
    e=groups["eligible"];ratio=groups["ratio"][e]
    def per(i):
        z=np.repeat(np.array(i),2); g=groups["gain"][z]; p=groups["peak"][z]
        return dict(n=int(z.sum()),gain_median=float(np.median(g)),gain_p90=float(np.percentile(g,90)),
                    gain_max=float(g.max()),peak=float(p.max()),over_one=int((p>1).sum()),
                    compression_over_3db_fraction=float(groups["stronger_than_3db"][z].mean()))
    return dict(n=len(e),min_K4_ratio=float(ratio.min()) if len(ratio) else 1.,K4_fails=int((ratio<.6).sum()),eligible=int(e.sum()),
                median_tv=float(np.median(groups["tv"])),new_ripple=float(groups["pulse"].mean()),
                octave_excess_p90_db=float(np.percentile(groups["octave_excess"],90)),octave_excess_worst_db=float(groups["octave_excess"].max()),
                all=per(np.ones(len(e),bool)),sealed=per(scenes.sealed),played=per(~np.array(scenes.sealed)),
                movement={str(k):per(np.array(scenes.trajectories)==k) for k in sorted(set(scenes.trajectories))})
