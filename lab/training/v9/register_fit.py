"""Fit bounded family and register levels on even MIDI keys; score untouched odd keys."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.optimize import lsq_linear
from common import *
from field import Field,basis
from physical import controls,trace,helpers
from live_force import played,exciter


def reference_levels():
    with np.load(TEACH/"calibration-train.npz",allow_pickle=False) as data:
        levels={}
        for ident,y,g in zip(data["name"],data["target"],data["gate"]):
            on=np.flatnonzero(g>0)[0]*64
            segment=y[on+7938:on+25578]
            levels.setdefault(str(ident),[]).append(10*np.log10(np.mean(segment**2)+1.e-12))
        return {s:float(np.median(v)) for s,v in levels.items()}


def collect(row):
    site,xy,key,vel,k3,k4=row
    H=480;gate=np.zeros(H,"f4");gate[8:430]=vel/127
    strike=np.zeros_like(gate);strike[8]=vel/127
    c=np.broadcast_to(np.float32([xy[0],xy[1],k3/127,k4/127,440*2**((key-69)/12)]),(H,5)).copy()
    b,meta=controls(c[:1])
    source=played(c,gate,strike);tape=trace(np.tile(b,(H,1)),c,source)
    y=tape[:,13]*1.365
    body=tape[8*64+7938:8*64+25578,:13].astype("f8")*1.365
    # The exact held RMS is a small Gram quadratic for any legal pickup change.
    # Preserve 48 sample vectors spanning all modes' positive/negative extrema too.
    peaks=np.unique(np.r_[tape[:,:13].argmin(0),tape[:,:13].argmax(0),
                          np.argpartition(abs(y),-22)[-22:]])
    return dict(site=site,key=key,velocity=vel,k3=k3,k4=k4,c=c[0],b=b[0],m=meta[0],cov=body.T@body/len(body),
                peaks=tape[peaks,:13].astype("f4")*1.365)


def init():
    torch.set_num_threads(1)


def collect_all(path):
    landmarks=read(PROJECT/"verification/instrument_atlas_32/ACOUSTIC_MAP.json")["landmarks"]
    plan=[]
    for i,s in enumerate(landmarks):
        xy=np.round(127*np.array(s["xy"]))/127
        for key in (42,48,50,52,54,56,58,60,62,64,66,68,70,72,78,84,49,53,57,61,65,69,71):
            for k3,k4,vel in ((0,32,96),(30,32,96),(30,88,96)):
                plan.append((s["id"],xy,key,vel,k3,k4))
            if key in (49,57,65,71):
                for vel in (64,112):plan.append((s["id"],xy,key,vel,30,32))
    helpers();exciter()
    with ProcessPoolExecutor(5,initializer=init) as ex:rows=list(ex.map(collect,plan,chunksize=12))
    save(path,dict(rows=rows,force=sha(CORE/"exciter.c"),motion=sha(HERE/"physical.py"),
                   source=sha(HERE/"register_fit.py")))


def measures(model,rows):
    c=torch.tensor(np.stack([r["c"] for r in rows]));b=torch.tensor(np.stack([r["b"] for r in rows]))
    m=torch.tensor(np.stack([r["m"] for r in rows]));cvar=np.stack([r["cov"] for r in rows])
    with torch.no_grad():pick,gain=model.physical_readout(b,m,c)
    v=np.column_stack((pick.numpy(),np.ones(len(c))))*gain.numpy()[:,None]
    db=10*np.log10(np.maximum(1.e-12,np.einsum("ni,nij,nj->n",v,cvar,v)))
    peak=np.array([abs(r["peaks"]@vv).max() for r,vv in zip(rows,v)])
    return c,db,peak


def system(model,controls):
    c=controls.numpy();B=basis(controls[:,:2],model.sites,model.inv).numpy()
    n=len(c);L=np.zeros((n,54));coords=np.column_stack((2*c[:,1],2*c[:,0],np.clip(2.75+np.log2(c[:,4]/440),0,5)))
    idx=np.minimum(coords.astype(int),[1,1,4]);f=coords-idx
    for dy in (0,1):
        for dx in (0,1):
            for dk in (0,1):
                j=(idx[:,0]+dy)*18+(idx[:,1]+dx)*6+idx[:,2]+dk
                L[np.arange(n),j]+=(f[:,0] if dy else 1-f[:,0])*(f[:,1] if dx else 1-f[:,1])*(f[:,2] if dk else 1-f[:,2])
    return np.column_stack((B,L))


def fit(path,run):
    dataset=torch.load(path,map_location="cpu",weights_only=False)
    if dataset["force"]!=sha(CORE/"exciter.c"):raise ValueError("Changed held-onset force")
    rows=dataset["rows"];sel=read(run/"BODY.json")["selected"]
    ck=torch.load(sel["path"],map_location="cpu",weights_only=False);model=Field();model.load_state_dict(ck["model"])
    c,levels,peaks=measures(model,rows);ref=reference_levels();goal=np.array([ref[r["site"]] for r in rows])
    keys=np.array([r["key"] for r in rows]);vel=np.array([r["velocity"] for r in rows]);site=np.array([r["site"] for r in rows])
    ks=np.array([r["k3"] for r in rows]);heads=np.array([r["k4"] for r in rows])
    train=(keys%2==0)&(vel==96);test=(keys%2==1)&(vel==96)
    A=system(model,c);X=A[train];target=goal[train]-levels[train]
    # Acoustic rulers establish family loudness. Reject a hot per-note jump to
    # avoid purchasing one violin gain increase with a clipped neighboring body.
    limit=20*np.log10(.75/peaks[train].clip(.00001))
    target=np.clip(np.minimum(target,limit),-8,13)
    ts=site[train];adjX=[];adjy=[]
    for name in sorted(set(ts)):
        i=ts==name
        adjX.extend(np.sqrt(.8)*(X[i]-X[i].mean(0)))
        adjy.extend(np.sqrt(.8)*(target[i]-np.median(target[i])))
    # Smooth adjacent pitch knots and discourage nearby body centroids diverging.
    reg=np.eye(135)*np.r_[np.ones(81)*.7,np.ones(54)*1.2]
    deriv=[]
    for i in range(81,135):
        if (i-81)%6:
            v=np.zeros(135);v[i]=1.8;v[i-1]=-1.8;deriv.append(v)
    left=np.vstack((X,np.array(adjX),reg,np.array(deriv)))
    rhs=np.r_[target,adjy,np.zeros(135+len(deriv))]
    span=np.r_[np.full(81,8.96),np.full(54,4.48)]
    res=lsq_linear(left,rhs,bounds=(-span,span),tol=1.e-7,max_iter=100)
    z=res.x
    def push(amount):
        with torch.no_grad():
            model.body_level.copy_(torch.from_numpy(np.arctanh(amount*z[:81]/(1.5*6.020599913))).float())
            model.register_trim.copy_(torch.from_numpy(np.arctanh(amount*z[81:]/4.5).reshape(3,3,6)).float())
    def report(db,pk):
        out={}
        for name in sorted(set(site)):
            take=test&(site==name)&(ks==30)&(heads==32)
            l=db[take]
            out[name]={"n":int(take.sum()),"median_dbfs":float(np.median(l)),
                       "p90_p10_spread_db":float(np.ptp(np.percentile(l,[10,90]))),
                       "target_dbfs":ref[name],"max_unit_peak_projection":float(pk[site==name].max())}
        return out
    root=report(levels,peaks);trials=[]
    # The dose choice uses *only even train cases* and the headroom of their
    # recorded trajectories. Odd keyboard checks evaluate the selected dose once.
    best=(float("inf"),0.)
    for amount in (0.,.45,.70,.85,1.):
        push(amount);_,a,pk=measures(model,rows)
        overload=np.maximum(0,pk[train]-.82)
        score=float(np.mean(abs(a[train]-goal[train]))+12*overload.mean()+2*overload.max())
        trials.append(dict(dose=amount,train_score=score,train_peak=float(pk[train].max())))
        if score<best[0]:best=(score,amount)
    push(best[1]);_,post,pe=measures(model,rows)
    folder=run/"preburn-register";folder.mkdir(exist_ok=True)
    ck["model"]=model.state_dict();ck["calibration"]="train-even-register";weights=folder/"checkpoint.pt";save(weights,ck)
    exp=model.export(folder);doc=dict(selected_step=ck["step"],qualification="offline preburn audition only",checkpoint=str(weights),
        checkpoint_sha256=sha(weights),weights=exp,register_bytes=108,basis="Even MIDI only: fixed 32 families, two specimens, K3 0 and 30; odd MIDI and other velocities withheld.",
        train_rows=int(train.sum()),test_rows=int(test.sum()),dose=best[1],training_proposals=trials,
        before=root,after=report(post,pe),held_mae_before=float(abs(levels[test]-goal[test]).mean()),
        held_mae_after=float(abs(post[test]-goal[test]).mean()),max_db_trim=float(max(abs(post-levels))),
        limits="Mono pre-knee, native-force model. Headroom extrema are projections. Exact-image stereo/chord and root independent chromatic tests decide promotion.")
    save(folder/"FIT.json",doc);print("Register candidate",best,"held",doc["held_mae_before"],doc["held_mae_after"],folder,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("collect","fit"))
    parser.add_argument("--run",type=Path,default=DEST/"run-01");parser.add_argument("--input",type=Path,default=DEST/"register-train.pt")
    ns=parser.parse_args();torch.set_num_threads(2)
    collect_all(ns.input) if ns.action=="collect" else fit(ns.input,ns.run)
