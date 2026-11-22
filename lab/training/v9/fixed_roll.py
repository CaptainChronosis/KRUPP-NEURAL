"""Fixed-size train/validation checkpoint probes using the audited loss on native CPU audio."""
import argparse
import time
import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from common import *
from field import Field
import hot
from codegen9 import native


class HostAllocations(TorchFunctionMode):
    """Run the original objective unchanged; route its explicit tensor placement to CPU."""
    def __torch_function__(self,func,types,args=(),kwargs=None):
        def device(x):
            return "cpu" if isinstance(x,(str,torch.device)) and str(x)=="cuda" else x
        kwargs=dict(kwargs or {})
        if "device" in kwargs:kwargs["device"]=device(kwargs["device"])
        if func.__name__=="to":args=tuple(device(v) for v in args)
        return func(*args,**kwargs)


def host_forward(f,u,on,reset,seam):
    assert seam==32
    return torch.from_numpy(native(f.contiguous().numpy(),u.contiguous().numpy(),on.numpy(),reset.numpy()))


def probe(scene,model,indices):
    acoustic,control=scene.measure(model,indices)
    z=model.hot.tanh()
    regularizer=.012*z.square().mean()+.004*z.diff(dim=0).square().mean()
    return dict(objective=float(acoustic+regularizer),audio_loss=float(acoustic),regularization=float(regularizer),
                median_abs_gain_db=float(control["gain"].median()),peak_pre_terminal=float(control["peak"].max()),
                max_positive_octave_excess=float(control["octave_excess"].max()))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument("--follow",action="store_true")
    p.add_argument("--run",type=Path,default=DEST/"run-01");args=p.parse_args();run=args.run
    torch.set_num_threads(1);hot.render=host_forward
    fixed=Field().eval();fixed.load_state_dict(torch.load(run/"preburn-register/checkpoint.pt",map_location="cpu",weights_only=False)["model"])
    warm=Field().eval()
    log=run/"FIXED_LOSS.json";rows=read(log)["rows"] if log.exists() else []
    with HostAllocations():
        scenes=[hot.Scenes(run,fixed,warm,key,48,384,0) for key in ("train","val")]
        ids=np.arange(1,48,2)
        sets={k:[s.ids[i] for i in ids] for s,k in zip(scenes,("train","val"))}
        if set(sets["train"]) & set(sets["val"]):raise ValueError("Overlapping fixed train/validation reference")
        assert not torch.cuda.is_initialized()
        while True:
            known={r["checkpoint"] for r in rows}
            for f in sorted(run.glob("hot*/checkpoint.pt"),key=lambda a:a.stat().st_mtime):
                if str(f) in known:continue
                ck=torch.load(f,map_location="cpu",weights_only=False)
                fixed.load_state_dict(ck["model"])
                a,b=(probe(s,fixed,ids) for s in scenes)
                rows.append(dict(step=ck["step"],checkpoint=str(f),sha256=sha(f),train=a,validation=b,
                                 held_minus_train=b["objective"]-a["objective"]))
                save(log,dict(source=sha(HERE/"hot.py"),monitor=sha(HERE/"fixed_roll.py"),native=sha(CORE/"bridge_step.h"),
                     n_per_fold=len(ids),seconds=384*64/44100,heads_per_gesture=2,
                     notes="Same training objective, weights, control distribution recipe and group size for both folds. Training fold is a diagnostic subset. Gap reflects acoustics plus possible generalization error. CPU-only identical-state replay, read-only optimizer.",ids=sets,rows=rows))
                print(ck["step"],a["objective"],b["objective"],flush=True)
            state=read(run/"STATUS.json")["status"]
            if not args.follow or state in ("paused","completed-awaiting-native","hot-pilot-held"):break
            time.sleep(35)


if __name__=="__main__":main()
