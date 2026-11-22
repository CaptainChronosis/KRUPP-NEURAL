"""Torch preparation of physical V9 frames and actual stateful adjoint."""
import numpy as np
import torch
from physical import controls,motion
from render9 import render


def prepare_arrays(c,half=False):
    base,meta=controls(c,half)
    taper=1.
    if half:
        full=controls(c,False)[0]
        a=full[:,:12];r=np.sqrt(a*a+full[:,12:24]**2)
        t=np.clip((a/(r+1.e-12)-.0911)/(.2845-.0911),0,1);taper=t*t*(3-2*t)
    return base,meta,motion(c,half),taper


def frame(model,c,base,meta,movement,taper=1.):
    pick,gain=model.physical_readout(base,meta,c,taper)
    h=model.hot_field(c)
    return torch.cat((base[...,:36],pick,gain.unsqueeze(-1),base[...,49:51],h[...,:2],
                      base[...,51:],h[...,2:4],movement.unsqueeze(-1)),-1)


def prepared_batch(c,half=False):
    values=[prepare_arrays(row,half) for row in c]
    converted=[np.stack(x).astype("f4") for x in zip(*values)]
    return converted


def audio(model,c,u,half=False,device="cuda",pre=None):
    if pre is None:pre=prepared_batch(c,half)
    tensor=lambda a: torch.as_tensor(a,device=device)
    b,m,mo,t=map(tensor,pre)
    fy=frame(model,tensor(c),b,m,mo,t if half else 1.).contiguous()
    rows,hops=c.shape[:2]
    live=torch.ones((rows,hops,1),dtype=torch.uint8,device=device);reset=torch.zeros_like(live);reset[:,0]=1
    return render(fy,tensor(u[...,None]).contiguous(),live,reset,half=half,seam=24)
