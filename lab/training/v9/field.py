"""Fresh, training-only coefficient generator baked onto the instrument's actual Q12 atlas."""
import argparse
import re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import H2, HERE, DEST, save, sha

DECL = "static const short kn7_local[6][81][55]="


def geometry():
    code = (H2 / "v7_atlas.h").read_text()
    before, data = code.split(DECL)
    def floats(name):
        text = before.split(name, 1)[1].split("=", 1)[1].split(";", 1)[0]
        return np.array(re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?",text), "f4")
    centers = floats("kn7_center").reshape(81,2)
    inv = floats("kn7_inv_radius2").reshape(81)
    raw = np.array(re.findall(r"-?\d+",data.split(";",1)[0]), "i2").reshape(6,81,55)
    return before, centers, inv, raw


def basis(xy, centers, inv):
    d = (xy.unsqueeze(-2) - centers).square().sum(-1)
    weights = (1 - d * inv).clamp_min(0).pow(3)
    total = weights.sum(-1, keepdim=True)
    fallback = torch.nn.functional.one_hot(d.argmin(-1), len(inv)).to(weights.dtype)
    return torch.where(total > 1.e-12, weights / total.clamp_min(1.e-12), fallback)


def interpolate(table, weights, sweep):
    position = (5 * sweep).clamp(0, 5)
    head = position.long().clamp_max(4)
    # A batched dense multiplication amortizes all head evaluations on the GPU.
    all_heads = (weights @ table.permute(1,0,2).flatten(1)).unflatten(-1, (6, table.shape[-1]))
    index = head[...,None,None].expand(*head.shape,1,table.shape[-1])
    a,b=(all_heads.gather(-2, index+k).squeeze(-2) for k in (0,1))
    return torch.lerp(a,b,(position-head).unsqueeze(-1))


def q12(x):
    quantized = (x*4096).round().clamp(-32768,32767)/4096
    return x + (quantized-x).detach()


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        _, centers, inv, raw = geometry()
        self.register_buffer("sites",torch.tensor(centers))
        self.register_buffer("inv",torch.tensor(inv))
        self.register_buffer("original",torch.from_numpy(raw[:,:,42:55].astype("f4")/4096))
        x,y=self.sites.T
        features=torch.stack([x,y,x*y,x.square(),y.square(),(torch.pi*x).sin(),(torch.pi*y).sin()],-1)
        heads=torch.eye(6)[:,None,:].expand(-1,81,-1)
        self.register_buffer("inputs",torch.cat((features.expand(6,-1,-1),heads),-1))
        self.generator=nn.Sequential(nn.Linear(13,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,13))
        nn.init.zeros_(self.generator[-1].weight);nn.init.zeros_(self.generator[-1].bias)
        self.local=nn.Parameter(torch.zeros(6,81,13))
        self.hot=nn.Parameter(torch.zeros(6,32,4))
        self.register_trim=nn.Parameter(torch.zeros(3,3,6))
        self.body_level=nn.Parameter(torch.zeros(81))
        self.register_buffer("span",torch.tensor([.28]*12+[.90]))

    def body_table(self):
        b=self.original+self.span*(self.generator(self.inputs)+self.local).tanh()
        return q12(torch.cat((b[...,:12],b[...,12:]+1.5*self.body_level.tanh()[None,:,None]),-1))

    def correction(self,c):
        return interpolate(self.body_table()-self.original,basis(c[...,:2], self.sites,self.inv),c[...,3])

    def hot_field(self,c):
        weights=basis(c[...,:2],self.sites[:32],self.inv[:32])
        z=interpolate(q12(self.hot.tanh()),weights,c[...,3])
        h=((127*c[...,2]-30)/97).clamp(0,1)
        h=h.square()*(3-2*h)
        return torch.stack((1-h*(.25+.25*z[...,0]),1-h*(.175+.175*z[...,1]),
                           h*(.32+.08*z[...,2]),torch.exp2(h*(.10+.40*z[...,3]))),-1)

    def register_db(self,c):
        # Trilinear Q12 octave gain. Calibration is fitted only on even training keys.
        x,y=(2*c[...,:2]).unbind(-1);k=(2.75+torch.log2(c[...,4]/440)).clamp(0,5)
        ix=x.long().clamp(0,1);iy=y.long().clamp(0,1);ik=k.long().clamp(0,4)
        t=q12((4.5/6.020599913)*self.register_trim.tanh())
        def row(dy,dx):
            return torch.lerp(t[iy+dy,ix+dx,ik],t[iy+dy,ix+dx,ik+1],k-ik)
        return 6.020599913*torch.lerp(torch.lerp(row(0,0),row(0,1),x-ix),
                                      torch.lerp(row(1,0),row(1,1),x-ix),y-iy)

    def physical_readout(self,base,meta,c,taper=1.):
        """At actual physical controls, meta stores unbounded parent+local and raw local log gain."""
        d=self.correction(c)
        q=meta[...,:12]
        delta=.82*((q+d[...,:12]).clamp(-1,1)-q.clamp(-1,1))
        pickup=base[...,36:48]+delta*meta[...,13:16].repeat_interleave(4,-1)*taper
        gain=base[...,48]*torch.exp2((meta[...,12]+d[...,12]).clamp(-3,6)-meta[...,12].clamp(-3,6)
                                     +self.register_db(c)/6.020599913)
        return pickup,gain

    def export(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        prefix,xy,inv,raw=geometry()
        raw[:,:,42:]=np.rint(self.body_table().detach().cpu().numpy()*4096).astype("i2")
        hot=np.rint(self.hot.detach().tanh().cpu().numpy()*4096).astype("i2")
        reg=np.rint((4.5/6.020599913)*self.register_trim.detach().tanh().cpu().numpy()*4096).astype("i2")
        def values(a):
            if a.ndim==0:
                return str(int(a)) if a.dtype.kind in "iu" else float(a).hex()+"f"
            return "{"+",".join(values(row) for row in a)+"}"
        atlas=folder/"v7_atlas.h"; header=folder/"kn9_field.h"
        atlas.write_text(prefix+DECL+values(raw)+";\n",encoding="ascii")
        code=(HERE/"kn9_field.h.in").read_text()
        header.write_text(code.replace("KN9_REGISTER_VALUES",values(reg)).replace("KN9_XY_VALUES",values(xy[:32])).replace("KN9_INV_VALUES",values(inv[:32]))
                          .replace("KN9_HOT_VALUES",values(hot)),encoding="ascii")
        return {p.name:sha(p) for p in (atlas,header)}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fixture",type=Path,default=DEST/"fixture")
    args=p.parse_args();torch.manual_seed(911);model=Field()
    with torch.no_grad():
        model.local.uniform_(-.1,.1);model.hot.uniform_(-.2,.2);model.register_trim.uniform_(-.3,.3)
    save(args.fixture/"FIXTURE.json",{"nontrained":True,"weights":model.export(args.fixture)})
