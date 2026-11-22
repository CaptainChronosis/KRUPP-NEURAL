"""Continuous four-neighbor physical interpolation on the measured 32-site map."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from landmark_mix import k3_physical


SPEC_FILE=Path(__file__).with_name("atlas32_model_spec.json")
SPEC=json.loads(SPEC_FILE.read_text())
MATERIALS=tuple(SPEC["materials"]);FAMILIES=tuple(SPEC["block_order"])
OWNERS=np.float64([row["owners"] for row in SPEC["material_definitions"]])
IDS=tuple(row["id"] for row in SPEC["landmarks"])


class Geometry:
    def __init__(self,centers):
        self.centers=np.float64(centers)
        if (self.centers.shape!=(32,2) or not np.isfinite(self.centers).all() or
            np.any((self.centers<0)|(self.centers>1)) or len(np.unique(self.centers.round(7),axis=0))!=32):
            raise ValueError("Expected 32 different measured sites in the unit square")
        self.tri=Delaunay(self.centers)

    def weights(self,xy):
        xy=np.asarray(xy,dtype="f8")
        if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or np.any((xy<0)|(xy>1)):
            raise ValueError("Physical XY is outside the measured rectangle")
        ds=np.linalg.norm(self.centers[None,:,:]-xy[:,None,:],axis=2)
        ordered=np.argsort(ds,axis=1,kind="stable")[:,:5]
        distances=np.take_along_axis(ds,ordered,axis=1)
        # The four nearest instruments contribute. At a fourth/fifth exchange
        # the outgoing and incoming weights are both zero with zero slope.
        d=distances[:,:4];R=distances[:,4:5]
        raw=(np.maximum(0.,1.-d/R)/np.maximum(1.e-12,d))**2
        total=raw.sum(1,keepdims=True)
        if np.any(total<1.e-20):
            raise ValueError("Five exactly equidistant sites make the measured local stencil singular")
        weight=raw/total;ids=ordered[:,:4]
        # Firmware positions and scores are float32, stored landmarks double.
        exact=d[:,0]<1.e-7
        if exact.any():weight[exact]=[1.,0.,0.,0.]
        return ids,weight


def physical(item):
    lo=np.float64(item["nominal"]);hi=np.float64(item["pushed"]);mix=np.float64(item["body_mix"])
    if lo.shape!=(4,3) or hi.shape!=(4,3) or mix.shape!=(len(MATERIALS),):
        raise ValueError("Expected two 4×3 physical calibrations and a 27-way material route")
    if not all(np.isfinite(v).all() for v in (lo,hi,mix)) or max(abs(lo).max(),abs(hi).max())>1:
        raise ValueError("Unbounded acoustic calibration")
    if mix.min()<0 or abs(mix.sum()-1)>1.e-5:raise ValueError("Invalid material coupling")
    return lo,hi,mix/mix.sum()


class Field:
    def __init__(self,map_file,bank_file):
        amap=json.loads(Path(map_file).read_text());bank=json.loads(Path(bank_file).read_text())
        if len(amap["landmarks"])!=32 or amap.get("preliminary") is not False:
            raise ValueError("Need the trained 32-site real-recording map")
        if bank.get("acoustic_map_sha256")!=hashlib.sha256(Path(map_file).read_bytes()).hexdigest():
            raise ValueError("Measured map and physical fits disagree")
        self.ids=[row["id"] for row in amap["landmarks"]];rows={r["id"]:r for r in bank["landmarks"]}
        if len(rows)!=32 or set(self.ids)!=set(IDS) or set(rows)!=set(IDS):raise ValueError("Missing instrument fit")
        self.geometry=Geometry([row["xy"] for row in amap["landmarks"]]);self.centers=self.geometry.centers
        self.records=[rows[n] for n in self.ids];self.specimens=6;specimens=[]
        for r,xy in zip(self.records,self.centers):
            if not np.allclose(r["xy"],xy,rtol=0,atol=1.e-7):raise ValueError("Misregistered instrument")
            cloud=list(r["cloud"])
            if len(cloud)==6:
                if not all(np.allclose(a,b,rtol=0,atol=1.e-6) for a,b in zip(physical(r),physical({**r,**cloud[0]}))):
                    raise ValueError("Canonical instrument differs from rank zero")
                cloud=cloud[1:]
            if len(cloud)!=5:raise ValueError("Expected six verified local specimens")
            specimens.append([physical(r)]+[physical({**r,**v}) for v in cloud])
        self.tables=[tuple(np.stack(v) for v in zip(*(s[rank] for s in specimens))) for rank in range(6)]

    def evaluate(self,controls,specimen=0,offset=0.):
        if not 0<=specimen<6 or not np.isfinite(offset) or abs(offset)>.35 or (not specimen and offset):
            raise ValueError("Unknown physical specimen")
        ids,w=self.geometry.weights(controls[:,:2]);lo,hi,route=self.tables[specimen]
        if offset:
            adjacent=self.tables[int(np.clip(specimen+np.sign(offset),0,5))]
            lo,hi,route=(a+abs(offset)*(b-a) for a,b in zip((lo,hi,route),adjacent))
        projected=route[ids];mix=np.einsum("hk,hkm->hm",w,projected)
        mass=w[:,:,None]*(projected@OWNERS);total=mass.sum(1)[:,:,None]
        def interpolate(v):
            exact=np.einsum("hkb,hkbp->hbp",mass,v[ids])
            fallback=np.einsum("hk,hkbp->hbp",w,v[ids])
            return np.divide(exact,total,out=fallback,where=total>1.e-15)
        return k3_physical(controls[:,2],interpolate(lo),interpolate(hi)),np.ascontiguousarray(mix,dtype="f4")
