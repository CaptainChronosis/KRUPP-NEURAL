"""Continuous local interpolation of individually fitted physical instruments."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial import Delaunay

MATERIALS=("METAL","SKIN","BOW","THROAT","WOOD","GLASS","FIDDLE","REED","TINE","PIPE")
FAMILIES=MATERIALS[:4]
# Rows allocate physical influence to the 4x3 body parameters. The bowed
# membrane bridge draws on both its string and its stretched support.
OWNERS=np.float64([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,1,0,0],
                   [0,0,1,0],[0,.38,.62,0],[0,0,0,1],[1,0,0,0],[0,0,0,1]])


def triangle_stencil(xy,tri):
    simplex=tri.find_simplex(xy,tol=1e-10)
    if np.any(simplex<0):raise ValueError("Acoustic map does not cover the playable rectangle")
    transform=tri.transform[simplex]
    ab=np.einsum("hij,hj->hi",transform[:,:2],xy-transform[:,2])
    bary=np.clip(np.column_stack((ab,1-ab.sum(1))),0,1)
    nodes=tri.simplices[simplex]
    return np.column_stack((nodes,nodes[:,0])),np.column_stack((bary/bary.sum(1,keepdims=True),np.zeros(len(xy))))


def stencil(xy,centers,tri=None):
    xy=np.asarray(xy,dtype=np.float64);centers=np.asarray(centers,dtype=np.float64)
    if (xy.ndim!=2 or xy.shape[1]!=2 or centers.shape!=(16,2) or not np.isfinite(xy).all() or
        np.min(xy)<0 or np.max(xy)>1):raise ValueError("Need normalized XY frames and sixteen fitted landmarks")
    if tri is not None:return triangle_stencil(xy,tri)
    dis=np.linalg.norm(xy[:,None,:]-centers[None,:,:],axis=2)
    order=np.argsort(dis,axis=1,kind="stable")[:,:5]
    sorted_dis=np.take_along_axis(dis,order,axis=1);d=sorted_dis[:,:4]
    R=.5*(sorted_dis[:,3:4]+sorted_dis[:,4:5])
    # The midpoint stays symmetric when the fourth and fifth neighbors change
    # rank. The exchanged coefficient and its derivative vanish at that seam.
    weight=(np.maximum(0.,1.-d/np.maximum(R,1.e-14))/np.maximum(d,1.e-12))**2
    total=weight.sum(1,keepdims=True)
    if np.any(total==0):
        return triangle_stencil(xy,Delaunay(centers))
    weight/=total
    exact=d[:,0]<1.e-7
    weight[exact]=[1.,0.,0.,0.]
    return order[:,:4],weight


def k3_physical(raw,nominal,pushed):
    t=np.clip((np.asarray(raw,dtype=np.float64)*127-32)/78,0.,1.)
    t=(t*t*(3-2*t))[:,None,None]
    return np.ascontiguousarray(nominal+(pushed-nominal)*t,dtype="f4")


def physical(item):
    lo=np.asarray(item["nominal"],dtype="f8");hi=np.asarray(item["pushed"],dtype="f8")
    mix=np.asarray(item["body_mix"],dtype="f8")
    if lo.shape!=(4,3) or hi.shape!=(4,3) or mix.shape!=(10,):raise ValueError("Malformed physical landmark")
    if not all(np.isfinite(x).all() for x in (lo,hi,mix)) or max(abs(lo).max(),abs(hi).max())>1:
        raise ValueError("Invalid physical parameter")
    if min(mix)<0 or abs(mix.sum()-1)>1.e-5:raise ValueError("Landmark materials must sum to one")
    return lo,hi,mix/mix.sum()


class Field:
    def __init__(self,map_file,bank_file):
        amap=json.loads(Path(map_file).read_text());bank=json.loads(Path(bank_file).read_text())
        if amap["schema"]!="krupp-acoustic-map-v1" or bank["schema"]!="krupp-physical-landmarks-v1":
            raise ValueError("Expected measured acoustic map and matching individually fitted bank")
        if hashlib.sha256(Path(map_file).read_bytes()).hexdigest()!=bank["acoustic_map_sha256"]:
            raise ValueError("Physical fits refer to another acoustic map")
        ids=[m["id"] for m in amap["landmarks"]]
        fitted={m["id"]:m for m in bank["landmarks"]}
        if len(set(ids))!=16 or set(fitted)!=set(ids) or len(bank["landmarks"])!=16:
            raise ValueError("Completeness error in sixteen-landmark bank")
        self.centers=np.float64([m["xy"] for m in amap["landmarks"]])
        if (np.min(self.centers)<0 or np.max(self.centers)>1 or not np.isfinite(self.centers).all() or
                len(np.unique(np.round(self.centers,7),axis=0))!=16):raise ValueError("Degenerate acoustic map")
        for name,point in zip(("glock","kettle","cello","vowel"),((0,0),(1,0),(0,1),(1,1))):
            if not np.array_equal(self.centers[ids.index(name)],point):raise ValueError(f"Missing fixed corner {name}")
        self.records=[dict(fitted[n]) for n in ids];self.ids=ids
        for record in self.records:
            cloud=list(record.get("cloud",[]))
            if cloud:
                origin=physical(record);first=physical({**record,**cloud[0]})
                if all(np.allclose(a,b,atol=1.e-7,rtol=0.) for a,b in zip(origin,first)):cloud=cloud[1:]
            record["cloud"]=cloud
        # A regular, cyclic five-point boundary has no unique four-neighbor
        # cardinal stencil at its circumcenter. Use one continuous Delaunay
        # field for that whole map rather than switch schemes mid-gesture.
        tri=Delaunay(self.centers);self.tri=None
        for i,j,k in tri.simplices:
            a,b,c=self.centers[[i,j,k]]
            circ=np.linalg.solve(2.*np.vstack((b-a,c-a)),[b@b-a@a,c@c-a@a])
            dist=np.sort(np.linalg.norm(self.centers-circ,axis=1))
            if np.all((circ>=0)&(circ<=1)) and dist[4]-dist[0]<1.e-9:
                self.tri=tri;break
        counts=[len(r.get("cloud",[])) for r in self.records]
        if len(set(counts))!=1:raise ValueError("Each landmark needs the same number of verified local specimens")
        self.specimens=counts[0]+1
        tables=[]
        for rank in range(self.specimens):
            lst=[]
            for r,center in zip(self.records,self.centers):
                if not np.allclose(r["xy"],center,atol=1.e-7,rtol=0):raise ValueError("Landmark XY mismatches the map")
                v=r if not rank else {**r,**r["cloud"][rank-1]}
                lst.append(physical(v))
            tables.append(tuple(np.stack(v) for v in zip(*lst)))
        self.tables=tables

    def evaluate(self,controls,specimen=0,offset=0.):
        if not 0<=specimen<self.specimens:raise ValueError("Unknown verified specimen")
        if not np.isfinite(offset) or abs(offset)>.35 or (specimen==0 and offset!=0):
            raise ValueError("Variation must stay inside the verified neighboring specimen interval")
        n,w=stencil(controls[:,:2],self.centers,self.tri)
        base,hot,route=self.tables[specimen]
        if offset:
            adjacent=int(np.clip(specimen+(1 if offset>0 else -1),0,self.specimens-1))
            other=self.tables[adjacent]
            base,hot,route=(a+abs(offset)*(b-a) for a,b in zip((base,hot,route),other))
        routes=route[n]; mix=np.einsum("hk,hkj->hj",w,routes)
        mass=w[:,:,None]*(routes@OWNERS)
        total=mass.sum(1)
        # Inactive dimensions remain at the local euclidean blend, so the full
        # vector is exactly recoverable when a calibration point is revisited.
        def interpolate(p):
            weighted=np.einsum("hki,hkij->hij",mass,p[n])
            fallback=np.einsum("hk,hkij->hij",w,p[n])
            return np.divide(weighted,total[:,:,None],out=fallback,where=total[:,:,None]>1.e-15)
        theta=k3_physical(controls[:,2],interpolate(base),interpolate(hot))
        return theta,np.ascontiguousarray(mix,dtype="f4")
