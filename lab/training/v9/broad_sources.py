"""Index every eligible single-key source for causal upper-range interventions; read-only on the seal."""
import numpy as np
from common import *
from stored_npz import fields


def main():
    stamp=read(SEAL);manifest=Path(stamp["manifest_path"])
    if sha(manifest)!=stamp["manifest_sha256"]:raise RuntimeError("Unexpected sealed source manifest")
    doc=read(manifest)
    records=[r for r in read(DEST/"cache/CACHE.json")["rows"] if r["split"].startswith("val")]
    counts={}
    for fold,min_hops in (("train",384),("train_long",1024)):
        n=0;total=0
        for sh in doc["splits"][fold]["shards"]:
            p=manifest.parent/sh["path"];d=fields(p,("controls","gate","clip_id"))
            c=d["controls"];total+=len(c)
            if c.shape[1]<min_hops:continue
            # The live-force rebuild uses the keyed source frequency and gate of each performance.
            ok=(np.ptp(c[:,:,4],axis=1)<.01)&(d["gate"][:,:min_hops].max(1)>0)
            for i in np.flatnonzero(ok):
                records.append(dict(id=str(d["clip_id"][i]),source=str(p),source_row=int(i),split=fold))
                n+=1
        counts[fold]=dict(eligible=n,available=total)
    ids=[r["id"] for r in records]
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate sealed clip identity")
    save(DEST/"BROAD_SOURCES.json",dict(rows=records,counts=counts,seal=stamp["manifest_sha256"],
         rationale="Unmodified held folds. Counterfactual training pairs use genuine forces and control-history variations from every eligible single-key original, including nonnominal original K3. The upper-range objectives compare matched generated output at two controls; dry body fitting used original Faust waveforms."))
    print(counts,flush=True)


if __name__=="__main__":main()
