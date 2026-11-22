"""Paths and atomic receipts for the independent V9 learner."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEST = PROJECT / "verification/v9-training"
H2 = PROJECT / "verification/v8-bridge/h2-shared37/source"
CORE = PROJECT / "source/v9"
V8 = PROJECT / "training/v8"
LEARNER = PROJECT / "training/iron/learner"
TEACH = PROJECT / "verification/v7-teacher"
for entry in (LEARNER, V8, TEACH):
    sys.path.append(str(entry))
PLATFORM = PROJECT.parent / "04_WORKBENCH/xx29-fm1-platform/include"
SEAL = PROJECT / "verification/instrument_atlas_32/large_enrollment/LARGE_READY.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    if path.suffix == ".pt":
        import torch
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)
