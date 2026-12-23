"""Checkpoint and sequential streaming utilities. No model dependencies."""

from pathlib import Path
import os, subprocess
import numpy as np
import torch
from records import ROW


def write_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def memstat():
    s = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        int(k): int(v)
        for line in s.splitlines()
        if ", " in line
        for k, v in [line.split(", ")]
        if k.strip().isnumeric() and v.strip().isnumeric()
    }


def stream(paths, seed, epoch, batch, mb):
    rng = np.random.default_rng(seed + epoch)
    chunks = []
    for path in paths:
        n = Path(path).stat().st_size // ROW.itemsize
        assert n > batch * mb and Path(path + ".value").stat().st_size == n * 12
        for i in range(0, n, mb * batch):
            size = min(n - i, mb * batch) // batch * batch
            if size:
                chunks.append((path, i, size))
    rng.shuffle(chunks)
    return chunks
