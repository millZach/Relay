"""Align independent search outcome and WDL targets to the retained self-play rows."""

import tarfile, gzip, json, os, time, sys
from pathlib import Path
import numpy as np
from records import ROW, mem, digest, boardkey


def go(shard):
    paths = (
        ["holdout/val.bin", "holdout/test.bin"]
        if shard == 223
        else [f"data/train{shard}.bin"]
    )
    lookup = {}
    start = time.monotonic()
    goods = []
    for path in paths:
        r = mem(path)
        ix = np.argsort(r["gid"])
        ids = r["gid"][ix]
        a = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
        target = np.full((len(r), 6), np.nan, "f2")
        # Keep metadata packed to avoid re-reading pages of a large memory map.
        meta = (r["ply"].copy(), r["key"].copy())
        for i, j in zip(a, a[1:]):
            gid = int(ids[i])
            assert gid not in lookup
            lookup[gid] = (target, ix[i:j], meta)
        goods.append((path, target))
    with tarfile.open(f"data/cv{shard}.tar") as tar:
        for m in tar:
            if not m.isfile():
                continue
            gid = digest(m.name.rsplit("/", 1)[-1].encode())
            if gid not in lookup:
                continue
            out, indices, (plies, keys) = lookup.pop(gid)
            p = plies[indices].astype("i8")
            d = gzip.decompress(tar.extractfile(m).read())
            v = np.ndarray((len(d) // 8396, 9), "<f4", d, 8280, (8396, 4))
            raw = np.ndarray((len(d) // 8396, 840), "u1", d, 7440, (8396, 1))
            assert np.array_equal(
                np.array([boardkey(x) for x in raw[p]], dtype="u8"), keys[indices]
            )
            out[indices] = v[p][:, [0, 2, 1, 3, 7, 8]]
    assert not lookup
    for path, arr in goods:
        assert np.isfinite(arr).all()
        for i in [0, 2, 4]:
            a = arr[:, i : i + 2].astype("f4")
            b = a[:, 0]
            d = a[:, 1]
            assert abs(b).max() <= 1.002 and d.min() >= -0.002 and d.max() <= 1.002
            assert (abs(b) + d).max() < 1.01
            print(
                path,
                i,
                np.round(np.mean(a, axis=0), 4),
                "q sd",
                round(float(b.std()), 3),
                "max",
                round(float((abs(b) + d).max()), 5),
            )
        with open(path + ".value.tmp", "wb") as f:
            arr.tofile(f)
        Path(path + ".value.tmp").replace(path + ".value")
        print("values", path, len(arr), "in", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        go(int(s))
