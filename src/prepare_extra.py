"""Prepare training, selection and untouched test data from version 7 clean-visits games."""

import time, sys, os, tarfile, gzip, json
from pathlib import Path
import numpy as np
from records import ROW, MAX_MOVES, digest, boardkey, mem


def unpack(blob, gameid, rng, cap):
    assert len(blob) % 8396 == 0
    n = len(blob) // 8396

    def field(off, dtype, cols=1):
        if cols == 1:
            return np.ndarray((n,), dtype, blob, off, (8396,))
        return np.ndarray((n, cols), dtype, blob, off, (8396, np.dtype(dtype).itemsize))

    assert (field(0, "<u4") == 7).all() and (field(4, "<u4") == 1).all()
    allp = field(8, "<f4", 1858)
    raw = field(7440, "u1", 840)
    visits = field(8340, "<u4")
    best = field(8346, "<u2")
    ok = (
        (np.arange(n) >= 5)
        & (visits > 0)
        & (visits < 65536)
        & (best < 1858)
        & (raw[:, 838] & 64 == 0)
    )
    plies = np.flatnonzero(ok)
    if len(plies) > cap:
        plies = np.sort(rng.choice(plies, size=cap, replace=False))
    p = allp[plies]
    legal = p >= 0
    count = legal.sum(1)
    policy = np.where(legal, p, 0)
    good = (
        (count >= 2)
        & (count <= MAX_MOVES)
        & (np.abs(policy.sum(1) - 1) < 0.002)
        & np.isfinite(p).all(1)
        & legal[np.arange(len(plies)), best[plies]]
    )
    plies = plies[good]
    legal = legal[good]
    count = count[good]
    p = p[good]
    out = np.zeros(len(plies), ROW)
    out["raw"] = raw[plies]
    out["idx"].fill(-1)
    r, c = np.nonzero(legal)
    k = np.arange(len(r)) - np.repeat(np.cumsum(count) - count, count)
    out["idx"][r, k] = c
    out["p"][r, k] = p[r, c]
    out["n"] = count
    out["visit"] = visits[plies]
    out["best"] = best[plies]
    out["ply"] = plies
    out["gid"] = gameid
    out["key"] = [boardkey(x) for x in out["raw"]]
    return out


def prepare(shard):
    start = time.time()
    rng = np.random.default_rng(20261223 + shard)
    hold = shard == 223
    if not hold:
        keys = set(np.load("holdout/blocked.npy").tolist())
        heldgames = set(np.load("holdout/games.npy").tolist())
        for file in ["holdout/tactic_val.bin", "holdout/tactic_test.bin"]:
            keys.update(mem(file)["key"].tolist())
    else:
        keys = set()
        heldgames = set()
    split = ["val", "test"] if hold else [f"train{shard}"]
    paths = [Path("holdout" if hold else "data", label + ".bin") for label in split]
    files = [Path(str(p) + ".tmp").open("wb") for p in paths]
    batches = [[] for x in files]
    total = [0] * len(files)
    stats = dict(shard=shard, games=0, excluded=0)

    def flush(k):
        if batches[k]:
            data = np.concatenate(batches[k])
            rng.shuffle(data)
            data.tofile(files[k])
            total[k] += len(data)
            batches[k].clear()

    with tarfile.open(f"data/cv{shard}.tar", "r:") as tar:
        for m in tar:
            if not m.isfile():
                continue
            gid = digest(m.name.rsplit("/", 1)[-1].encode())
            if gid in heldgames:
                raise ValueError("duplicate game")
            stats["games"] += 1
            out = unpack(
                gzip.decompress(tar.extractfile(m).read()),
                gid,
                rng,
                64 if hold else 140,
            )
            allowed = []
            for i, key in enumerate(out["key"].tolist()):
                if key in keys:
                    stats["excluded"] += 1
                    continue
                allowed.append(i)
                keys.add(key)
            if hold:
                heldgames.add(gid)
            k = gid % 2 if hold else 0
            if allowed:
                batches[k].append(out[allowed])
            if len(batches[k]) >= 480:
                flush(k)
            if stats["games"] % 2500 == 0:
                print(
                    shard,
                    stats["games"],
                    total,
                    round(time.time() - start, 1),
                    flush=True,
                )
    for k, fp in enumerate(files):
        flush(k)
        fp.close()
        Path(str(paths[k]) + ".tmp").replace(paths[k])
    if hold:
        np.save("holdout/blocked.npy", np.array(sorted(keys), dtype="u8"))
        np.save("holdout/games.npy", np.array(sorted(heldgames), dtype="u8"))
    stats.update(rows=dict(zip(split, total)), seconds=round(time.time() - start, 2))
    print(json.dumps(stats), flush=True)
    Path(f"logs/prepare_{shard}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        prepare(int(arg))
