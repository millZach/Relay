"""Lossless, independently checksummed shuffle blocks for Relay.

Each .pack stores the original ROW records followed by six value fields. No
model-specific features, predicted values or weight files enter these records.
"""

from pathlib import Path
import hashlib, json, os, sys, time, tarfile, gzip
import numpy as np
import zstandard as zs
from records import ROW, mem, digest, boardkey
from prepare_extra import unpack

BS = 40960


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload(data, n):
    assert len(data) == n * (ROW.itemsize + 12)
    return np.frombuffer(data, dtype=ROW, count=n), np.frombuffer(
        data, dtype="<f2", offset=n * ROW.itemsize
    ).reshape(n, 6)


def read_block(path, i, n, meta=None):
    if meta is None:
        meta = json.loads(Path(path + ".json").read_text())
    b = meta["blocks"][i // BS]
    assert b["start"] == i and n <= b["rows"]
    with open(path, "rb") as f:
        f.seek(b["offset"])
        packed = f.read(b["size"])
    raw = zs.ZstdDecompressor().decompress(
        packed, max_output_size=b["rows"] * (ROW.itemsize + 12)
    )
    a, v = payload(raw, b["rows"])
    return a[:n], v[:n]


def held():
    exclusions = set(np.load("holdout/blocked.npy").tolist())
    for name in ["holdout/tactic_val.bin", "holdout/tactic_test.bin"]:
        exclusions.update(mem(name)["key"].tolist())
    return exclusions, set(np.load("holdout/games.npy").tolist())


def verify(rows, v, keys, gids):
    assert len(v) == len(rows)
    assert not keys.intersection(rows["key"].tolist())
    assert not gids.intersection(rows["gid"].tolist())
    assert (rows["n"] == (rows["idx"] >= 0).sum(1)).all() and (rows["n"] >= 2).all()
    assert ((rows["idx"] == rows["best"][:, None]).sum(1) == 1).all()
    assert ((rows["idx"] >= -1) & (rows["idx"] < 1858)).all()
    assert (
        (rows["p"] >= 0).all()
        and np.isfinite(rows["p"]).all()
        and (np.abs(rows["p"].sum(1, dtype="f4") - 1) < 0.003).all()
    )
    assert np.isfinite(v).all()
    qd = v.astype("f4").reshape(-1, 3, 2)
    assert (qd[:, :, 1] >= -0.002).all() and (
        np.abs(qd[:, :, 0]) + qd[:, :, 1] <= 1.01
    ).all()


def rawfile(shard):
    path = f"data/train{shard}.bin"
    rows = mem(path)
    v = np.memmap(path + ".value", dtype="<f2", mode="r").reshape(-1, 6)
    assert len(rows) == len(v)
    for i in range(0, len(rows), BS):
        yield rows[i : i + BS], v[i : i + BS]


def extract(shard, meta):
    rng = np.random.default_rng(20261223 + shard)
    keys, games = held()
    pool = []
    pool_v = []
    offset = 0
    excluded = 0
    ng = 0
    with tarfile.open(f"data/cv{shard}.tar", "r:") as tar:
        for m in tar:
            if not m.isfile():
                continue
            gid = digest(m.name.rsplit("/", 1)[-1].encode())
            assert gid not in games
            games.add(gid)
            ng += 1
            data = gzip.decompress(tar.extractfile(m).read())
            rows = unpack(data, gid, rng, 140)
            keep = []
            for j, key in enumerate(rows["key"].tolist()):
                if key in keys:
                    excluded += 1
                    continue
                keys.add(key)
                keep.append(j)
            if not keep:
                continue
            rows = rows[keep]
            n = len(data) // 8396
            a = np.ndarray((n, 9), "<f4", data, 8280, (8396, 4))[rows["ply"]]
            v = a[:, [0, 2, 1, 3, 7, 8]].astype("<f2")
            pool.append(rows)
            pool_v.append(v)
            offset += len(rows)
            if offset >= BS:
                a = np.concatenate(pool)
                b = np.concatenate(pool_v)
                ix = rng.permutation(BS)
                yield a[ix], b[ix]
                pool = [a[BS:].copy()]
                pool_v = [b[BS:].copy()]
                offset -= BS
            if ng % 2500 == 0:
                print("unpacked", shard, ng, flush=True)
    if offset:
        a = np.concatenate(pool)
        b = np.concatenate(pool_v)
        ix = rng.permutation(offset)
        yield a[ix], b[ix]
    meta.update(games_seen=ng, excluded=excluded)


def pack(shard, source="existing"):
    assert shard in range(223)
    start = time.monotonic()
    path = Path(f"data/train{shard}.pack")
    tmp = Path(str(path) + ".part")
    tar = Path(f"data/cv{shard}.tar")
    if not tar.exists():
        raise FileNotFoundError(tar)
    meta = dict(
        index=shard,
        source=source,
        rows=0,
        blocks=[],
        block_rows=BS,
        source_bytes=tar.stat().st_size,
        tar_sha256=sha(tar),
    )
    if source == "existing":
        raw = f"data/train{shard}.bin"
        meta.update(bin_sha256=sha(raw), value_sha256=sha(raw + ".value"))
        blocks = rawfile(shard)
    else:
        assert source == "fresh"
        blocks = extract(shard, meta)
    z = zs.ZstdCompressor(level=3, write_checksum=True)
    keys, games = held()
    seen = set()
    with tmp.open("wb") as f:
        for rows, v in blocks:
            n = len(rows)
            assert meta["rows"] % BS == 0 and 0 < n <= BS
            verify(rows, v, keys, games)
            seen.update(np.unique(rows["gid"]).tolist())
            data = rows.tobytes() + v.tobytes()
            compressed = z.compress(data)
            meta["blocks"].append(
                dict(
                    start=meta["rows"],
                    rows=n,
                    offset=f.tell(),
                    size=len(compressed),
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
            f.write(compressed)
            meta["rows"] += n
    meta["games"] = len(seen)
    meta["size"] = tmp.stat().st_size
    meta["pack_sha256"] = sha(tmp)
    assert meta["rows"] > 100000 and meta["games"] > 1000
    # Re-read every block from the filesystem before making it visible.
    ch = hashlib.sha256()
    vh = hashlib.sha256()
    for b in meta["blocks"]:
        r, v = read_block(str(tmp), b["start"], b["rows"], meta)
        assert hashlib.sha256(r.tobytes() + v.tobytes()).hexdigest() == b["sha256"]
        ch.update(r.tobytes())
        vh.update(v.tobytes())
    if source == "existing":
        assert (
            ch.hexdigest() == meta["bin_sha256"]
            and vh.hexdigest() == meta["value_sha256"]
        )
    meta["seconds"] = round(time.monotonic() - start, 2)
    out = Path(str(path) + ".json")
    idx = Path(str(out) + ".part")
    idx.write_text(json.dumps(meta, indent=2) + "\n")
    np.save(str(path) + ".games.npy", np.array(sorted(seen), dtype="<u8"))
    tmp.replace(path)
    idx.replace(out)
    print(
        "VERIFIED",
        json.dumps({k: v for k, v in meta.items() if k != "blocks"}),
        flush=True,
    )
    return meta


if __name__ == "__main__":
    for s in sys.argv[2:]:
        pack(int(s), sys.argv[1])
