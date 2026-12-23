"""Curriculum and packed readers for training from independent games."""

from pathlib import Path
import numpy as np
import json, hashlib, os
from records import ROW, mem
from pack import read_block, BS
from functools import lru_cache


@lru_cache(1)
def blocklist():
    return np.load("holdout/mirror_blocked.npy")


def atomic_json(path, body):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(body, indent=2) + "\n")
    temp.replace(path)


def load_shard(i):
    path = f"data/train{i}.pack"
    meta = json.loads(Path(path + ".json").read_text())
    assert meta["index"] == i and meta["block_rows"] == BS
    assert Path(path).stat().st_size == meta["size"]
    return path, meta


def freeze_epoch(folder, cfg, epoch):
    """Record exact staged input order, restricting later data to future passes."""
    course = folder / "course.json"
    if course.is_file():
        route = json.loads(course.read_text())
    else:
        route = []
    sources = json.loads(Path("src/sources.json").read_text())
    prior = sources["initial"]
    extra = sources["more"]
    if epoch < len(route):
        return route[epoch]
    assert epoch == len(route)
    available = [
        i
        for i in extra[: cfg["extra_limit"]]
        if Path(f"data/train{i}.pack.json").is_file()
    ]
    if epoch == 0 and cfg.get("fresh_start") and len(available) >= 6:
        ids = available
    else:
        ids = prior + available
    assert len(set(ids)) == len(ids) and 223 not in ids
    seen = set(np.load("holdout/games.npy").tolist())
    rows = 0
    digests = {}
    for i in ids:
        path, m = load_shard(i)
        group = np.load(path + ".games.npy").tolist()
        assert len(group) == m["games"] and seen.isdisjoint(group)
        rows += m["rows"]
        seen.update(group)
        digests[str(i)] = m["tar_sha256"]
    item = dict(epoch=epoch, source_ids=ids, inputs=digests, total_records=rows)
    route.append(item)
    atomic_json(course, route)
    return item


def chunks_for(item, cfg):
    chunks = []
    batch = cfg["batch"]
    assert BS % batch == 0
    for shard in item["source_ids"]:
        path, meta = load_shard(shard)
        assert meta["tar_sha256"] == item["inputs"][str(shard)]
        for b in meta["blocks"]:
            count = b["rows"] // batch * batch
            if count:
                chunks.append((path, b["start"], count))
    np.random.default_rng(cfg["shuffle_seed"] + item["epoch"]).shuffle(chunks)
    return chunks


def read_bag(item, seed, batch, ntac, puzzles):
    import torch

    path, first, n = item
    rng = np.random.default_rng(seed)
    rows, val = read_block(path, first, n)
    idx = rng.permutation(n)
    a = n // batch
    full = batch + ntac
    if ntac:
        mix = np.empty((a, full), dtype=ROW)
        values = np.zeros((a, full, 6), dtype="<f2")
        mix[:, :batch] = rows[idx].reshape(a, batch)
        values[:, :batch] = val[idx].reshape(a, batch, 6)
        picks = rng.integers(len(puzzles), size=(a, ntac))
        mix[:, batch:] = puzzles[picks]
        rows = mix.reshape(-1)
        val = values.reshape(-1, 6)
    else:
        rows = rows[idx]
        val = val[idx]
    # A file-reflected training board must never reproduce a held-out board.
    blocked = blocklist()
    key = rows["key"]
    okay = blocked[np.minimum(len(blocked) - 1, np.searchsorted(blocked, key))] != key
    return [
        torch.from_numpy(x.copy()).pin_memory()
        for x in [rows["raw"], rows["idx"], rows["p"], rows["best"], val, okay]
    ]
