"""Resumable supervised training for the random-initialized network.
No pretrained network is loaded. The checkpoint step-0 state is compared to the seed.
"""

import time

START = time.monotonic()
import os, sys, math, json, random, copy, argparse, subprocess
import concurrent.futures as cf
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from records import mem, ROW
from relay import Net, fresh, load_saved
from support import memstat, write_torch, stream


def log(event, **kw):
    row = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        seconds=round(time.monotonic() - START, 2),
        event=event,
        **kw,
    )
    print(json.dumps(row), flush=True)
    with (folder / "history.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def values(path):
    z = np.memmap(str(path) + ".value", mode="r", dtype="<f2").reshape(-1, 6)
    assert len(mem(path)) == len(z)
    return z


def host_read(item, seed=0):
    path, first, n = item
    rows = np.fromfile(path, dtype=ROW, count=n, offset=ROW.itemsize * first)
    val = np.fromfile(
        str(path) + ".value", dtype="<f2", count=n * 6, offset=first * 12
    ).reshape(n, 6)
    assert len(rows) == len(val) == n
    if seed:
        k = np.random.default_rng(seed).permutation(n)
        rows = rows[k]
        val = val[k]
    return [
        torch.from_numpy(x.copy()).pin_memory()
        for x in [rows["raw"], rows["idx"], rows["p"], rows["best"], val]
    ]


def device_copy(buffers):
    return [x.to("cuda", non_blocking=True) for x in buffers]


def prep(b):
    raw, idx, p, best, v = b
    p = p.float()
    p = p / p.sum(1, keepdim=True)
    best = (idx == best[:, None]).float()
    v = v.float()
    # Best-search probabilities carry most of the signal. Some final outcome keeps the value head grounded.
    qd = 0.72 * v[:, 2:4] + 0.28 * v[:, 4:6]
    q, d = qd.unbind(1)
    wdl = torch.stack([0.5 * (1 - d + q), d, 0.5 * (1 - d - q)], 1).clamp_(0, 1)
    wdl = wdl / wdl.sum(1, keepdim=True)
    return raw, idx.long(), p, best, wdl, v


def split(tensors, i, B):
    return [x[i : i + B] for x in tensors]


@torch.no_grad()
def assess(model, valid, batch):
    model.eval()
    stats = []
    for i in range(0, len(valid[0]), batch):
        raw, idx, p, best, wdl, v = prep(split(valid, i, batch))
        pred, score = model(raw, idx)
        move = pred.argmax(1)
        choice = best.argmax(1)
        modal = p.argmax(1)
        probs = score.softmax(1)
        q = probs[:, 0] - probs[:, 2]
        a = [
            -(p * pred.log_softmax(1)).sum(1),
            (move == choice).float(),
            (move == modal).float(),
            (pred.topk(3, dim=1).indices == choice[:, None]).any(1).float(),
            (v[:, 2] - q).abs(),
            (v[:, 2] - q).square(),
            -(wdl * score.log_softmax(1)).sum(1),
            p.gather(1, move[:, None]).squeeze(1),
        ]
        stats.append(torch.stack(a, 1))
    m = torch.cat(stats, 0).mean(0).cpu().numpy()
    assert np.isfinite(m).all()
    return dict(
        zip(
            [
                "ce",
                "top1_best",
                "top1_mode",
                "top3_best",
                "q_mae",
                "q_mse",
                "wdl_ce",
                "mass",
            ],
            [round(float(x), 7) for x in m],
        )
    )


def main(args):
    global folder
    cfg = json.loads(Path(args.config).read_text())
    folder = Path(cfg["out"])
    manifest = folder / "config.json"
    if manifest.exists():
        assert cfg == json.loads(manifest.read_text())
    else:
        manifest.write_text(json.dumps(cfg, indent=2) + "\n")
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    seed = cfg["seed"]
    B = cfg["batch"]
    steps = cfg["steps"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = fresh(cfg)
    init, _ = load_saved(folder / "random.pt")
    assert all(
        torch.equal(t, init.state_dict()[k]) for k, t in model.state_dict().items()
    )
    del init
    model = model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    plain = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg["weight_decay"]),
            dict(params=plain, weight_decay=0.0),
        ],
        lr=cfg["lr"],
        betas=(0.9, 0.985),
        eps=1.0e-8,
        fused=True,
    )
    step = epoch = offset = stage = seen = 0
    best = 1.0e9
    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        epoch = state["epoch"]
        offset = state["offset"]
        seen = state["seen"]
        stage = state["stage"]
        best = state["best"]
        del state
    # The per-step mirror random stream has an explicit seed so checkpoint restarts are reproducible.
    stage += 1
    log(
        "start",
        step=step,
        stage=stage,
        epoch=epoch,
        seen=seen,
        batch=B,
        params=sum(x.numel() for x in model.parameters()),
        cfg=cfg,
    )
    course = folder / "course.json"
    if course.exists():
        route = json.loads(course.read_text())
    else:
        route = dict(
            start_epoch=max(1, epoch + (1 if offset else 0)),
            added=json.loads(Path("src/additional.json").read_text()),
        )
        course.write_text(json.dumps(route, indent=2) + "\n")
    log("data_course", **route)

    def save():
        write_torch(
            last,
            dict(
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                step=step,
                epoch=epoch,
                offset=offset,
                seen=seen,
                stage=stage,
                best=best,
            ),
        )

    def snapshot(path):
        write_torch(
            path,
            dict(model=ema.state_dict(), arch=ema.cfg, seed=seed, step=step, seen=seen),
        )

    valid = device_copy(host_read(("holdout/val.bin", 0, cfg["val_count"])))

    def evaluate():
        nonlocal best
        metrics = assess(ema, valid, B)
        score = metrics["ce"] + 1.5 * metrics["wdl_ce"] + 0.3 * metrics["q_mse"]
        better = step > 0 and score < best
        usage = memstat().get(os.getpid(), 0)
        log(
            "validation",
            step=step,
            stage=stage,
            epoch=epoch,
            seen=seen,
            score=round(score, 6),
            selected=better,
            VRAM_MiB=usage,
            **metrics,
        )
        if step:
            snapshot(folder / f"s{step:07d}.pt")
            if better:
                best = score
                snapshot(folder / "best.pt")
        assert usage < 10000

    if step == 0:
        evaluate()
    if step >= steps:
        log("complete", done=True, step=step, seen=seen)
        return
    params = list(model.parameters())
    moving = list(ema.parameters())
    bns = [t for n, t in model.named_buffers() if ("running_" in n)]
    mbns = [t for n, t in ema.named_buffers() if ("running_" in n)]
    deadline = START + args.seconds
    meter = []
    t0 = time.monotonic()
    s0 = step
    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        while step < steps and time.monotonic() < deadline:
            paths = cfg["paths"] + (
                route["added"] if epoch >= route["start_epoch"] else []
            )
            chunklist = stream(paths, seed, epoch, B, cfg["block_batches"])
            log(
                "training_data",
                step=step,
                epoch=epoch,
                offset=offset,
                shards=len(paths),
                rows=sum(n for _, _, n in chunklist),
            )
            total = sum(n // B for path, pos, n in chunklist)
            if offset >= total:
                epoch += 1
                offset = 0
                continue
            k = 0
            cursor = 0
            while cursor + chunklist[k][2] // B <= offset:
                cursor += chunklist[k][2] // B
                k += 1

            def fetch(j):
                return pool.submit(host_read, chunklist[j], seed + epoch * 10000 + j)

            nextdata = fetch(k)
            while k < len(chunklist) and step < steps and time.monotonic() < deadline:
                dev = device_copy(nextdata.result())
                if k + 1 < len(chunklist):
                    nextdata = fetch(k + 1)
                n = chunklist[k][2]
                offs = (offset - cursor) * B
                for ptr in range(offs, n, B):
                    if step >= steps or time.monotonic() > deadline:
                        break
                    raw, idx, p, hot, wdl, v = prep(split(dev, ptr, B))
                    step += 1
                    offset += 1
                    seen += B
                    lr = (
                        cfg["lr"]
                        * min(step / cfg["warmup"], 1.0)
                        * (0.07 + 0.93 * 0.5 * (1 + math.cos(math.pi * step / steps)))
                    )
                    for group in opt.param_groups:
                        group["lr"] = lr
                    gen = torch.Generator(device="cuda")
                    gen.manual_seed(seed + step)
                    mirror = (torch.rand((B,), generator=gen, device="cuda") < 0.5) & (
                        raw[:, 832:836].sum(1) == 0
                    )
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, score = model(raw, idx, mirror)
                    pred = score.softmax(1)
                    q = pred[:, 0] - pred[:, 2]
                    pl = (
                        -((0.86 * p + 0.14 * hot) * logits.log_softmax(1)).sum(1).mean()
                    )
                    vl = -(wdl * score.log_softmax(1)).sum(1).mean()
                    ql = (q - (wdl[:, 0] - wdl[:, 2])).square().mean()
                    loss = pl + 1.50 * vl + 0.30 * ql
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        params, max_norm=4.0, error_if_nonfinite=True
                    )
                    opt.step()
                    with torch.no_grad():
                        alpha = max(cfg["ema_alpha"], min(1.0, 5.0 / step))
                        torch._foreach_lerp_(moving, params, alpha)
                        torch._foreach_lerp_(mbns, bns, alpha)
                        meter.append(
                            torch.stack(
                                [
                                    pl.detach(),
                                    vl.detach(),
                                    ql.detach(),
                                    (logits.argmax(1) == hot.argmax(1)).float().mean(),
                                    norm,
                                ]
                            )
                        )
                    if step % 250 == 0 or step in (1, 10, 50, 100, 500, 1024):
                        m = torch.stack(meter).mean(0).cpu().numpy().tolist()
                        meter.clear()
                        usage = (
                            memstat().get(os.getpid(), 0)
                            if step in (1, 10, 50, 100, 500) or step % 2000 == 0
                            else None
                        )
                        log(
                            "progress",
                            stage=stage,
                            epoch=epoch,
                            step=step,
                            seen=seen,
                            lr=round(lr, 9),
                            VRAM_MiB=usage,
                            nps=round(
                                (step - s0) * B / max(0.01, time.monotonic() - t0)
                            ),
                            **dict(
                                zip(
                                    ["p_ce", "v_ce", "q_mse", "top1", "norm"],
                                    [round(v, 6) for v in m],
                                )
                            ),
                        )
                        if usage is not None:
                            assert usage < 10000
                    if step in (100, 1024, 8192) or (
                        step % cfg["eval_every"] == 0
                        and time.monotonic() + 20 < deadline
                    ):
                        evaluate()
                    if step in (100, 1024) or step % 3000 == 0:
                        save()
                cursor += n // B
                k += 1
                del dev
            if offset >= total:
                epoch += 1
                offset = 0
    save()
    evaluate()
    save()
    log(
        "slice_complete",
        step=step,
        stage=stage,
        seen=seen,
        epoch=epoch,
        done=step >= steps,
        peak_torch_MiB=round(torch.cuda.max_memory_allocated() / 1048576),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seconds", type=int, default=315)
    main(ap.parse_args())
