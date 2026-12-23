"""Continue Relay's own random-start run, preserving the model, optimizer and EMA lineage."""

import time

START = time.monotonic()
import os, sys, json, math, copy, random, argparse
from pathlib import Path
from datetime import datetime, timezone
import concurrent.futures as cf
import numpy as np
import torch
from records import mem
from relay import fresh, load_saved
from support import memstat, write_torch
from trainrelay import host_read, assess, device_copy, split
from course import freeze_epoch, chunks_for, read_bag, atomic_json
from faststep import Step
from pack import sha


def log(event, **kw):
    row = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        seconds=round(time.monotonic() - START, 2),
        event=event,
        **kw,
    )
    print(json.dumps(row), flush=True)
    if folder is not None:
        with (folder / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


def setup(cfg):
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create(cfg, state):
    model = fresh(cfg)
    model.load_state_dict(state["model"])
    model = model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.load_state_dict(state["ema"])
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
    opt.load_state_dict(state["opt"])
    for g in opt.param_groups:
        assert g["weight_decay"] in (0.0, cfg["weight_decay"])
    return model, ema, opt


def epoch_lr(cfg, local_step):
    w = cfg["warmup"]
    N = cfg.get("schedule_steps", cfg["steps"])
    low = cfg["start_lr"]
    end = cfg["end_lr"]
    peak = cfg["lr"]
    if local_step <= w:
        return low + (peak - low) * local_step / w
    f = (local_step - w) / (N - w)
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * f))


def main(args):
    global folder
    cfg = json.loads(Path(args.config).read_text())
    folder = Path(cfg["out"])
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "config.json"
    if manifest.exists():
        assert cfg == json.loads(manifest.read_text())
    else:
        atomic_json(manifest, cfg)
    setup(cfg)
    last = folder / "last.pt"
    parent = Path(cfg["parent"])
    resuming = last.exists()
    if not resuming:
        assert parent.is_file()
        origin = sha(parent)
        origin_path = folder / "parent.json"
        origin_info = dict(checkpoint=str(parent), sha256=origin)
        if origin_path.is_file():
            assert json.loads(origin_path.read_text()) == origin_info
        else:
            atomic_json(origin_path, origin_info)
    state = torch.load(
        last if resuming else parent, map_location="cpu", weights_only=True
    )
    step = state["step"]
    stage = state["stage"] + 1
    seen = state["seen"]
    local_step = state["local_step"] if resuming else 0
    assert step == cfg["parent_step"] + local_step
    epoch = state["epoch"] if resuming else 0
    offset = state["offset"] if resuming else 0
    puzzles_seen = state.get("puzzles_seen", 0)
    best = state["best"] if resuming else 1.0e9
    model, ema, opt = create(cfg, state)
    del state
    B = cfg["batch"]
    K = cfg["puzzles"]
    N = B + K
    maxstep = cfg["steps"] + cfg["parent_step"]
    if step >= maxstep:
        log("complete", step=step, seen=seen, done=True)
        return
    seed = cfg["shuffle_seed"]
    runner = Step(model, ema, opt, cfg)
    puzzles = mem("data/tactic_train.bin") if K else None
    if puzzles is not None:
        assert len(puzzles) > 500000 and K <= B // 4
    log(
        "start",
        step=step,
        local_step=local_step,
        stage=stage,
        epoch=epoch,
        seen=seen,
        puzzles_seen=puzzles_seen,
        batch=N,
        params=sum(x.numel() for x in model.parameters()),
        cfg=cfg,
    )

    def save():
        write_torch(
            last,
            dict(
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                step=step,
                local_step=local_step,
                epoch=epoch,
                offset=offset,
                seen=seen,
                puzzles_seen=puzzles_seen,
                stage=stage,
                best=best,
            ),
        )

    def snapshot(path):
        write_torch(
            path,
            dict(
                model=ema.state_dict(),
                arch=ema.cfg,
                seed=cfg["seed"],
                step=step,
                seen=seen,
                puzzles_seen=puzzles_seen,
            ),
        )

    valid = device_copy(host_read(("holdout/val.bin", 0, cfg["val_count"])))

    def evaluate(boundary=False):
        nonlocal best
        metrics = assess(ema, valid, B)
        score = metrics["ce"] + 1.5 * metrics["wdl_ce"] + 0.3 * metrics["q_mse"]
        better = score < best
        usage = memstat().get(os.getpid(), 0)
        log(
            "validation",
            step=step,
            stage=stage,
            epoch=epoch,
            seen=seen,
            puzzles_seen=puzzles_seen,
            score=round(score, 6),
            selected=better,
            VRAM_MiB=usage,
            **metrics,
        )
        if better:
            best = score
            snapshot(folder / "best.pt")
        if boundary or local_step % cfg["save_every"] == 0:
            snapshot(folder / f"s{step:07d}.pt")
        assert 0 < usage < 10000

    if not resuming:
        evaluate()
    deadline = START + args.seconds
    meter = []
    t0 = time.monotonic()
    s0 = step

    def flush_meter():
        if not meter:
            return
        m = torch.stack(meter).mean(0).cpu().numpy()
        meter.clear()
        assert np.isfinite(m).all(), m
        usage = (
            memstat().get(os.getpid(), 0)
            if local_step in (10, 100) or local_step % 5000 == 0
            else None
        )
        log(
            "progress",
            stage=stage,
            epoch=epoch,
            step=step,
            seen=seen,
            puzzles_seen=puzzles_seen,
            lr=round(lr, 9),
            VRAM_MiB=usage,
            nps=round((step - s0) * N / max(0.01, time.monotonic() - t0)),
            **dict(
                zip(
                    ["p_ce", "v_ce", "q_mse", "top1", "puzzle1", "norm"],
                    [round(float(v), 6) for v in m],
                )
            ),
        )
        if usage is not None:
            assert 0 < usage < 10000

    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        while step < maxstep and time.monotonic() < deadline:
            course = freeze_epoch(folder, cfg, epoch)
            blocks = chunks_for(course, cfg)
            total = sum(b[2] // B for b in blocks)
            log(
                "training_data",
                step=step,
                epoch=epoch,
                offset=offset,
                shards=len(course["source_ids"]),
                rows=total * B,
                puzzles=total * K,
            )
            if offset >= total:
                epoch += 1
                offset = 0
                continue
            k = 0
            cursor = 0
            while cursor + blocks[k][2] // B <= offset:
                cursor += blocks[k][2] // B
                k += 1

            def fetch(j):
                return pool.submit(
                    read_bag, blocks[j], seed + epoch * 20000 + j, B, K, puzzles
                )

            nextdata = fetch(k)
            while k < len(blocks) and step < maxstep and time.monotonic() < deadline:
                data = device_copy(nextdata.result())
                if k + 1 < len(blocks):
                    nextdata = fetch(k + 1)
                nb = blocks[k][2] // B
                for ptr in range(offset - cursor, nb):
                    if step >= maxstep or time.monotonic() > deadline:
                        break
                    step += 1
                    offset += 1
                    local_step += 1
                    seen += N
                    puzzles_seen += K
                    lr = epoch_lr(cfg, local_step)
                    stats = runner(split(data, ptr * N, N), step, lr)
                    meter.append(stats)
                    # Limit queued CUDA work so the time budget also covers synchronization.
                    if step % 24 == 0:
                        torch.cuda.current_stream().synchronize()
                    if local_step % 250 == 0 or local_step in (1, 5, 6, 10, 50, 100):
                        flush_meter()
                    if (
                        local_step % cfg["eval_every"] == 0
                        and time.monotonic() + 12 < deadline
                    ):
                        evaluate()
                    # Preserve the scheduled comparison point even near a queue boundary.
                    if (
                        local_step % cfg["save_every"] == 0
                        and not (folder / f"s{step:07d}.pt").exists()
                    ):
                        snapshot(folder / f"s{step:07d}.pt")
                    if local_step % 5000 == 0:
                        save()
                cursor += nb
                k += 1
                del data
            if offset >= total:
                epoch += 1
                offset = 0
    flush_meter()
    evaluate(True)
    save()
    log(
        "slice_complete",
        step=step,
        local_step=local_step,
        stage=stage,
        seen=seen,
        puzzles_seen=puzzles_seen,
        epoch=epoch,
        done=step >= maxstep,
        peak_torch_MiB=round(torch.cuda.max_memory_allocated() / 1048576),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seconds", type=int, default=315)
    main(ap.parse_args())
