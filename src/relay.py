"""A small randomly initialized Leela-compatible convolutional network.
It uses no pretrained weights. The only inputs to model initialization are a seed and architecture.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import math, re, json, gzip, hashlib, sys
from pathlib import Path
import net_pb2 as pb
from records import ROW, mem


def parse_table(name, symbol):
    text = Path("vendor/lc0/src/neural/tables/" + name + ".h").read_text()
    body = text.split(symbol + "[] = {")[1].split("}")[0]
    a = np.array([int(s) for s in re.findall(r"-?\d+", body)], dtype=np.int64)
    assert np.array_equal(np.sort(a[a >= 0]), np.arange(1858))
    return a


def map_arrays():
    a = parse_table("policy_map", "kConvPolicyMap")
    b = parse_table("attention_policy_map", "kAttnPolicyMap")
    idx = np.argsort(a)[-1858:].astype("i8")
    flip = np.full(1858, -1, "i8")
    for i, m in enumerate(b):
        if m < 0:
            continue
        j = (
            (i ^ 455)
            if i < 4096
            else 4096 + 3 * (63 - (i - 4096) // 3) + (i - 4096) % 3
        )
        flip[m] = b[j]
    assert (flip >= 0).all() and (flip[flip] == np.arange(1858)).all()
    return idx, flip


class Conv(nn.Module):
    def __init__(self, ci, co, k=3, activation=True):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(ci, co, k, padding=k // 2, bias=False)
        self.norm = nn.BatchNorm2d(co, eps=1e-5, momentum=0.04)
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.relu(x) if self.activation else x


class Residual(nn.Module):
    def __init__(self, c, excite):
        super().__init__()
        self.a = Conv(c, c)
        self.b = Conv(c, c, activation=False)
        self.s1 = nn.Linear(c, excite)
        self.s2 = nn.Linear(excite, 2 * c)
        nn.init.constant_(self.b.norm.weight, 0.65)
        nn.init.zeros_(self.s2.bias)

    def forward(self, x):
        z = self.b(self.a(x))
        v = self.s2(F.relu(self.s1(z.mean((2, 3)))))
        g, b = v.chunk(2, 1)
        return F.relu(x + z * g.sigmoid()[:, :, None, None] + b[:, :, None, None])


class Net(nn.Module):
    def __init__(self, width=128, depth=10, excite=32, value_channels=32, hidden=128):
        super().__init__()
        self.cfg = dict(
            width=width,
            depth=depth,
            excite=excite,
            value_channels=value_channels,
            hidden=hidden,
        )
        self.input = Conv(112, width)
        self.tower = nn.ModuleList([Residual(width, excite) for _ in range(depth)])
        self.policy1 = Conv(width, width)
        self.policy = nn.Conv2d(width, 80, 3, padding=1, bias=True)
        self.value = Conv(width, value_channels, k=1)
        self.fc1 = nn.Linear(64 * value_channels, hidden)
        self.fc2 = nn.Linear(hidden, 3)
        idx, flip = map_arrays()
        self.register_buffer("idx", torch.from_numpy(idx), persistent=False)
        self.register_buffer("flip", torch.from_numpy(flip), persistent=False)
        self.register_buffer(
            "bits",
            torch.tensor(
                np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1),
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def encode(self, raw, mirror=None):
        n = raw.shape[0]
        hist = self.bits[raw[:, :832].long()].view(n, 104, 8, 8)
        a = raw[:, 832:838].float()
        aux = torch.cat(
            [
                (a[:, :5] != 0).float(),
                a[:, 5:6] / 100.0,
                torch.zeros_like(a[:, :1]),
                torch.ones_like(a[:, :1]),
            ],
            1,
        )
        x = torch.cat([hist, aux[:, :, None, None].expand(n, 8, 8, 8)], dim=1)
        if mirror is not None:
            x = torch.where(mirror[:, None, None, None], x.flip(3), x)
        return x.contiguous(memory_format=torch.channels_last)

    def forward(self, raw, legal=None, mirror=None):
        x = self.input(self.encode(raw, mirror))
        for b in self.tower:
            x = b(x)
        logits = self.policy(self.policy1(x)).flatten(1)
        if legal is not None:
            moves = legal.clamp(min=0)
            if mirror is not None:
                moves = torch.where(mirror[:, None], self.flip[moves], moves)
            logits = (
                logits.gather(1, self.idx[moves]).float().masked_fill(legal < 0, -1.0e4)
            )
        else:
            logits = logits.index_select(1, self.idx).float()
        wdl = self.fc2(F.relu(self.fc1(self.value(x).flatten(1)))).float()
        return logits, wdl


def put(layer, x):
    a = x.detach().float().cpu().contiguous().numpy()
    assert np.isfinite(a).all()
    lo, hi = float(a.min()), float(a.max())
    if lo == hi:
        lo = min(lo, 0.0)
        hi = max(hi, 1.0)
    layer.min_val = lo
    layer.max_val = hi
    layer.params = (
        np.rint((a - lo) / (hi - lo) * 65535.0).clip(0, 65535).astype("<u2").tobytes()
    )


def putconv(block, mod, first=False):
    if isinstance(mod, Conv):
        w = mod.conv.weight.detach().clone()
        if first:
            w[:, 109].mul_(0.01)  # Native classical input uses unscaled halfmove count.
        put(block.weights, w)
        put(block.bn_gammas, mod.norm.weight)
        put(block.bn_betas, mod.norm.bias)
        put(block.bn_means, mod.norm.running_mean)
        put(block.bn_stddivs, mod.norm.running_var)
    else:
        put(block.weights, mod.weight)
        put(block.biases, mod.bias)


@torch.no_grad()
def export(net, path, step):
    # Write native Linear16 weights. The convolution weights follow [out,in,y,x].
    message = pb.Net()
    message.magic = 0x1C0
    message.min_version.major = 0
    message.min_version.minor = 28
    message.min_version.patch = 0
    message.format.weights_encoding = pb.Format.LINEAR16
    fmt = message.format.network_format
    NF = pb.NetworkFormat
    fmt.input = NF.INPUT_CLASSICAL_112_PLANE
    fmt.output = NF.OUTPUT_WDL
    fmt.network = NF.NETWORK_SE_WITH_HEADFORMAT
    fmt.value = NF.VALUE_WDL
    fmt.policy = NF.POLICY_CONVOLUTION
    fmt.default_activation = NF.DEFAULT_ACTIVATION_RELU
    fmt.moves_left = NF.MOVES_LEFT_NONE
    message.training_params.training_steps = step
    w = message.weights
    putconv(w.input, net.input, True)
    for r in net.tower:
        b = w.residual.add()
        putconv(b.conv1, r.a)
        putconv(b.conv2, r.b)
        for i, layer in enumerate([r.s1, r.s2], 1):
            put(getattr(b.se, f"w{i}"), layer.weight)
            put(getattr(b.se, f"b{i}"), layer.bias)
    putconv(w.policy1, net.policy1)
    putconv(w.policy, net.policy)
    putconv(w.value, net.value)
    for i, layer in enumerate([net.fc1, net.fc2], 1):
        put(getattr(w, f"ip{i}_val_w"), layer.weight)
        put(getattr(w, f"ip{i}_val_b"), layer.bias)
    data = message.SerializeToString(deterministic=True)
    target = Path(path)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
    assert (
        pb.Net.FromString(gzip.decompress(tmp.read_bytes())).SerializeToString(
            deterministic=True
        )
        == data
    )
    tmp.replace(target)


def load_saved(path):
    z = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(**z["arch"])
    net.load_state_dict(z["model"])
    net.eval()
    return net, z["step"]


def fresh(cfg):
    torch.manual_seed(cfg["seed"])
    return Net(**cfg["arch"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "init":
        config = json.loads(Path(sys.argv[2]).read_text())
        net = fresh(config)
        net.eval()
        folder = Path(config["out"])
        folder.mkdir(exist_ok=True)
        assert not (folder / "random.pt").exists()
        torch.save(
            dict(
                arch=net.cfg,
                model=net.state_dict(),
                step=0,
                seen=0,
                seed=config["seed"],
            ),
            folder / "random.pt",
        )
        export(net, folder / "random.pb.gz", 0)
        a = mem("holdout/val.bin")[:16]
        p, v = net(torch.tensor(a["raw"].copy()))
        assert p.shape == (16, 1858) and v.shape == (16, 3) and torch.isfinite(p).all()
        print(
            "Params",
            sum(k.numel() for k in net.parameters()),
            "policy RMS",
            p.detach().std().item(),
            "value",
            v[0].softmax(0).detach().numpy(),
            "\nseed",
            config["seed"],
            "arch",
            net.cfg,
        )
    elif sys.argv[1] == "export":
        net, step = load_saved(sys.argv[2])
        export(net, sys.argv[3], step)
        print(
            "exported",
            sys.argv[3],
            step,
            hashlib.file_digest(open(sys.argv[3], "rb"), "sha256").hexdigest(),
        )
