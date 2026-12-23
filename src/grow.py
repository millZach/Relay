"""Expand an existing Relay tower while preserving its outputs."""

import torch
from relay import Net


def transfer(old, width, depth, seed):
    torch.manual_seed(seed)
    shape = dict(old.cfg)
    w = shape["width"]
    l = shape["depth"]
    assert w <= width <= 2 * w and depth >= l
    shape.update(width=width, depth=depth)
    new = Net(**shape)
    repeats = torch.randperm(w)[: width - w]
    channel = torch.cat([torch.arange(w), repeats])
    counts = channel.bincount(minlength=w).float()

    def apply_weight(source, output=None, inputs=False):
        arr = source.detach().clone()
        if output is not None:
            arr = arr[output].clone()
        if inputs:
            a = arr[:, channel].clone()
            scale = counts[channel].reshape(1, -1, *([1] * (arr.ndim - 2)))
            a.div_(scale)
            if len(repeats):
                delta = torch.randn_like(a[:, w:]) * arr.std() * 0.015
                a[:, w:] += delta
                a[:, repeats] -= delta
                assert (a[:, w:] + a[:, repeats] - arr[:, repeats]).abs().max() < 1e-6
            arr = a
        return arr

    def conv(a, b, wide_in=True, wide_out=True):
        dst = channel if wide_out else None
        b.conv.weight.copy_(apply_weight(a.conv.weight, dst, wide_in))
        for k in ("running_mean", "running_var", "weight", "bias"):
            v = getattr(a.norm, k)
            getattr(b.norm, k).copy_(v[channel] if wide_out else v)
        b.norm.num_batches_tracked.copy_(a.norm.num_batches_tracked)

    layers = [(i * depth) // l for i in range(l)]
    with torch.no_grad():
        conv(old.input, new.input, False, True)
        for i, j in enumerate(layers):
            a, b = old.tower[i], new.tower[j]
            conv(a.a, b.a)
            conv(a.b, b.b)
            b.s1.weight.copy_(apply_weight(a.s1.weight, None, True))
            b.s1.bias.copy_(a.s1.bias)
            se = torch.cat([channel, channel + w])
            b.s2.weight.copy_(a.s2.weight[se])
            b.s2.bias.copy_(a.s2.bias[se])
        for j, b in enumerate(new.tower):
            if j not in layers:
                b.b.norm.weight.zero_()
                b.b.norm.bias.zero_()
                b.s1.bias.zero_()
                b.s2.bias.zero_()
        conv(old.policy1, new.policy1)
        new.policy.weight.copy_(apply_weight(old.policy.weight, None, True))
        new.policy.bias.copy_(old.policy.bias)
        conv(old.value, new.value, True, False)
        new.fc1.load_state_dict(old.fc1.state_dict())
        new.fc2.load_state_dict(old.fc2.state_dict())
    return new.eval(), dict(seed=seed, layer_indices=layers, channels=channel.tolist())
