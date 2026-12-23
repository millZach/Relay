"""Two-board margin objectives used in the paired-position study."""

import math
import torch
import torch.nn.functional as F


def margins(logits):
    z = logits[:, :2].float().view(-1, 2, 2)
    return z[:, :, 0] - z[:, :, 1]


def penalties(d):
    x = 1 - d.float()
    joint = torch.logsumexp(torch.cat((torch.zeros_like(x[:, :1]), x), dim=1), dim=1)
    independent = F.softplus(x).mean(dim=1) * (
        2.0 * (1.0 + math.e) / (1.0 + 2.0 * math.e)
    )
    return joint, independent
