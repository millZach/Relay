"""One training step, optionally recording forward and backward as a CUDA graph.
The optimizer, clipping, mirror sampling and exponential average run outside capture.
"""

import torch, math
from trainrelay import prep
from payoff import loss as importance_loss


class Step:
    def __init__(self, model, ema, opt, cfg):
        self.model = model
        self.ema = ema
        self.opt = opt
        self.cfg = cfg
        self.params = list(model.parameters())
        self.moving = list(ema.parameters())
        self.bns = [t for n, t in model.named_buffers() if "running_" in n]
        self.mbns = [t for n, t in ema.named_buffers() if "running_" in n]
        self.gen = torch.Generator(device="cuda")
        self.graph = None
        self.iter = 0
        self.side = torch.cuda.Stream()

    def compute(self, x, flip):
        raw, idx, p, hot, wdl, v = prep(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, score = self.model(raw, idx, flip)
        B = self.cfg["batch"]
        pbest = self.cfg["pbest"]
        # Every board contributes to policy. Puzzle rows have no value supervision.
        policy_targets = (1.0 - pbest) * p + pbest * hot
        individual = -(policy_targets * logits.log_softmax(1)).sum(1)
        pl = (
            importance_loss(individual, v, B)
            if self.cfg.get("payoff", False)
            else individual.mean()
        )
        pred = score[:B].softmax(1)
        q = pred[:, 0] - pred[:, 2]
        vl = -(wdl[:B] * score[:B].log_softmax(1)).sum(1).mean()
        ql = (q - (wdl[:B, 0] - wdl[:B, 2])).square().mean()
        loss = pl + self.cfg["value_weight"] * vl + self.cfg["q_weight"] * ql
        loss.backward()
        hits = (logits.argmax(1) == hot.argmax(1)).float()
        return torch.stack(
            [
                pl.detach(),
                vl.detach(),
                ql.detach(),
                hits[:B].mean(),
                hits[B:].mean() if self.cfg["puzzles"] else hits[:B].mean(),
            ]
        )

    def __call__(self, x, step, lr):
        cfg = self.cfg
        self.gen.manual_seed(cfg["seed"] + step)
        permitted = x[5]
        x = x[:5]
        raw = x[0]
        mirror = (
            (torch.rand((len(raw),), generator=self.gen, device="cuda") < 0.5)
            & (raw[:, 832:836].sum(1) == 0)
            & permitted
        )
        for group in self.opt.param_groups:
            group["lr"] = lr
        graph = cfg["cuda_graph"]
        if not graph or self.iter < 5:
            self.opt.zero_grad(set_to_none=True)
            if graph:
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    stats = self.compute(x, mirror)
                torch.cuda.current_stream().wait_stream(self.side)
            else:
                stats = self.compute(x, mirror)
        else:
            if self.graph is None:
                self.x = [t.clone() for t in x]
                self.flip = mirror.clone()
                self.opt.zero_grad(set_to_none=True)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.side):
                    self.out = self.compute(self.x, self.flip)
            else:
                for dest, t in zip(self.x, x):
                    dest.copy_(t)
                self.flip.copy_(mirror)
            self.graph.replay()
            stats = self.out
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, max_norm=4.0, error_if_nonfinite=False
        )
        self.opt.step()
        with torch.no_grad():
            alpha = cfg["ema_alpha"]
            torch._foreach_lerp_(self.moving, self.params, alpha)
            torch._foreach_lerp_(self.mbns, self.bns, alpha)
        self.iter += 1
        return torch.cat([stats, norm.reshape(1)])
