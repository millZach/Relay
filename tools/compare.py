"""Recreate paired intervals using a histogram of game-level counts."""

import json
from pathlib import Path
import numpy as np


def paired(rows, seed=20261223, repetitions=10000):
    sizes, baseline_only, candidate_only, count = np.asarray(rows, dtype=np.int64).T
    delta = candidate_only - baseline_only
    groups = int(count.sum())
    observed = delta @ count / (sizes @ count)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, repetitions, 256):
        draws = rng.multinomial(
            groups, count / groups, size=min(256, repetitions - start)
        )
        estimates.extend((draws @ delta) / (draws @ sizes))
    return 100 * np.array([observed, *np.quantile(estimates, [0.025, 0.975])])


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "results/paired-counts.json"
    data = json.loads(source.read_bytes())
    for split in ("val", "tactic_val"):
        diff, low, high = paired(data[split])
        print(
            f"{split}  {diff:+.3f} percentage points  (paired 95% interval {low:+.3f} to {high:+.3f})"
        )
