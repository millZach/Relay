"""Use differences in the training teacher's scores to emphasize consequential decisions."""


def weights(v, n):
    # Columns 0 and 2 contain aggregate and best-move expectations for the mover.
    gap = ((v[:n, 2] - v[:n, 0]) / 0.20).clamp(0.0, 1.0)
    w = 0.70 + 0.60 * gap
    return w / w.mean()


def loss(per_position, v, n):
    game = per_position[:n]
    return ((game * weights(v, n)).sum() + per_position[n:].sum()) / len(per_position)
