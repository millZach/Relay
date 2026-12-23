"""Compact, legal-move-sparse training records. All fields little endian."""

import numpy as np
from hashlib import blake2b

MAX_MOVES = 96
ROW = np.dtype(
    [
        ("raw", "u1", (840,)),
        ("idx", "<i2", (MAX_MOVES,)),
        ("p", "<f2", (MAX_MOVES,)),
        ("gid", "<u8"),
        ("key", "<u8"),
        ("visit", "<u2"),
        ("best", "<i2"),
        ("ply", "<u2"),
        ("kind", "u1"),
        ("n", "u1"),
    ]
)
assert ROW.itemsize == 1248


def digest(data):
    return int.from_bytes(blake2b(data, digest_size=8).digest(), "little")


def boardkey(raw):
    return digest(bytes(raw[:96]) + bytes(raw[832:837]))


def mem(path):
    return np.memmap(path, dtype=ROW, mode="r")
