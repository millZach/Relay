"""Prepare just the Lc0 tables and protobuf schema needed by the trainer."""

import hashlib
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "v0.33.0-rc0"
URL = "https://codeload.github.com/LeelaChessZero/lc0/tar.gz/refs/tags/" + TAG
SHA256 = "e04000ed3d509dfb4de39ecbaf9e30ede19af39ff19fc0f07b345b62c11ce908"
FILES = {
    "src/neural/tables/policy_map.h",
    "src/neural/tables/attention_policy_map.h",
    "proto/net.proto",
    "COPYING",
}


def prepare():
    for name in ("data", "holdout", "logs", "models", "run", "vendor/lc0"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    cache = ROOT / "vendor/lc0.tar.gz"
    if not cache.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read(50_000_001)
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError(
                "Unexpected upstream archive. Check the release and digest."
            )
        cache.write_bytes(payload)
    with cache.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Cached Lc0 archive failed SHA-256 verification")
    copied = set()
    with tarfile.open(cache) as archive:
        for item in archive:
            rel = item.name.partition("/")[2]
            if rel not in FILES or not item.isfile():
                continue
            path = ROOT / "vendor/lc0" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as stream:
                path.write_bytes(stream.read())
            copied.add(rel)
    if copied != FILES:
        raise ValueError(f"Missing upstream files {FILES - copied}")
    folder = ROOT / "vendor/lc0/proto"
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                "-I",
                str(folder),
                "--python_out=" + work,
                str(folder / "net.proto"),
            ],
            check=True,
        )
        (ROOT / "src/net_pb2.py").write_bytes((Path(work) / "net_pb2.py").read_bytes())
    print(f"Verified Lc0 {TAG} and generated the training bindings.")


if __name__ == "__main__":
    prepare()
