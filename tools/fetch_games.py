"""Fetch only the requested game archives, refusing any unrecognized bytes."""

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.lczero.org/files/training_data/cleanvisits-bt4tf13g-v7op1/training-cleanvisits-20260724-{index:04d}.tar"


def requested():
    source = ROOT / "src"
    files = json.loads((source / "relay.json").read_bytes())["paths"]
    files += json.loads((source / "additional.json").read_bytes())
    return [223, *(int(Path(x).stem.removeprefix("train")) for x in files)]


def verify(path, expected):
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Incorrect byte count for {path.name}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError(f"Incorrect SHA-256 for {path.name}")


def fetch(index, record, directory):
    dest = directory / f"cv{index}.tar"
    if dest.exists():
        verify(dest, record)
        return
    partial = dest.with_suffix(".tar.part")
    with urllib.request.urlopen(URL.format(index=index), timeout=120) as response:
        with partial.open("xb") as file:
            try:
                while chunk := response.read(1024 * 1024):
                    if file.tell() + len(chunk) > record["bytes"]:
                        raise ValueError("Response exceeds the pinned byte count")
                    file.write(chunk)
            except BaseException:
                file.close()
                partial.unlink(missing_ok=True)
                raise
    try:
        verify(partial, record)
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "indices", type=int, nargs="*", help="One or more archive indices"
    )
    parser.add_argument(
        "--foundation", action="store_true", help="Initial course including holdout"
    )
    parser.add_argument(
        "--plan", action="store_true", help="Print sizes without network access"
    )
    args = parser.parse_args()
    if bool(args.indices) == args.foundation:
        parser.error("Specify explicit indices or --foundation")
    chosen = requested() if args.foundation else list(dict.fromkeys(args.indices))
    records = json.loads((ROOT / "data-sources/cleanvisits.json").read_bytes())
    if not all(str(i) in records for i in chosen):
        parser.error("Unknown archive index")
    size = sum(records[str(i)]["bytes"] for i in chosen)
    print(f"{len(chosen)} archives, {size:,} bytes")
    if not args.plan:
        (ROOT / "data").mkdir(exist_ok=True)
        for i in chosen:
            fetch(i, records[str(i)], ROOT / "data")
            print(f"Verified {i}", flush=True)


if __name__ == "__main__":
    main()
