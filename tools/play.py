"""Launch Lc0 with Relay or prove that a CPU engine can load and play it."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "networks/Relay.pb.gz"


def verify(model, manifest):
    with model.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != manifest["sha256"]:
        raise ValueError(
            f"Weight mismatch for {model.name}. Expected {manifest['sha256']}"
        )
    return actual


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--lc0", default=os.environ.get("LC0", "lc0"), help="Path to the Lc0 executable"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Play one legal opening move and mate in one on CPU",
    )
    ap.add_argument("--backend", help="Lc0 backend. The smoke test defaults to blas")
    args = ap.parse_args()
    path = shutil.which(args.lc0)
    if not path:
        ap.error("Install Lc0 and put it on PATH or pass --lc0 /path/to/lc0")
    digest = verify(MODEL, json.loads((ROOT / "networks/model.json").read_bytes()))
    cmd = [str(Path(path).resolve()), f"--weights={MODEL}"]
    if args.backend or args.smoke:
        cmd.append("--backend=" + (args.backend or "blas"))
    if not args.smoke:
        return subprocess.call(cmd)
    import chess
    import chess.engine

    cmd.extend(["--threads=1", "--minibatch-size=8", "--task-workers=0"])
    print("Verified", digest)
    with chess.engine.SimpleEngine.popen_uci(cmd, timeout=45) as engine:
        for fen, mate in [
            (chess.STARTING_FEN, False),
            ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", True),
        ]:
            board = chess.Board(fen)
            result = engine.play(board, chess.engine.Limit(nodes=128), game=object())
            if result.move not in board.legal_moves:
                raise RuntimeError(f"Illegal move {result.move}")
            notation = board.san(result.move)
            board.push(result.move)
            if mate and not board.is_checkmate():
                raise RuntimeError(f"Expected checkmate, got {notation}")
            print(f"{fen}   {notation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
