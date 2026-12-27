"""Checks that use only the public tree and the chess rules library."""

import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import chess.pgn

from tools import fetch_games, play

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_bytes())


class ReleaseTests(unittest.TestCase):
    def test_playing_file(self):
        info = read("networks/model.json")
        self.assertEqual(play.MODEL.stat().st_size, info["bytes"])
        digest = play.verify(play.MODEL, info)
        self.assertTrue(
            gzip.decompress(play.MODEL.read_bytes()).startswith(
                bytes.fromhex("0dc0010000")
            )
        )
        record = read(info["training_record"])
        self.assertEqual(info["phase"], 14)
        self.assertEqual(record["sha256"], digest)
        self.assertEqual(info["averaged_ema_steps"], [info["step"]])
        previous = read("networks/phase-14.json")
        self.assertEqual(previous["architecture"], info["architecture"])
        self.assertEqual(previous["parameters"], info["parameters"])
        for field in ("sha256", "step", "presentations", "puzzle_presentations"):
            self.assertEqual(previous[field], record["parent"][field])
        self.check_continuation(info, record)

        course = record["continuation"]
        step = previous["step"]
        count = previous["presentations"]
        for stage in course["stages"]:
            batch = stage["k2_per_step"] + stage["test91_per_step"]
            self.assertEqual(batch, course["game_positions_per_step"])
            step += stage["steps"]
            count += stage["steps"] * batch
            self.assertEqual(
                (step, count), (stage["end_step"], stage["end_presentations"])
            )
        self.assertEqual((step, count), (info["step"], info["presentations"]))
        self.assertEqual(course["stages"][-1]["checkpoint"], info["checkpoint"])
        self.assertEqual(record["checkpoint"], info["checkpoint"])

    def check_continuation(self, info, record):
        for field in ("phase", "step", "presentations", "puzzle_presentations"):
            self.assertEqual(info[field], record[field])
        parent, course = record["parent"], record["continuation"]
        steps = course["steps"]
        self.assertEqual(info["step"], parent["step"] + steps)
        puzzles = course["puzzles_per_step"]
        self.assertEqual(
            info["puzzle_presentations"], parent["puzzle_presentations"] + steps * puzzles
        )
        self.assertEqual(
            info["presentations"],
            parent["presentations"] + steps * (course["game_positions_per_step"] + puzzles),
        )

    def test_previous_phase_14_release(self):
        info = read("networks/phase-14.json")
        record = read(info["training_record"])
        self.assertEqual(info["phase"], 14)
        self.assertEqual(record["sha256"], info["sha256"])
        self.assertEqual(info["averaged_ema_steps"], [info["step"]])
        self.check_continuation(info, record)
        self.assertTrue(record["development_only"])
        self.assertEqual(
            {row["source"]: sum(f["games"] for f in row["files"])
             for row in record["development"]},
            {"K2": 13324, "Test91": 5546},
        )

    def test_historical_selection(self):
        info = read("networks/phase-6.json")
        self.assertEqual(info["phase"], 6)
        results = read("results/phase-6.json")
        self.assertFalse(results["used_sealed_test"])
        best = min(results["results"], key=lambda x: x["score"])
        self.assertEqual(best["label"], results["selected"])
        self.assertEqual(best["sha256"], info["sha256"])
        self.assertEqual(best["presentations"], info["presentations"])
        for row in results["results"]:
            self.assertAlmostEqual(
                row["score"],
                row["ce"] + 1.5 * row["wdl_ce"] + 0.3 * row["expected_mse"],
                places=5,
            )

    def test_match_from_the_initial_position(self):
        with (ROOT / "games/relay-6-vs-stockfish-19.pgn").open(
            encoding="utf8"
        ) as stream:
            game = chess.pgn.read_game(stream)
            self.assertIsNone(chess.pgn.read_game(stream))
        self.assertFalse(game.errors)
        self.assertEqual(
            game.headers["RelaySHA256"], read("networks/phase-6.json")["sha256"]
        )
        board = game.board()
        self.assertEqual(board.fen(), chess.STARTING_FEN)
        self.assertEqual(game.headers["BookPlies"], "0")
        for move in game.mainline_moves():
            self.assertIn(move, board.legal_moves)
            board.push(move)
        self.assertEqual(board.ply(), int(game.headers["PlyCount"]))
        self.assertEqual(board.ply(), 128)
        self.assertTrue(board.is_checkmate())
        self.assertEqual(board.result(), game.headers["Result"])
        self.assertEqual(board.result(), "0-1")

    def test_archives_and_holdout(self):
        sources = read("data-sources/cleanvisits.json")
        self.assertEqual(set(map(int, sources)), set(range(224)))
        self.assertEqual(len({item["sha256"] for item in sources.values()}), 224)
        self.assertTrue(
            all(
                int(item["sha256"], 16) > 0 and item["bytes"] > 0
                for item in sources.values()
            )
        )
        ids = fetch_games.requested()
        self.assertEqual(ids[0], 223)
        self.assertEqual(len(set(ids)), 13)
        self.assertEqual(len(ids), 13)
        self.assertNotIn(223, read("src/stage6.json")["input_order"])
        self.assertEqual(sum(sources[str(i)]["bytes"] for i in ids), 3416023040)

    def test_reject_modified_file(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "sample"
            expected = {"bytes": 4, "sha256": hashlib.sha256(b"game").hexdigest()}
            f.write_bytes(b"game")
            fetch_games.verify(f, expected)
            for data in (b"move", b"cut"):
                f.write_bytes(data)
                with self.assertRaises(ValueError):
                    fetch_games.verify(f, expected)
                with self.assertRaises(ValueError):
                    play.verify(f, expected)
