"""Small deterministic CPU tests for the training and playing representations."""

import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grow
import net_pb2
import pairs
import relay

torch.set_num_threads(1)


def tiny():
    return relay.fresh(
        dict(seed=71, arch=dict(width=8, depth=2, excite=4, value_channels=4, hidden=8))
    ).eval()


class ModelTests(unittest.TestCase):
    def test_seed_and_sparse_policy(self):
        a, b = tiny(), tiny()
        self.assertTrue(
            all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
        )
        self.assertTrue(torch.equal(a.flip[a.flip], torch.arange(1858)))
        raw = torch.randint(256, (2, 840), dtype=torch.uint8)
        legal = torch.tensor([[12, 74, -1], [20, 337, -1]])
        with torch.no_grad():
            policy, wdl = a(raw)
            moves, scores = a(raw, legal)
        self.assertEqual(policy.shape, (2, 1858))
        self.assertEqual(wdl.shape, (2, 3))
        torch.testing.assert_close(moves[:, :2], policy.gather(1, legal[:, :2]))
        self.assertTrue((moves[:, 2] < -999).all())
        torch.testing.assert_close(wdl, scores)

    def test_growth_preserves_function(self):
        a = tiny()
        b, mapping = grow.transfer(a, 12, 4, 330613)
        self.assertEqual(len(mapping["channels"]), 12)
        raw = torch.randint(256, (4, 840), dtype=torch.uint8)
        with torch.no_grad():
            for x, y in zip(a(raw), b(raw)):
                torch.testing.assert_close(x, y, rtol=1e-4, atol=2e-5)

    def test_export_round_trip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.pb.gz"
            relay.export(tiny(), path, 42)
            data = net_pb2.Net.FromString(gzip.decompress(path.read_bytes()))
            self.assertEqual(data.magic, 0x1C0)
            self.assertEqual(data.training_params.training_steps, 42)
            self.assertEqual(len(data.weights.residual), 2)
            self.assertEqual(data.format.weights_encoding, net_pb2.Format.LINEAR16)

    def test_published_network(self):
        public = json.loads((ROOT / "networks/model.json").read_bytes())
        data = net_pb2.Net.FromString(
            gzip.decompress((ROOT / "networks/Relay.pb.gz").read_bytes())
        )
        self.assertEqual(len(data.weights.residual), public["architecture"]["depth"])
        self.assertEqual(
            len(data.weights.input.weights.params),
            2 * 112 * 9 * public["architecture"]["width"],
        )
        self.assertEqual(data.training_params.training_steps, public["step"])
        self.assertEqual(
            sum(p.numel() for p in relay.Net(**public["architecture"]).parameters()),
            public["parameters"],
        )

    def test_pair_penalty_controls(self):
        x = torch.zeros((2, 2), requires_grad=True)
        joint, independent = pairs.penalties(x)
        j = torch.autograd.grad(joint.sum(), x, retain_graph=True)[0]
        i = torch.autograd.grad(independent.sum(), x)[0]
        torch.testing.assert_close(j, i)
        uneven = torch.tensor([[-2.0, 2.0]], requires_grad=True)
        grad = torch.autograd.grad(pairs.penalties(uneven)[0].sum(), uneven)[0]
        self.assertGreater(-grad[0, 0], -grad[0, 1])
