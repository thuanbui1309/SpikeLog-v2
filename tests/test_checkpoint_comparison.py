"""Reference-bank replay must not depend on sampling order or ambient RNG."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_checkpoints import FixedReferences


class PoolFixture:
    def __init__(self):
        self.test_seqs = [[10], [11]]
        self.test_labels = [0, 1]
        self.anomaly_pool = [[20], [21], [22]]
        self.normal_pool = [[30], [31], [32]]

    @staticmethod
    def _seq_to_tensor(seq):
        return torch.tensor(seq, dtype=torch.float32).reshape(-1, 1)


class ReferenceBankTests(unittest.TestCase):
    def test_replay_is_independent_of_rng_and_order(self):
        ds = FixedReferences(PoolFixture(), np.array([[2, 0], [1, 2]]),
                             np.array([[1, 2], [0, 1]]))
        before = ds[0]
        np.random.seed(999)
        np.random.randint(100, size=1000)
        ds[1]
        after = ds[0]
        self.assertEqual([t.item() for t in before[1]], [22, 20])
        self.assertEqual([t.item() for t in before[2]], [31, 32])
        for group in (1, 2):
            for left, right in zip(before[group], after[group]):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(after[3].item(), 0)

    def test_sampling_does_not_consume_numpy_rng(self):
        ds = FixedReferences(PoolFixture(), np.array([[0]]), np.array([[0]]))
        np.random.seed(17)
        expected = np.random.random()
        np.random.seed(17)
        ds[0]
        self.assertEqual(np.random.random(), expected)


if __name__ == '__main__':
    unittest.main()
