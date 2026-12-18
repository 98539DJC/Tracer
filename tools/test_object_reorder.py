import unittest

import numpy as np
import torch

from tools.object_reorder import permutation, reorder, route
from tools.object_losses import first_loss, tracker_loss
from tools.object_first_frame import FirstFrameGroups
from tools.object_trajectory_search import SearchTracker


class TestRouting(unittest.TestCase):
    def test_conflict(self):
        valid = np.arange(729) < 6
        first = np.zeros((2, 729), bool)
        first[0, :2] = first[1, 2:4] = True
        scores = np.zeros((2, 1, 729))
        scores[:, 0, :6] = [[0, 0, 8, 9, 2, 0], [0, 0, 4, 10, 1, 3]]
        order = permutation(first, scores, np.zeros((2, 1, 2)), valid)
        self.assertEqual(set(order[1, :2]), {2, 4})
        self.assertEqual(set(order[1, 2:4]), {3, 5})
        np.testing.assert_array_equal(order[1, 6:], np.arange(6, 729))
        x = torch.arange(729).expand(1, 2, 729).unsqueeze(-1)
        p = torch.from_numpy(order)[None]
        self.assertTrue(torch.equal(reorder(x, p).squeeze(-1), p))
        with self.assertRaises(ValueError):
            reorder(x, p * 0)

    def test_pipeline(self):
        torch.manual_seed(31)
        first, tracker = FirstFrameGroups(), SearchTracker(radius=9)
        x = torch.randn(1, 16, 729, 2304)
        lab = torch.randn(1, 16, 729, 6)
        valid = torch.ones(1, 729, dtype=torch.bool)
        mask = torch.zeros(1, 1, 16, 729, dtype=torch.bool)
        mask[..., 40:55] = True
        data = dict(X=x, lab=lab, ok=valid, actors=mask[:, :, 0], mask=mask,
                    fg=torch.ones(1, 1, dtype=torch.bool), ids=torch.ones(1, 1))
        loss = first_loss(first, data, torch.tensor([0]))
        data.update(X=x[:, :3], lab=lab[:, :3], mask=mask[:, :, :3])
        loss = loss + tracker_loss(tracker, data, torch.tensor([0]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for param in (first.key.weight, tracker.W_pos.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
        p = route(first.eval(), tracker.eval(), x[:, :3], lab[:, :3], valid)
        self.assertTrue(torch.equal(p[0, 0], torch.arange(729)))
        reorder(x[:, :3], p)
