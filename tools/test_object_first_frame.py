"""CPU checks for the first-frame baseline and its handoff to object tracking."""
import unittest

import numpy as np
import torch

from tools.object_first_frame import FirstFrameGroups, partition_loss, select_groups
from tools.object_trajectory_search import SearchTracker


class TestFirstFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(15571)
        self.net = FirstFrameGroups().eval()
        self.x = torch.randn(1, 729, 2304)
        self.lab = torch.randn(1, 729, 6)
        self.ok = torch.ones(1, 729, dtype=torch.bool)
        self.ok[:, :27] = False

    def test_exact_scaled_dot_product(self):
        h = self.net.encode(self.x, self.lab, self.ok)
        q, k = self.net.query(h), self.net.key(h)
        score = self.net(self.x, self.lab, self.ok)
        # Independent complex-number implementation of the positional rotation.
        def rotated(x):
            z = torch.complex(*x.chunk(2, -1)) * torch.exp(1j * self.net.phase)
            return torch.cat((z.real, z.imag), -1)
        expected = rotated(q) @ rotated(k).transpose(-2, -1) / 8
        torch.testing.assert_close(score[:, 27:, 27:], expected[:, 27:, 27:])
        self.assertTrue((score[:, :, :27] == -25).all())
        self.assertTrue((score[:, :27, :] == -25).all())
        self.assertFalse(any(hasattr(self.net, attr) for attr in ('cls', 'cost', 'bias')))
        score[:, 27:, 27:].square().mean().backward()
        for mod in (self.net.query, self.net.key, self.net.embed[2], self.net.conv[0]):
            grad = mod.weight.grad
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)

    def test_group_competition(self):
        # One duplicate, one disputed patch, one padding patch and one background patch.
        p = np.zeros((8, 8))
        p[0, :4] = .75
        p[1, :4] = .99
        p[4, 3:6] = .9
        p[:, 7] = 1
        np.fill_diagonal(p, [.91, .80, .02, .03, .82, .0, .0, 1.])
        groups = select_groups(p, np.arange(8) != 7)
        np.testing.assert_array_equal(groups[:2].sum(1), [3, 3])
        self.assertFalse(groups[:, 6:].any() or groups[2:].any())
        self.assertTrue(groups[1, 3] and (groups.sum(0) <= 1).all())

    def test_one_matrix_two_targets(self):
        masks = torch.tensor([[[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]]], dtype=torch.bool)
        valid = torch.tensor([[True, True, True, True, False]])
        scores = torch.zeros(1, 5, 5, requires_grad=True)
        with torch.no_grad():
            scores[:, :, 4] = -25
        loss = partition_loss(scores, masks, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # Foreground and fellow members increase, other objects decrease.
        self.assertLess(scores.grad[0, 0, 0], 0)
        self.assertLess(scores.grad[0, 0, 1], 0)
        self.assertGreater(scores.grad[0, 0, 2], 0)
        self.assertGreater(scores.grad[0, 3, 3], 0)
        self.assertEqual(scores.grad[0, 4, 4], 0)
        self.assertTrue(torch.isfinite(partition_loss(scores, torch.zeros_like(masks), valid)))
        self.assertEqual(partition_loss(scores, masks, torch.zeros_like(valid)), 0)

    @torch.no_grad()
    def test_empty_foreground_and_tracking(self):
        # No valid seed with a second member.
        groups = select_groups(np.eye(729), self.ok[0].numpy())
        self.assertFalse(groups.any())
        track = SearchTracker(radius=9).eval()
        trace = track(self.x[:, None].expand(-1, 2, -1, -1), self.ok,
                      torch.as_tensor(groups[None]), self.lab[:, None].expand(-1, 2, -1, -1),
                      assignment=True)
        self.assertFalse(trace.window.any() or trace.attention.any())
        self.assertTrue(trace.priority.isfinite().all())

    @torch.no_grad()
    def test_single_pass_and_padding(self):
        calls = []
        self.net.query.register_forward_hook(lambda *args: calls.append('q'))
        first = self.net.groups(self.x, self.lab, self.ok)
        self.assertEqual(calls, ['q'])
        self.assertEqual(first.shape, (1, 12, 729))
        self.assertFalse(first[:, :, :27].any())
        self.assertTrue((first.sum(1) <= 1).all())
        self.assertFalse((first.sum(-1) == 1).any())
        self.assertFalse(self.net.groups(self.x, self.lab, torch.zeros_like(self.ok)).any())


if __name__ == '__main__':
    unittest.main()
