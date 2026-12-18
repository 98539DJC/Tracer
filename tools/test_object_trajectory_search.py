"""CPU regression tests for object-level causal search. Run from the repository root."""
import unittest

import torch

from tools.object_trajectory_search import SearchTracker, box, search_window


class TestObjectSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(20201)
        self.model = SearchTracker(radius=2).eval()
        self.x = torch.randn(1, 4, 729, 2304)
        self.lab = torch.randn(1, 4, 729, 6)
        self.valid = torch.ones(1, 729, dtype=torch.bool)
        self.valid[:, :54] = False
        self.first = torch.zeros(1, 3, 729, dtype=torch.bool)
        self.first[0, 0].view(27, 27)[10:13, 7:11] = True
        self.first[0, 1].view(27, 27)[2:5, :3] = True

    def run_trace(self, **opts):
        return self.model(self.x, self.valid, self.first, self.lab, assignment=True, **opts)

    @torch.no_grad()
    def test_one_center_per_group_and_one_frame_delay(self):
        self.model.W_pos.weight.zero_()
        self.model.W_pos.bias.copy_(torch.tensor([2., -1.]))
        r = self.run_trace()
        self.assertEqual(r.center.shape, (1, 3, 3, 2))
        expected = torch.tensor([[8.5, 11.], [10.5, 10.], [12.5, 9.]])
        torch.testing.assert_close(r.center[0, 0], expected)
        torch.testing.assert_close(r.center[:, :, 1:], r.next_center[:, :, :-1])
        self.assertEqual(r.center[0, 1, 2, 1].item(), 2.)
        w = torch.zeros(27, 27, dtype=torch.bool)
        w[8:15, 5:13] = True
        self.assertTrue(torch.equal(r.window[0, 0, 0].view(27, 27), w))
        self.assertTrue(torch.equal(r.window[0, 0, 1].view(27, 27), w.roll((-1, 2), (0, 1))))
        fixed = self.run_trace(freeze_center=True)
        self.assertTrue(torch.equal(fixed.window[:, :, 0], fixed.window[:, :, 2]))
        self.assertTrue(torch.equal(r.logits[:, :, 0], fixed.logits[:, :, 0]))

    @torch.no_grad()
    def test_no_future_and_no_current_outside_in_state(self):
        r = self.run_trace()
        self.x[:, 3] += 10 * torch.randn_like(self.x[:, 3])
        self.lab[:, 3].zero_()
        alt = self.run_trace()
        for a, b in zip(r, alt):
            self.assertTrue(torch.equal(a[:, :, :2], b[:, :, :2]))
        outside = ~r.window[0, 0, 0]
        self.x[0, 1, outside] *= -5
        self.lab[0, 1, outside] *= -2
        alt = self.run_trace()
        for key in ('logits', 'attention', 'next_center'):
            torch.testing.assert_close(getattr(r, key)[0, 0, 0], getattr(alt, key)[0, 0, 0])

    @torch.no_grad()
    def test_quota_mask_and_priority(self):
        r = self.run_trace()
        self.assertFalse(r.window[:, :, :, :54].any())
        self.assertFalse(r.window[:, 2].any())
        self.assertTrue(torch.equal(r.priority >= 0, r.window))
        self.assertTrue((r.attention[~r.window] == 0).all())
        expected = self.first.any(-1).float()[..., None].expand(-1, -1, 3)
        torch.testing.assert_close(r.attention.sum(-1), expected)
        self.assertTrue((r.window.sum(-1) >= self.first.sum(-1)[..., None]).all())
        self.assertTrue(torch.isfinite(r.next_center).all())

    def test_minimum_expansion_at_boundary(self):
        xy = self.model.xy
        center, extent = box(self.first, xy)
        center[0, 0] = torch.tensor([0., 2.])
        quota = torch.tensor([[[17], [5], [0]]])
        w = search_window(xy, center, torch.zeros_like(extent), self.valid, quota, radius=1)
        # 4 x 4 would only contain 16 eligible patches at the corner.
        self.assertEqual(w[0, 0].sum().item(), 25)
        self.assertFalse(w[:, :, :54].any())
        self.assertFalse(w[0, 2].any())

    def test_learned_projections_receive_gradients(self):
        r = self.run_trace()
        loss = r.next_center[:, :2, :-1].square().mean() + r.logits[r.window].mean()
        loss.backward()
        for mod in (self.model.query, self.model.embed[-1], self.model.value, self.model.W_pos):
            grad = mod.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
