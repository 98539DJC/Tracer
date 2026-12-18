"""Causal object-level NTE with learned gaze and a finite patch search window.

Inputs have the same layout as slimLocal. Centers are (x, y) in patch units.
One state and one predicted search center per group, never one per member.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .object_trajectory_tracker import ObjectTracker, pool, unit
else:
    from object_trajectory_tracker import ObjectTracker, pool, unit


class SearchTrace(NamedTuple):
    logits: torch.Tensor      # [B,G,T-1,729], logits inside the window
    center: torch.Tensor      # [B,G,T-1,2], center used BEFORE the current observation
    next_center: torch.Tensor # [B,G,T-1,2], prediction AFTER the current observation
    window: torch.Tensor      # [B,G,T-1,729], valid locations only
    attention: torch.Tensor   # [B,G,T-1,729], state-update weights
    priority: torch.Tensor    # Local probabilities first, full-frame fallback for assignment


def box(mask, xy):
    """Inclusive bounding box of a patch set. Empty sets have zero center and size."""
    mask = mask.bool()
    lo = torch.where(mask[..., None], xy, 27.).amin(-2)
    hi = torch.where(mask[..., None], xy, -1.).amax(-2)
    present = mask.any(-1, keepdim=True)
    return ((lo + hi) * .5 * present, (hi - lo) * .5 * present)


def search_window(xy, center, extent, valid, quota, radius=5):
    """Round the top-left coordinate once so even-width boxes retain both extremes.

    If clipped at an edge or too small, expand symmetrically by the minimum number
    of grid cells needed for the group's quota before cross-group competition.
    """
    start = torch.floor(center - extent + .5)
    end = start + 2 * extent
    excess = torch.maximum(start[..., None, :] - xy, xy - end[..., None, :]).amax(-1)
    eligible = valid[:, None] & (quota > 0)
    required = excess.masked_fill(~eligible, 100.).sort(-1).values.gather(
        -1, (quota.long() - 1).clamp_min(0))
    return eligible & (excess <= required.clamp_min(radius))


class SearchTracker(ObjectTracker):
    """Reuse slimLocal's two reference maps and replace its state/position updates."""
    def __init__(self, domain="box", radius=5, relative=True):
        super().__init__(local=True)
        if domain not in ("box", "fixed", "global") or int(radius) != radius or radius < 0:
            raise ValueError("Invalid search domain or radius")
        self.domain, self.radius, self.relative = domain, int(radius), relative
        self.value = nn.Linear(128, 128, bias=False)
        nn.init.eye_(self.value.weight)
        # Position input is the attended value and previous query. The spatial
        # value variant augments each V with its displacement from this center.
        self.W_pos = nn.Linear(258 if relative else 256, 2)
        nn.init.normal_(self.W_pos.weight, std=1e-3)
        nn.init.zeros_(self.W_pos.bias)
        if relative:
            with torch.no_grad():
                self.W_pos.weight[:, 128:130].copy_(torch.eye(2))

    def _read(self, votes, window):
        b, g, _, n = votes.shape
        grid = votes.masked_fill(~window[:, :, None], 0).reshape(b*g, 5, 27, 27)
        return self.read(grid).reshape(b, g, n).float().masked_fill(~window, -30)

    def forward(self, x, valid, first, lab, *, assignment=False, freeze_center=False):
        """Training needs only local logits. Use assignment=True for strict quota routing.

        A global score map is evaluated solely as a fallback for local quota
        conflicts. No global fallback result updates the causal state.
        """
        first = first.float() * valid[:, None]
        quota = first.sum(-1, keepdim=True)
        visible = quota > 0
        active = visible & valid[:, None]
        center, extent = box(first, self.xy)
        if self.domain == "fixed":
            extent = torch.zeros_like(extent)
        grid_center, grid_extent = box(valid, self.xy)
        lo, hi = (v[:, None, :] for v in (grid_center-grid_extent, grid_center+grid_extent))
        k = unit(self.embed(x))
        v = self.value(k).float()
        correspondences = self.affinity(x, lab, valid)
        initial = pool(first, v[:, 0])
        state, prev = initial, first
        history = []
        for t in range(1, x.shape[1]):
            region = active if self.domain == "global" else search_window(
                self.xy, center, extent, valid, quota, self.radius)
            q = unit(self.query(state))
            sim = (q @ k[:, t].transpose(1, 2)).float()
            maps = [sim]
            for link, memory in zip(correspondences, (first, first, prev, prev)):
                maps.append((memory.bfloat16() @ link[:, t-1].transpose(1, 2)).float())
            votes = torch.stack(maps, 2)
            logits = self._read(votes, region)
            prev = logits.sigmoid() * region

            # With unit vectors, sqrt(d) * cosine equals a scaled dot product
            # between Q and K each normalized to length sqrt(d).
            s = sim * (q.shape[-1] ** .5) + F.logsigmoid(logits)
            alpha = s.masked_fill(~region, -1e4).softmax(-1) * region
            obs = (alpha @ v[:, t]).float()
            state = unit(initial + unit(obs))

            values = [obs]
            if self.relative:
                offsets = self.xy - center[..., None, :]
                values.append((alpha[..., None] * offsets).sum(-2))
            delta = self.W_pos(torch.cat([*values, q], dim=-1)).float()
            predicted = (center + delta).clamp(min=lo, max=hi) * visible
            if freeze_center:
                predicted = center
            priority = prev
            if assignment and self.domain != "global":
                # Distinct priority bands implement two passes in the original
                # exclusive allocator: all local bids before any global bid.
                with torch.no_grad():
                    global_prob = self._read(votes, active).sigmoid()
                    priority = torch.where(region, prev.double(), global_prob.double()-2.)
            history.append((logits, center, predicted, region, alpha, priority))
            center = predicted
        return SearchTrace(*(torch.stack(tensors, 2) for tensors in zip(*history)))
