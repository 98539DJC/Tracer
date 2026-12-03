"""Spatial trajectories from the candidates already scored by NTE."""

import ctypes
import math
import os
from collections import deque
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=None)
def _four_neighbors(side):
    neighbors = []
    for cell in range(side * side):
        y, x = divmod(cell, side)
        neighbors.append(tuple(
            ny * side + nx
            for ny, nx in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x))
            if 0 <= ny < side and 0 <= nx < side
        ))
    return tuple(neighbors)


def _visit_region(start, region, neighbors, scores):
    """First-visit order of score-prioritized DFS, including bridge cells."""
    visited = set()
    order = []
    stack = [start]
    while stack:
        cell = stack.pop()
        if cell in visited:
            continue
        visited.add(cell)
        order.append(cell)
        children = [n for n in neighbors[cell] if n in region and n not in visited]
        stack.extend(sorted(children, key=lambda n: (-scores[n], n), reverse=True))
    return order


def _ordered_region(start, scores, valid, selected, neighbors):
    """Connect every selected cell, then emit selected cells in DFS order."""
    region = set(selected)
    order = _visit_region(start, region, neighbors, scores)
    while len(order) < len(region):
        reached = set(order)
        queue = deque(sorted(reached))
        parents = {}
        # Multi-source BFS from the joined component to the nearest other one.
        while queue:
            cell = queue.popleft()
            if cell in region and cell not in reached:
                break
            for neighbor in neighbors[cell]:
                if (neighbor not in reached and neighbor not in parents
                        and valid[neighbor]):
                    parents[neighbor] = cell
                    queue.append(neighbor)
        else:
            raise ValueError("Selected NTE candidates cannot be connected within the valid grid")
        while cell not in reached:
            region.add(cell)
            cell = parents[cell]
        order = _visit_region(start, region, neighbors, scores)
    return [cell for cell in order if cell in selected]


@lru_cache(maxsize=1)
def _native_order():
    path = os.environ.get("NTE_REGION_ORDER_LIB")
    if not path:
        return None
    function = ctypes.CDLL(path).nte_region_order
    vector = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    function.argtypes = [vector(np.float32), vector(np.bool_), vector(np.bool_),
                         vector(np.int64), vector(np.int64),
                         ctypes.c_int, ctypes.c_int, ctypes.c_int, vector(np.int64)]
    function.restype = ctypes.c_int
    return function


def pack_region_indices(scores, side, threshold, *, native=False):
    """Scores [M, side²] are raw logits with invalid positions set to -inf."""
    neighbors = _four_neighbors(side)
    # softmax(logits) / max(softmax(logits)) >= threshold
    # is equivalent to logits >= max(logits) + log(threshold).
    peak_indices = scores.argmax(axis=1)
    peaks = scores[np.arange(len(scores)), peak_indices, None]
    valid = np.isfinite(scores)
    selected = valid & (scores >= peaks + math.log(threshold))
    counts = selected.sum(axis=1)
    width = max(1, int(counts.max()))
    indices = np.full((len(scores), width), side * side // 2, dtype=np.int64)
    order_native = _native_order() if native and scores.dtype == np.float32 else None
    if order_native is not None:
        if scores.shape[1] != side * side:
            raise ValueError('Scores must contain one column per candidate cell')
        failure = order_native(
            np.ascontiguousarray(scores), np.ascontiguousarray(valid), np.ascontiguousarray(selected),
            peak_indices.astype(np.int64, copy=False), counts.astype(np.int64, copy=False),
            len(scores), side, width, indices,
        )
        if failure:
            raise ValueError("Selected NTE candidates cannot be connected within the valid grid")
        return indices, counts
    for row in np.flatnonzero(counts):
        cells = set(np.flatnonzero(selected[row]).tolist())
        order = _ordered_region(
            peak_indices[row], scores[row].tolist(), valid[row].tolist(), cells, neighbors
        )
        indices[row, :len(order)] = order
    return indices, counts


class AdaptiveSpatialTrajectory(nn.Module):
    """Use one cross-attention query per tracked slot and its own spatial keys/values."""

    def __init__(self, channels, search_radius, threshold=0.5, width=128, heads=4, *, position_in_input=False):
        super().__init__()
        if not 0.0 < threshold <= 1.0:
            raise ValueError("nte_region_threshold must be in (0, 1]")
        if width % heads:
            raise ValueError("Spatial attention width must be divisible by the number of heads")
        self.side = 2 * search_radius + 1
        self.threshold = threshold
        self.heads = heads
        self.head_dim = width // heads
        self.query = nn.Linear(channels, width)
        self.patch_kv = nn.Conv2d(channels, 2 * width, kernel_size=1, bias=False)
        self.position_in_input = position_in_input
        position_width = channels if position_in_input else 2 * width
        self.sequence_position = nn.Embedding(self.side ** 2, position_width)
        self.output = nn.Linear(width, channels)
        nn.init.normal_(self.sequence_position.weight, std=0.02)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, temporal, frame, grid, logits, reset):
        update, active = self._read(frame, grid, logits, temporal, reset)
        return torch.where(active, temporal + update, temporal)

    def _read(self, frame, grid, logits, query_features=None, reset=None):
        coords, order, key_mask, active = self.prepare_region(grid, logits, reset)
        return self._attend(frame, coords, order, key_mask, query_features), active

    def prepare_region(self, grid, logits, reset=None, *, native=False):
        batch, slots = logits.shape[:2]
        with torch.no_grad():
            in_frame = grid.detach().abs().le(1).all(dim=-1)
            usable = in_frame & torch.isfinite(logits)
            if reset is not None:
                usable &= reset == 0
            scores = logits.detach().float().masked_fill(~usable, -torch.inf)
            indices, counts = pack_region_indices(
                scores.flatten(0, 1).cpu().numpy(), self.side, self.threshold, native=native
            )
            indices = torch.from_numpy(indices).to(grid.device)
            counts = torch.from_numpy(counts).to(grid.device)
            order = torch.arange(indices.size(1), device=grid.device)
            # Give bypassed rows one dummy key so attention always has a valid row.
            key_mask = (order[None, :] < counts.clamp_min(1)[:, None])[:, None, None, :]

        coords = indices.reshape(batch, slots, -1, 1).expand(-1, -1, -1, 2)
        coords = grid.gather(dim=2, index=coords)
        active = counts.reshape(batch, slots, 1) > 0
        coords = coords.masked_fill(~active.unsqueeze(-1), 0)
        return coords, order, key_mask, active

    def _attend(self, frame, coords, order, key_mask, query_features=None):
        batch, slots = coords.shape[:2]
        kv_map = self.patch_kv(frame)
        # Linear projection commutes with bilinear interpolation; project the map once.
        kv = F.grid_sample(
            kv_map, coords.to(kv_map.dtype), mode="bilinear",
            padding_mode="border", align_corners=True,
        ).permute(0, 2, 3, 1).reshape(batch * slots, order.numel(), -1)
        if query_features is None:
            peak = F.grid_sample(frame, coords[:, :, :1].to(frame.dtype), mode="bilinear",
                                 padding_mode="border", align_corners=True)
            query_features = peak.squeeze(-1).transpose(1, 2)
        return self._attend_tokens(query_features, kv, order, key_mask)

    def _attend_tokens(self, query_features, kv, order, key_mask=None):
        batch, slots = query_features.shape[:2]
        position = self.sequence_position(order)
        if self.position_in_input:
            # K/V projection of (patch + position), factored to reuse the
            # projected frame and avoid materializing raw patches per path.
            position = F.linear(position, self.patch_kv.weight[:, :, 0, 0])
        kv = kv + position.to(kv.dtype)
        key, value = kv.reshape(batch * slots, order.numel(), 2, self.heads, self.head_dim).unbind(2)
        query = self.query(query_features).reshape(batch * slots, self.heads, 1, self.head_dim)
        update = F.scaled_dot_product_attention(
            query, key.transpose(1, 2), value.transpose(1, 2), attn_mask=key_mask
        )
        return self.output(update.reshape(batch, slots, -1))
