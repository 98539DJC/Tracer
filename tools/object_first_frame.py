"""Pairwise first-frame object membership. No temporal state or language input."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FirstFrameGroups(nn.Module):
    """A single same-foreground matrix. Its diagonal supplies the seed scores.

    x is [B,729,2304], lab is [B,729,6], valid is a boolean [B,729] mask.
    The forward method returns logits for training. Use groups() for tracking.
    """

    def __init__(self, dim=160):
        super().__init__()
        self.embed = nn.Sequential(
            nn.LayerNorm(2304), nn.Dropout(.22), nn.Linear(2304, dim),
            nn.LayerNorm(dim), nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(dim + 9, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
        )
        self.query = nn.Linear(dim, 64)
        self.key = nn.Linear(dim, 64)
        i = torch.arange(729)
        xy = torch.stack((i % 27, i // 27), -1).float() / 13 - 1
        self.register_buffer("xy", xy, persistent=False)
        # Axial RoPE: 16 rotation planes per coordinate, shared by query and key.
        frequency = 10000 ** (-torch.arange(16).float() / 16)
        phase = ((xy + 1) * 13).unsqueeze(-1) * frequency
        self.register_buffer("phase", phase.flatten(1), persistent=False)

    def encode(self, x, lab, valid):
        """Keep the existing spatial context in the patch encoder."""
        h = self.embed(x)
        z = torch.cat((h.float(), lab, self.xy.expand(len(x), -1, -1),
                       valid.unsqueeze(-1).float()), dim=-1)
        grid = z.transpose(1, 2).reshape(len(x), -1, 27, 27)
        return h + self.conv(grid).flatten(2).transpose(1, 2)

    def rotate(self, x):
        a, b = x.float().chunk(2, -1)
        c, s = self.phase.cos(), self.phase.sin()
        return torch.cat((a * c - b * s, a * s + b * c), -1)

    def forward(self, x, lab, valid):
        h = self.encode(x, lab, valid)
        q, k = self.rotate(self.query(h)), self.rotate(self.key(h))
        score = torch.bmm(q, k.transpose(1, 2)).float() / math.sqrt(q.shape[-1])
        return score.masked_fill(~(valid[:, None, :] & valid[:, :, None]), -25)

    @torch.no_grad()
    def groups(self, x, lab, valid):
        """Return exclusive foreground membership [B,12,729] on the input device."""
        if self.training:
            raise RuntimeError("Call eval() before producing a fixed first-frame partition")
        scores = self(x, lab, valid).sigmoid().cpu().numpy()
        result = [select_groups(p, ok) for p, ok in zip(scores, valid.cpu().numpy())]
        return torch.as_tensor(np.stack(result), device=x.device)


def partition_loss(logits, reference, valid):
    """Training recipe used for maskA/B. Reference is [batch,objects,729].

    A pair is positive if both patches belong to a common foreground object.
    The diagonal is thus the foreground label. Equalize contributions of
    different object sizes by weighting each seed by inverse mask size.
    """
    masks = (reference.bool() & valid[:, None]).float()
    target = torch.bmm(masks.transpose(1, 2), masks).float().clamp_max(1)
    foreground = masks.any(1).float()
    diagonal = F.binary_cross_entropy_with_logits(
        logits.diagonal(dim1=1, dim2=2), foreground, reduction="none")
    seed_loss = (diagonal * valid).sum() / valid.sum().clamp_min(1)

    p = logits.float().sigmoid()
    size = target.sum(-1)
    dice_loss = 1 - (2 * (p * target).sum(-1) + 1) / (p.sum(-1) + size + 1)
    weight = foreground / size.clamp_min(1)
    member_loss = (dice_loss * weight).sum() / weight.sum().clamp_min(1.)
    return seed_loss + member_loss


def select_groups(probability, valid):
    """Threshold, linearly suppress overlapping proposals and assign each patch once.

    Zero rows indicate inactive object IDs. Remaining valid patches go to background.
    No dummy token is ever added to the caption model.
    """
    masks = (probability >= .5) & valid[None, :]
    size = masks.sum(1)
    quality = probability.diagonal()
    ids = np.flatnonzero(valid & (size >= 2) & (quality >= .5))
    priority = quality[ids].copy()
    chosen = []
    while len(ids) and len(chosen) < 12:
        best = priority.argmax()
        if priority[best] < .5:
            break
        seed = ids[best]
        chosen.append(seed)
        inter = (masks[ids] & masks[seed]).sum(-1)
        priority *= 1 - inter / (size[ids] + size[seed] - inter)

    out = np.zeros((12, len(valid)), dtype=bool)
    while chosen:
        scores = np.where(masks[chosen], probability[chosen], 0)
        winner = scores.argmax(0)
        groups = masks[chosen] & (np.arange(len(chosen))[:, None] == winner)
        tiny = np.flatnonzero(groups.sum(1) < 2)
        if not len(tiny):
            out[:len(groups)] = groups
            break
        chosen.pop(tiny[-1])
    return out
