"""Object tracking for a fixed first-frame partition. No language model or text inputs."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def partition(p, confidence):
    """Optional lean seed selection. p and confidence come from the same frozen first-frame scorer."""
    m = p >= .54
    size = m.sum(1)
    quality = confidence * (p*m).sum(1) / size.clip(1)
    pool_ids = np.flatnonzero((quality >= .22) & (size >= 2))
    priority = quality[pool_ids].copy()
    chosen = []
    while len(pool_ids) and len(chosen) < 12:
        best = priority.argmax()
        if priority[best] < .22:
            break
        i = pool_ids[best]
        chosen.append(i)
        overlap = (m[pool_ids] & m[i]).sum(1)
        priority *= 1 - overlap / (size[pool_ids] + size[i] - overlap)
    out = np.zeros((12, p.shape[1]), dtype=bool)
    while chosen:
        vote = p[chosen] * m[chosen]
        vote *= quality[chosen, None]
        owner = vote.argmax(0)
        groups = (owner == np.arange(len(chosen))[:, None]) & (vote.max(0) > 0)
        small = np.flatnonzero(groups.sum(1) < 2)
        if not len(small):
            out[:len(chosen)] = groups
            break
        chosen.pop(small[-1])
    return out


def unit(x):
    return F.normalize(x.float(), dim=-1)


def pool(p, values):
    return unit(F.normalize(p.float(), p=1, dim=-1) @ values.float())


def distances(x, ref):
    """Pairwise squared distance between current patches and patches in a reference frame."""
    a, b = x[:, 1:], x[:, ref]
    d = a.square().sum(-1, keepdim=True) + b.square().sum(-1)[:, :, None]
    return (d - 2 * (a @ b.transpose(-1, -2)).float()).clamp_min(0)


class ObjectTracker(nn.Module):
    """A single state per group and two matching scales shared by both reference frames."""
    def __init__(self, local=False):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(2304), nn.Dropout(.15), nn.Linear(2304, 128))
        self.query = nn.Linear(128, 128, bias=False)
        self.key = nn.Linear(2304, 96)
        i = torch.arange(729)
        self.register_buffer("xy", torch.stack([i % 27, i // 27], -1).float())
        self.register_buffer("d2", torch.cdist(self.xy, self.xy).square())
        # Initial metric coefficients only. Training updates all eight entries.
        radii = (3, 120) if local else (16, 160)
        self.weights = nn.Parameter(torch.tensor([[12., 3., 1., 1/radii[0]], [2., 8., 1., 1/radii[1]]]).log())
        self.read = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.GroupNorm(4, 32),
                                  nn.SiLU(), nn.Conv2d(32, 1, 3, padding=1))

    def affinity(self, x, lab, valid):
        # A single Gaussian attention rule in a scaled feature space.
        raw, key = unit(x), unit(self.key(x))
        links = []
        for ref in (slice(None, 1), slice(None, -1)):
            a, b, c = (distances(v, ref) for v in (raw, key, lab[..., :3]))
            for w in self.weights.exp():
                d = w[0]*a + w[1]*b + w[2]*c + w[3]*self.d2
                links.append((-d).masked_fill(~valid[:, None, None], -1e4).softmax(-1).bfloat16())
        return links

    def forward(self, x, valid, first, lab):
        """Return logits [B,G,T-1,729] and tie-break centroids [B,G,T-1,2].

        x is the 2304-D offline feature, lab contains standardized patch colors.
        first is the object partition [B,G,729]. Empty groups and padding cannot win.
        Only permutation indices from the downstream assignment are applied to STC inputs.
        """
        b, t, n, _ = x.shape
        g = first.shape[1]
        active = first.bool().any(-1, keepdim=True) & valid[:, None]
        k = unit(self.embed(x))
        links = self.affinity(x, lab, valid)
        start = pool(first, k[:, 0])
        state, prev = start, first.float()
        logits, centers = [], []
        for j in range(1, t):
            appearance = (unit(self.query(state)) @ k[:, j].transpose(1, 2)).float()
            votes = [appearance]
            for attn, memory in zip(links, (first, first, prev, prev)):
                votes.append((memory.bfloat16() @ attn[:, j-1].transpose(1, 2)).float())
            grid = torch.stack(votes, 2).reshape(b*g, 5, 27, 27)
            score = self.read(grid).reshape(b, g, n).float().masked_fill(~active, -30)
            prev = score.sigmoid()
            weights = F.normalize(prev, p=1, dim=-1)
            state = unit(start + pool(weights, k[:, j]))
            logits.append(score)
            centers.append((weights @ self.xy).float())
        return torch.stack(logits, 2), torch.stack(centers, 2)
