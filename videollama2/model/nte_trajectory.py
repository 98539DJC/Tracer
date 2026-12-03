"""Continuous-center tracking and same-frame adaptive spatial readout."""

import math
import os

import einops
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.layers import trunc_normal_

from .nte_region import AdaptiveSpatialTrajectory
from .projector import NeuralTrajectoryEvolution, STCConnectorV35


class CenterTrajectoryEvolution(NeuralTrajectoryEvolution):
    """Use the tracked center for the observation and reuse the NTE sampling grid."""

    def __init__(self, d_model, search_radius=5, beta=0.8, tau=0.5):
        nn.Module.__init__(self)
        self.d = d_model
        self.R = search_radius
        self.beta = beta
        self.tau = tau
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_pos = nn.Linear(2 * d_model, 2)
        self.W_sim = nn.Linear(d_model, 1)
        self.pos_gain = nn.Parameter(torch.ones(1))
        self.sim_gain = nn.Parameter(torch.ones(1))

    @staticmethod
    def _center_grid(pos, h, w):
        x, y = pos.unbind(dim=-1)
        return torch.stack((x / (w - 1) * 2 - 1, y / (h - 1) * 2 - 1), dim=-1).unsqueeze(2)

    def _step_evolution(self, x_t, pos_t, c_t, X_v_next):
        """
        x_t: (B, N, D), pos_t: (B, N, 2), c_t: (B, N, 1)
        X_v_next: (B, D, H, W)
        """
        B, D, H, W = X_v_next.shape

        q = self.W_Q(x_t).unsqueeze(2)
        center = self._center_grid(pos_t, H, W).to(X_v_next.dtype)

        x_t_next_evolved = F.grid_sample(
            X_v_next, center, mode="bilinear", align_corners=True,
        ).squeeze(-1).transpose(1, 2)

        # 3. Saccadic Gaze Estimator (位置更新)
        delta_pos = self.pos_gain * torch.tanh(
            self.W_pos(torch.cat([x_t_next_evolved, q.squeeze(2)], dim=-1)))  # (B, N, 2), bounded
        pos_t_next = pos_t + delta_pos
        pos_t_next = torch.stack([pos_t_next[..., 0].clamp(0, W - 1),
                                  pos_t_next[..., 1].clamp(0, H - 1)], dim=-1)

        # 4. Adaptive Temporal Decoupling (ATD)
        # bounded similarity: an unbounded W_sim output saturates the sigmoid below
        # (measured: s ~ -5.5 drove c to 0.11, so the ATD threshold fired on EVERY
        # step).  tanh keeps the fidelity in a usable dynamic range instead.
        sim_score = 3.0 * torch.tanh(self.sim_gain * self.W_sim(x_t_next_evolved * x_t))
        c_t_next = torch.sigmoid(self.beta * c_t + (1 - self.beta) * sim_score)

        # 产生 Reset Indicator
        i_t_next = (c_t_next < self.tau).to(self.W_Q.weight.dtype)

        # 发生断点时原地重采样特征复位
        resample_grid = self._center_grid(pos_t_next, H, W).to(X_v_next.dtype)
        reset_feat = F.grid_sample(X_v_next, resample_grid, mode='bilinear', align_corners=True)
        reset_feat = reset_feat.permute(0, 2, 3, 1).squeeze(2) # (B, N, D)

        # 门控融合
        x_t_next = (1 - i_t_next) * x_t_next_evolved + i_t_next * reset_feat

        return x_t_next, pos_t_next, c_t_next, i_t_next

    def _initial_state(self, frame, pos_init):
        b, _, h, w = frame.shape
        if pos_init is None:
            y, x = torch.meshgrid(torch.arange(h, device=frame.device),
                                  torch.arange(w, device=frame.device), indexing="ij")
            pos_init = torch.stack((x.flatten(), y.flatten()), -1).unsqueeze(0)
            pos_init = pos_init.expand(b, h * w, 2).to(self.W_Q.weight.dtype)
        grid = self._get_neighborhood_grid(pos_init, h, w)
        center = grid.size(2) // 2
        features = F.grid_sample(frame, grid[:, :, center:center + 1].to(frame.dtype),
                                 mode="bilinear", align_corners=True)
        features = features.squeeze(-1).transpose(1, 2)
        confidence = features.new_ones((b, h * w, 1), dtype=self.W_Q.weight.dtype)
        return features, pos_init, confidence, torch.zeros_like(confidence), grid

    @torch.no_grad()
    def _cosine_scores(self, frame, grid, features):
        query = F.normalize(features.float(), dim=-1)
        scores = []
        # Bound the temporary [B, D, slots, candidates] tensor for full-sized batches.
        with torch.autocast(device_type=frame.device.type, enabled=False):
            frame = frame.float()
            for start in range(0, grid.size(1), 32):
                region = grid[:, start:start + 32]
                candidates = F.grid_sample(
                    frame, region.float(), mode="bilinear",
                    padding_mode="border", align_corners=True,
                )
                norms = torch.linalg.vector_norm(candidates, dim=1).clamp_min(1e-12)
                dot = torch.einsum("bdnk,bnd->bnk", candidates, query[:, start:start + 32])
                scores.append(dot / norms)
        return torch.cat(scores, dim=1).masked_fill(~grid.abs().le(1).all(dim=-1), -torch.inf)

    @torch.no_grad()
    def center_routes(self, video, *, temperature):
        """Yield time observations and fixed spatial routes for the forward pass."""
        video = video.to(self.W_Q.weight.dtype)
        _, _, _, h, w = video.shape
        x, pos, confidence, _, grid = self._initial_state(video[:, 0], None)
        scores = grid.new_full(grid.shape[:-1], -torch.inf, dtype=torch.float32)
        scores[..., grid.size(2) // 2] = 0
        yield x, grid, scores

        for frame in video.unbind(1)[1:]:
            previous_x, previous_pos = x, pos
            x, pos, confidence, reset = self._step_evolution(x, pos, confidence, frame)
            grid = self._get_neighborhood_grid(torch.where(reset.bool(), pos, previous_pos), h, w)
            query = torch.where(reset.bool(), x, previous_x)
            yield x, grid, self._cosine_scores(frame, grid, query) / temperature

    def forward(self, video, reverse=False, pos_init=None):
        video = video.to(self.W_Q.weight.dtype)
        frames = video.flip(1) if reverse else video
        observation, pos, confidence, reset, _ = self._initial_state(frames[:, 0], pos_init)
        states = [(observation, pos, confidence, reset)]
        for frame in frames.unbind(1)[1:]:
            states.append(torch.utils.checkpoint.checkpoint(
                self._step_evolution, *states[-1][:3], frame, use_reentrant=False,
            ))
        if reverse:
            states.reverse()
        return tuple(torch.stack(sequence, dim=2) for sequence in zip(*states))


class NTETrajectoryConnector(STCConnectorV35):
    """Center-tracked temporal tokens or spatial path tokens for video captioning."""

    def __init__(self, config, spatial):
        super().__init__(config)
        dim = self.encoder_hidden_size
        self.pre_norm = nn.LayerNorm(dim)
        self.nte = CenterTrajectoryEvolution(dim)
        self.nte.apply(self._init_tracker_weights)
        nn.init.normal_(self.nte.W_pos.weight, std=1e-3)
        nn.init.zeros_(self.nte.W_pos.bias)
        nn.init.zeros_(self.nte.W_sim.weight)
        nn.init.zeros_(self.nte.W_sim.bias)
        self.spatial_only = getattr(config, "nte_spatial_only", False)
        if self.spatial_only and not spatial:
            raise ValueError("Spatial-only captioning requires center-tracked spatial paths")
        if spatial:
            self.cosine_temperature = float(getattr(config, "nte_cosine_temperature", 0.3))
            if not math.isfinite(self.cosine_temperature) or self.cosine_temperature <= 0:
                raise ValueError("nte_cosine_temperature must be finite and positive")
        self.fuse = None
        if spatial:
            # A saved checkpoint without this field used the full spatial readout.
            self.fusion_mix = float(getattr(config, "nte_fusion_mix", 1.0))
            if not 0.0 <= self.fusion_mix <= 1.0:
                raise ValueError("nte_fusion_mix must be between 0 and 1")
            self.fuse = AdaptiveSpatialTrajectory(
                dim, self.nte.R, threshold=getattr(config, "nte_region_threshold", 0.5),
                width=dim, heads=8, position_in_input=True,
            )
            # A zero offset keeps the configured initial mix and gives the gate
            # a direct gradient in the same optimizer group as attention.
            learnable = getattr(config, "nte_fusion_learnable", False) and not self.spatial_only
            self.fuse.register_parameter("mix_delta", nn.Parameter(torch.zeros(())) if learnable else None)
            # Preserve the value scale when adapting the pretrained STC.
            nn.init.eye_(self.fuse.patch_kv.weight[dim:, :, 0, 0])
            nn.init.eye_(self.fuse.output.weight)
        self.freeze_tracker()

    def freeze_tracker(self):
        # The time-only training stage explicitly enables tracker optimization.
        self.pre_norm.requires_grad_(False)
        self.nte.requires_grad_(False)

    @staticmethod
    def _init_tracker_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=.02)
            nn.init.zeros_(module.bias)

    def _normalized_video(self, x):
        if x.ndim == 4:
            size = math.isqrt(x.size(2))
            x = einops.rearrange(x, "b t (h w) d -> b t h w d", h=size, w=size)
        return einops.rearrange(self.pre_norm(x), "b t h w d -> b t d h w")

    def forward(self, x):
        frames = self._normalized_video(x)
        loss_data = None
        if self.fuse is None:
            features, pos, confidence, reset = self.nte(frames)
            tokens = features.transpose(1, 2)
            if self.nte.W_Q.weight.requires_grad and self.training and torch.is_grad_enabled() and os.environ.get("ST_AUX_LOSS", "1") == "1":
                _, pos_bwd, _, _ = self.nte(frames, reverse=True, pos_init=pos[:, :, -1].detach())
                loss_data = {
                    "x_fwd": features, "pos_fwd": pos, "c_fwd": confidence, "i_fwd": reset,
                    "pos_bwd": pos_bwd, "pos_gain": self.nte.pos_gain.detach(),
                    "sim_gain": self.nte.sim_gain.detach(),
                }
        else:
            tokens = self._spatial_fusion_tokens(frames)
        h, w = frames.shape[-2:]
        grid = einops.rearrange(tokens, "b t (h w) d -> b t h w d", h=h, w=w)
        return super().forward(grid), loss_data

    def _spatial_fusion_tokens(self, frames):
        routes = self.nte.center_routes(frames, temperature=self.cosine_temperature)
        mix = 1.0 if self.spatial_only else self.fusion_mix
        if self.fuse.mix_delta is not None:
            mix = (self.fuse.mix_delta.float() + mix).clamp(0.0, 1.0)
        outputs = []
        for frame, (temporal, grid, scores) in zip(frames.unbind(1), routes, strict=True):
            coords, order, key_mask, _ = self.fuse.prepare_region(grid, scores, native=True)
            query_features = None if self.spatial_only else temporal
            args = (frame, coords, order, key_mask, query_features)
            if torch.is_grad_enabled() and self.training:
                spatial_readout = torch.utils.checkpoint.checkpoint(
                    self.fuse._attend, *args, use_reentrant=False,
                )
            else:
                spatial_readout = self.fuse._attend(*args)
            if isinstance(mix, torch.Tensor):
                temporal = torch.lerp(temporal, spatial_readout, mix.to(temporal.dtype))
            elif mix == 1.0:
                temporal = spatial_readout
            else:
                temporal = torch.lerp(temporal, spatial_readout, mix)
            outputs.append(temporal)
        return torch.stack(outputs, dim=1)
