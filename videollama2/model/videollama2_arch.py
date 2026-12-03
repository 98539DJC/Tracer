# Adopted from https://github.com/haotian-liu/LLaVA. Below is the original copyright:
#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
from abc import ABC, abstractmethod

import einops
import torch
import torch.nn as nn

from .projector import load_mm_projector, build_vision_projector
from .encoder import build_vision_tower
from ..constants import IGNORE_INDEX, NUM_FRAMES, MODAL_INDEX_MAP

_MEM_DEBUG = os.environ.get('TRACER_MEM_DEBUG', '0') == '1'


class Videollama2MetaModel:

    def __init__(self, config):
        super(Videollama2MetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config)
            self.mm_projector = build_vision_projector(config)

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        # When video features are cached offline the SigLIP tower must never be
        # built, regardless of what --vision_tower says.
        if getattr(self.config, 'use_precomputed_features', False):
            vision_tower = 'precomputed'
            try:
                model_args.vision_tower = 'precomputed'
            except Exception:
                pass
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args, load_pretrained=True)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.nte_spatial_only = getattr(model_args, 'nte_spatial_only', False)
        if self.config.nte_spatial_only and self.config.mm_projector_type != 'tracer_nte_center_dual':
            raise ValueError("Spatial-only captioning requires tracer_nte_center_dual")
        if self.config.mm_projector_type == 'tracer_nte_center_dual':
            self.config.nte_region_threshold = model_args.nte_region_threshold
            self.config.nte_cosine_temperature = model_args.nte_cosine_temperature
            self.config.nte_fusion_mix = 1.0 if self.config.nte_spatial_only else model_args.nte_fusion_mix
            self.config.nte_fusion_learnable = not self.config.nte_spatial_only
        # ---- 方案 v2（Tracer + Vim Cross-Mamba + RFM）架构字段 ----
        # 必须在 build_vision_projector 之前写入 config，且随后会随 checkpoint 保存。
        for _k in ('st_fusion_mode', 'st_scan_mode', 'st_align_mode',
                   'st_fusion_scale', 'st_rank_weight', 'st_frame_chunk'):
            if hasattr(model_args, _k):
                setattr(self.config, _k, getattr(model_args, _k))
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            _llm_src = os.path.realpath(getattr(model_args, 'model_path', '') or '')
            _proj_raw = pretrain_mm_mlp_adapter
            _proj_src = os.path.realpath(_proj_raw)

            if os.path.exists(pretrain_mm_mlp_adapter):
                is_local = True
                if os.path.isdir(pretrain_mm_mlp_adapter):
                    mm_projector_weights = load_mm_projector(pretrain_mm_mlp_adapter)
                else:
                    mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            else:
                # The projector weights are a REQUIRED, explicitly given local file.
                # Silently falling back to a Hub-cache lookup hides a bad path (and with
                # HF_HUB_OFFLINE=1 it cannot work at all), so fail loudly instead.
                raise FileNotFoundError(
                    '[PROJ] projector weights not found: %s (resolved: %s).\n'
                    '       Pass an existing path, e.g. '
                    '--pretrain_mm_mlp_adapter '
                    'DAMO-NLP-SG/VideoLLaMA2.1-7B-16F-Base/mm_projector.bin, '
                    'and make sure DAMO-NLP-SG is linked into the project root.'
                    % (_proj_raw, _proj_src))

            # LLM and projector must come from DIFFERENT checkpoints.  If the projector
            # file sits inside the LLM checkpoint dir we would be loading the full
            # model's own projector, silently defeating the Base initialisation.
            if _llm_src and _proj_src.startswith(_llm_src.rstrip(os.sep) + os.sep):
                raise RuntimeError(
                    '[PROJ] refusing to start: the projector weights (%s) live inside '
                    'the LLM checkpoint (%s).\n'
                    '       Qwen2 must come from .../VideoLLaMA2.1-7B-16F and the '
                    'projector from .../VideoLLaMA2.1-7B-16F-Base/mm_projector.bin.'
                    % (_proj_src, _llm_src))

            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            # self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))
            # set strict=False to avoid missing key error regarding bert.embeddings.position_ids
            _proj_sd = get_w(mm_projector_weights, 'mm_projector')
            _load_ret = self.mm_projector.load_state_dict(_proj_sd, strict=False)
            if self.config.mm_projector_type in ('tracer_nte_center_time', 'tracer_nte_center_dual'):
                is_dual = self.config.mm_projector_type == 'tracer_nte_center_dual'
                allowed_missing = ('fuse.',) if is_dual else ('pre_norm.', 'nte.')
                missing = [key for key in _load_ret.missing_keys if not key.startswith(allowed_missing)]
                if missing or (is_dual and _load_ret.unexpected_keys):
                    raise RuntimeError(
                        f'Trajectory initialization mismatch. Missing: {missing}. '
                        f'Unexpected: {_load_ret.unexpected_keys}'
                    )
            if int(os.environ.get('LOCAL_RANK', 0)) == 0:
                _own = sorted({k.split('.')[0] for k in self.mm_projector.state_dict()})
                _from_ckpt = sorted({k.split('.')[0] for k in _proj_sd})
                _kept = [m for m in _own if m not in _from_ckpt]
                print('[PROJ] LLM        <- %s' % (_llm_src or getattr(model_args, 'model_path', '?')),
                      flush=True)
                print('[PROJ] projector  <- %s  (local=%s)' % (_proj_src, is_local), flush=True)
                print('[PROJ] loaded %d/%d tensors into %s | missing=%d unexpected=%d'
                      % (len(_proj_sd), len(self.mm_projector.state_dict()),
                         type(self.mm_projector).__name__,
                         len(_load_ret.missing_keys), len(_load_ret.unexpected_keys)),
                      flush=True)
                print('[PROJ] modules taken from the projector checkpoint: %s' % _from_ckpt, flush=True)
                print('[PROJ] modules kept at their own init (not in that checkpoint): %s'
                      % _kept, flush=True)


class Videollama2MetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def num_frames(self):
        if hasattr(self.config, 'num_frames'):
            return self.config.num_frames
        else:
            return NUM_FRAMES

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def encode_images_or_videos(self, images):
        num_frames = self.config.num_frames if hasattr(self.config, 'num_frames') else NUM_FRAMES

        # ------------------------------------------------------------------
        # Fast path: features were cached offline, so the vision tower is
        # skipped entirely.  The dataset then yields (t, n, h) tensors instead
        # of (t, c, h, w) pixel tensors.
        # ------------------------------------------------------------------
        use_precomputed = bool(getattr(self.config, 'use_precomputed_features', False))
        if not use_precomputed and len(images) > 0 and images[0][0].dim() == 3:
            use_precomputed = True  # auto-detect by tensor rank

        if use_precomputed:
            feat_batch = []
            for data, modal in images:
                assert data.dim() == 3, (
                    'precomputed feature path expects (t, n, h) tensors, got %s'
                    % (tuple(data.shape),))
                feat_batch.append(data)
            frames_features = torch.stack(feat_batch, dim=0)  # (b, t, n, h)
            if _MEM_DEBUG:
                print(f'[MEMDBG] precomputed features {tuple(frames_features.shape)} '
                      f'{frames_features.dtype}', flush=True)
        else:
            data_batch = []
            for i, (data, modal) in enumerate(images):
                if modal == 'image':
                    data = data.expand(num_frames, -1, -1, -1)
                else:
                    data = data
                data_batch.append(data)

            data_batch = torch.stack(data_batch, dim=0)

            assert len(data_batch.size()) == 5
            batch_size = data_batch.size(0)

            frames = einops.rearrange(data_batch, 'b t c h w -> (b t) c h w')
            frames_features = self.get_model().get_vision_tower()(frames)
            if _MEM_DEBUG:
                print(f'[MEMDBG] after vision_tower: {torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
            frames_features = einops.rearrange(frames_features, '(b t) n h -> b t n h', b = batch_size)

        # 【修改点 1】: 兼容返回 tuple 的情况
        agg_output = self.temporal_aggregator(frames_features)
        if _MEM_DEBUG:
            print(f'[MEMDBG] after projector: {torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
        if isinstance(agg_output, tuple):
            return agg_output # 返回 (video_features, loss_data)
        else:
            return agg_output, None

    def temporal_aggregator(self, frames_features):
        """Temporal aggregation of frame features.
        Args:
            frames_features (torch.Tensor): Frame features with shape (b, t, n, h).
        Returns:
            torch.Tensor: Video features with shape (b, n, h).
            OR Tuple[torch.Tensor, dict]: (Video features, loss_data dict).
        """
        # TODO: improve the merging method.
        # *********** mean pooling *************
        if self.config.mm_projector_type == "mlp2x_gelu" or self.config.mm_projector_type == "linear":
            video_features = self.get_model().mm_projector(frames_features.mean(1))
        # *********** spatial convolution *************
        elif self.config.mm_projector_type == "spatial_conv":
            video_features = self.get_model().mm_projector(frames_features)
        # *********** spatial pooling *************
        elif self.config.mm_projector_type == "spatial_pool":
            video_features = self.get_model().mm_projector(frames_features)
        # *********** time  ************
        elif "tc_connector" in self.config.mm_projector_type or "tp_connector" in self.config.mm_projector_type:
            video_features = self.get_model().mm_projector(frames_features)
        elif "tracer" in self.config.mm_projector_type or "route_mamba" in self.config.mm_projector_type or "mamba" in self.config.mm_projector_type or "vim_spatial" in self.config.mm_projector_type or "tracer_vim_cross" in self.config.mm_projector_type:
            video_features, loss_data = self.get_model().mm_projector(frames_features)
            return video_features, loss_data
        else:
            raise Exception(f"Unsupported projector type {self.config.mm_projector_type}!!!")

        return video_features

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, attention_mask, past_key_values, labels, images
    ):
        vision_tower = self.get_vision_tower()
        # NOTE: text-only situation
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            # 【修改点 2】: 文本模式下，末尾追加一个 None 表示 loss_data 缺失
            return input_ids, attention_mask, past_key_values, None, labels, None

        # 【修改点 3】: 解包接收 features 和 loss_data
        mm_features, loss_data = self.encode_images_or_videos(images)

        new_input_embeds = []
        new_labels = [] if labels is not None else None
        cur_mm_idx = 0
        # replace image/video/audio tokens with pre-computed embeddings
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_multimodals = sum((cur_input_ids == mm_token_idx).sum() for mm_token_idx in MODAL_INDEX_MAP.values())
            # pure text input
            if num_multimodals == 0:
                half_len = cur_input_ids.shape[0] // 2
                cur_mm_features = mm_features[cur_mm_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids[:half_len])
                cur_input_embeds_2 = self.get_model().embed_tokens(cur_input_ids[half_len:])
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_mm_features[0:0], cur_input_embeds_2], dim=0)
                new_input_embeds.append(cur_input_embeds)
                if labels is not None:
                    new_labels.append(labels[batch_idx])
                cur_mm_idx += 1 
                continue

            cur_new_input_embeds = []
            if labels is not None:
                cur_labels = labels[batch_idx]
                cur_new_labels = []
                assert cur_labels.shape == cur_input_ids.shape

            mm_token_indices = torch.where(sum([cur_input_ids == mm_token_idx for mm_token_idx in MODAL_INDEX_MAP.values()]))[0]
            while mm_token_indices.numel() > 0:
                cur_mm_features = mm_features[cur_mm_idx]
                mm_token_start = mm_token_indices[0]

                cur_new_input_embeds.append(self.get_model().embed_tokens(cur_input_ids[:mm_token_start])) 
                cur_new_input_embeds.append(cur_mm_features)
                if labels is not None:
                    cur_new_labels.append(cur_labels[:mm_token_start])
                    cur_new_labels.append(torch.full((cur_mm_features.shape[0],), IGNORE_INDEX, device=labels.device, dtype=labels.dtype))
                    cur_labels = cur_labels[mm_token_start+1:]

                cur_mm_idx += 1
                cur_input_ids = cur_input_ids[mm_token_start+1:] 
                mm_token_indices = torch.where(sum([cur_input_ids == mm_token_idx for mm_token_idx in MODAL_INDEX_MAP.values()]))[0]

            if cur_input_ids.numel() > 0:
                cur_new_input_embeds.append(self.get_model().embed_tokens(cur_input_ids))
                if labels is not None:
                    cur_new_labels.append(cur_labels)
            cur_new_input_embeds = [x.to(device=self.device) for x in cur_new_input_embeds]
            # NOTE: one cur_new_input_embeds per each  
            cur_new_input_embeds = torch.cat(cur_new_input_embeds, dim=0)
            new_input_embeds.append(cur_new_input_embeds)
            if labels is not None:
                cur_new_labels = torch.cat(cur_new_labels, dim=0)
                new_labels.append(cur_new_labels)

        # padding
        if any(x.shape != new_input_embeds[0].shape for x in new_input_embeds):
            max_len = max(x.shape[0] for x in new_input_embeds)

            new_input_embeds_align = []
            for cur_new_embed in new_input_embeds:
                cur_new_embed = torch.cat((cur_new_embed, torch.zeros((max_len - cur_new_embed.shape[0], cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0)
                new_input_embeds_align.append(cur_new_embed)
            new_input_embeds = torch.stack(new_input_embeds_align, dim=0)

            if labels is not None:
                new_labels_align = []
                _new_labels = new_labels
                for cur_new_label in new_labels:
                    cur_new_label = torch.cat((cur_new_label, torch.full((max_len - cur_new_label.shape[0],), IGNORE_INDEX, dtype=cur_new_label.dtype, device=cur_new_label.device)), dim=0)
                    new_labels_align.append(cur_new_label)
                new_labels = torch.stack(new_labels_align, dim=0)

            if attention_mask is not None:
                new_attention_mask = []
                for cur_attention_mask, cur_new_labels, cur_new_labels_align in zip(attention_mask, _new_labels, new_labels):
                    new_attn_mask_pad_left = torch.full((cur_new_labels.shape[0] - labels.shape[1],), True, dtype=attention_mask.dtype, device=attention_mask.device)
                    new_attn_mask_pad_right = torch.full((cur_new_labels_align.shape[0] - cur_new_labels.shape[0],), False, dtype=attention_mask.dtype, device=attention_mask.device)
                    cur_new_attention_mask = torch.cat((new_attn_mask_pad_left, cur_attention_mask, new_attn_mask_pad_right), dim=0)
                    new_attention_mask.append(cur_new_attention_mask)
                attention_mask = torch.stack(new_attention_mask, dim=0)
                assert attention_mask.shape == new_labels.shape
        else:
            new_input_embeds = torch.stack(new_input_embeds, dim=0)
            if labels is not None:
                new_labels  = torch.stack(new_labels, dim=0)

            if attention_mask is not None:
                new_attn_mask_pad_left = torch.full((attention_mask.shape[0], new_input_embeds.shape[1] - input_ids.shape[1]), True, dtype=attention_mask.dtype, device=attention_mask.device)
                attention_mask = torch.cat((new_attn_mask_pad_left, attention_mask), dim=1)
                assert attention_mask.shape == new_input_embeds.shape[:2]

        # 【修改点 4】: 将 loss_data 作为第 6 个元素输出
        return None, attention_mask, past_key_values, new_input_embeds, new_labels, loss_data