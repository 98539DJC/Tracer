# Adopted from: https://github.com/haotian-liu/LLaVA/blob/main/llava/train/llava_trainer.py

import os
import logging
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Sampler
import torch.nn.functional as F
from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    has_length,
    ALL_LAYERNORM_LAYERS,
    logger,
    TRAINER_STATE_NAME,
)

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_projector_state_maybe_zero_3(named_params):
    """Save the WHOLE mm_projector (temporal + spatial) regardless of requires_grad.

    Used by Stage1 (trainable_scope='spatial'): the temporal branch is frozen in
    training, so `get_peft_state_non_lora_maybe_zero_3(require_grad_only=True)`
    would drop it from the checkpoint and evaluation could not reload pre_norm.
    """
    to_return = {k: t for k, t in named_params if "mm_projector" in k and "lora_" not in k}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler']
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        keys_to_match = ['mm_projector']

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
        trainer.model.config.save_pretrained(output_dir)

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f'{current_folder}.bin'))
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def split_to_even_chunks(indices, lengths, num_chunks):
    """
    Split a list of indices into `chunks` chunks of roughly equal lengths.
    """

    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks

    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        # all samples are in the same modality
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)]
    lang_shuffle = [lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    megabatches = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]

    return [i for megabatch in megabatches for batch in megabatch for i in batch]


class LengthGroupedSampler(Sampler):
    r"""
    Sampler that samples indices in a way that groups together features of the dataset of roughly the same length while
    keeping a bit of randomness.
    """

    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        else:
            indices = get_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        return iter(indices)


# Scale factors that bring the three Tracer auxiliary objectives into the same
# range as the caption loss before they are weighted and summed, so that
# gamma_1 / gamma_2 / gamma_3 stay directly comparable with each other.
AUX_LOSS_SCALE = {
    "loss_cor": 10.0,    # semantic-consistency objective
    "loss_cyc": 150.0,   # cycle-consistency objective
    "loss_div": 10.0,    # trajectory-diversity objective
}


class VideoLLaMA2Trainer(Trainer):

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        if self.args.group_by_modality_length:
            lengths = self.train_dataset.modality_lengths
            return LengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
            )
        else:
            return super()._get_train_sampler()

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                # NTE/BCM 随机初始化，学习率比预训练的 s1/readout 高 10 倍（师兄确认）
                _GATE = ('.alpha', '.alpha_nte', '.pos_gain', '.sim_gain')
                nte_bcm_parameters = [n for n in projector_parameters
                                      if ".nte." in n or ".m1." in n or n.endswith(_GATE)]
                pretrained_projector = [n for n in projector_parameters if n not in nte_bcm_parameters]
                # Vim 单块空间分支方案 §8.1：非 LoRA 参数统一 1e-4（默认 ×1.0）。
                # 复现 HEAD(62ad82c) 的 B0 基线时用 NTE_BCM_LR_MULT=2.0 恢复原配方。
                nte_bcm_lr = self.args.mm_projector_lr * float(os.environ.get('NTE_BCM_LR_MULT', '1.0'))
                _req = [n for n, p in opt_model.named_parameters() if p.requires_grad]
                print(f'[CREATE_OPTIM] req_grad={len(_req)} decay={len(decay_parameters)} projector={len(projector_parameters)} nte_bcm={len(nte_bcm_parameters)}', flush=True)
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in pretrained_projector and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in pretrained_projector and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in nte_bcm_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": nte_bcm_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in nte_bcm_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": nte_bcm_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            fusion_lr = getattr(self.args, "nte_fusion_lr", None)
            if fusion_lr is not None:
                fusion = {
                    name: parameter for name, parameter in opt_model.named_parameters()
                    if ".mm_projector.fuse." in name and parameter.requires_grad
                }
                if not fusion:
                    raise ValueError("--nte_fusion_lr requires a trainable trajectory readout")
                fusion_ids = {id(parameter) for parameter in fusion.values()}
                for group in optimizer_grouped_parameters:
                    group["params"] = [p for p in group["params"] if id(p) not in fusion_ids]
                for decay in (True, False):
                    optimizer_grouped_parameters.append({
                        "params": [p for name, p in fusion.items() if (name in decay_parameters) == decay],
                        "weight_decay": self.args.weight_decay if decay else 0.0,
                        "lr": fusion_lr,
                    })

            if self.is_deepspeed_enabled:
                # Keep DeepSpeed's groups aligned with the scheduler's base rates.
                optimizer_grouped_parameters = [
                    group for group in optimizer_grouped_parameters if group["params"]
                ]

            for _i, _g in enumerate(optimizer_grouped_parameters):
                print(f'[CREATE_OPTIM] group {_i}: n={len(_g["params"])}', flush=True)

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes
                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)

            keys_to_match = ['mm_projector', 'vision_resampler']
            weight_to_save = get_mm_adapter_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)

            if self.args.local_rank == 0 or self.args.local_rank == -1:
                self.model.config.save_pretrained(output_dir)
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
            self._save_optimizer_and_scheduler(output_dir)
            self._save_rng_state(output_dir)
            self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))
            self.args.distributed_state.wait_for_everyone()
        else:
            if self.args.lora_enable:
                from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
                checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

                run_dir = self._get_output_dir(trial=trial)
                output_dir = os.path.join(run_dir, checkpoint_folder)

                state_dict = get_peft_state_maybe_zero_3(self.model.named_parameters(), self.args.lora_bias)
                if getattr(self.args, 'trainable_scope', 'default') in ('spatial', 'fusion', 'lora', 'st', 'nte_trajectory', 'nte_trajectory_s1'):
                    # lora 档（Stage2）冻结了整个 mm_projector；若走 require_grad_only，
                    # 中间 checkpoint 的 non_lora_trainables.bin 会为空 → 评中间 ckpt 时
                    # 时间/空间分支退化为随机初始化。必须整包保存（与 train.py 末次保存一致）。
                    non_lora_state_dict = get_mm_projector_state_maybe_zero_3(self.model.named_parameters())
                else:
                    non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters())
                if self.args.local_rank == 0 or self.args.local_rank == -1:
                    self.model.config.save_pretrained(output_dir)
                    torch.save(non_lora_state_dict, os.path.join(output_dir, 'non_lora_trainables.bin'))

                super(VideoLLaMA2Trainer, self)._save_checkpoint(model, trial, metrics)
            else:
                super(VideoLLaMA2Trainer, self)._save_checkpoint(model, trial, metrics)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            pass
        else:
            super(VideoLLaMA2Trainer, self)._save(output_dir, state_dict)

    def compute_loss(self, model, inputs, return_outputs=False):
        # 1. 执行前向传播
        outputs = model(**inputs)
        
        # 2. 获取 L_cap 
        task_loss = outputs.get("loss", None)
        if task_loss is None:
            # 兼容某些返回 tuple 的模型结构
            task_loss = outputs[0]

        # NOTE: 不用 micro-batch 缩放。B0 基线是 bs3×acc10 + wordweight_normalize=sum 原样训练，
        # 阶段 A/B 也统一 bs3；加缩放会把 caption 梯度相对 B0 放大 2 倍，偏离方案 §7
        # 「保持现有归约一致」。保持与 B0 完全相同的 caption 归约即可直接可比。

        # 3. 提取 Tracer 产生的轨迹中间数据
        loss_data = outputs.get("loss_data", None)
        
        extra_losses = {}
        total_loss = task_loss
        
        if loss_data is not None:
            x_fwd = loss_data.get('x_fwd')     # (B, N, T, D)
            pos_fwd = loss_data.get('pos_fwd') # (B, N, T, 2)
            c_fwd = loss_data.get('c_fwd')     # (B, N, T, 1)
            i_fwd = loss_data.get('i_fwd')     # (B, N, T, 1)
            pos_bwd = loss_data.get('pos_bwd') # (B, N, T, 2)
            
            B, N, T, D = x_fwd.shape

            # --- 1) Semantic Consistency Loss (L_cor) ---
            # 强化对象一致性：利用指示器阻断复位处的相似度计算
            x_t = x_fwd[:, :, :-1, :]   # (B, N, T-1, D)
            x_t_next = x_fwd[:, :, 1:, :] 
            cos_sim = F.cosine_similarity(x_t, x_t_next, dim=-1) # (B, N, T-1)
            
            i_t_next = i_fwd[:, :, 1:, 0] # 取出下一时刻的 Reset Indicator
            
            # 形状对齐后进行公式计算：sum 空间/时间维度，mean 批次维度以保持缩放比例
            loss_cor = ((1 - i_t_next) * 0.5 * (1 - cos_sim)).sum(dim=(1, 2)).mean()
            extra_losses["loss_cor"] = loss_cor

            
            # --- 2) Cycle-Consistency Loss (L_cyc) ---
            # 结合 Fidelity 分数 c_t 约束正反向运动轨迹的一致性
            c_fwd_squeeze = c_fwd.squeeze(-1) # (B, N, T)
            # 计算欧氏距离平方
            dist_cyc_sq = torch.norm(pos_fwd - pos_bwd, p=2, dim=-1)**2
            loss_cyc = (c_fwd_squeeze * dist_cyc_sq).sum(dim=(1, 2)).mean()
            extra_losses["loss_cyc"] = loss_cyc

            # --- 3) Trajectory Diversity Loss (L_div) ---
            # 排斥项：避免所有追踪点塌陷到同一个显著区域
            # delta_div 即论文 Eq.18 的 σ_div，像素尺度带宽
            delta_div = getattr(self.args,"delta_div", 1.0)
            loss_div_batch = torch.zeros(B, device=pos_fwd.device)
            
            # 避免 NxN 张量一次性展开导致 OOM，沿时间步计算
            for t in range(T):
                pos_t = pos_fwd[:, :, t, :] # (B, N, 2)
                c_t = c_fwd_squeeze[:, :, t]  # (B, N)
                
                # Pairwise 距离矩阵: (B, N, N)
                dist_sq = torch.cdist(pos_t, pos_t, p=2.0)**2
                
                # 构建对角线 mask 屏蔽自我排斥
                mask = torch.eye(N, device=pos_fwd.device).unsqueeze(0).expand(B, N, N).bool()
                
                c_i_c_j = c_t.unsqueeze(2) * c_t.unsqueeze(1) # (B, N, N)
                repulsion = c_i_c_j * torch.exp(-dist_sq / (2 * delta_div**2))
                
                # 将对角线清零
                repulsion = repulsion.masked_fill(mask, 0.0)
                
                # 累加每个样本在当前帧的排斥损失
                loss_div_batch += repulsion.sum(dim=(1, 2)) / N

            loss_div = loss_div_batch.mean()
            extra_losses["loss_div"] = loss_div

            # --- 4. 最终损失融合 ---
            gamma_1 = getattr(self.args, "gamma_1", 0.1)
            gamma_2 = getattr(self.args, "gamma_2", 0.7)
            gamma_3 = getattr(self.args, "gamma_3", 0.3)

            # Put the three auxiliary objectives on the same footing as the caption
            # loss before weighting them, so gamma_1 / gamma_2 / gamma_3 stay
            # directly comparable with each other.
            loss_cor = loss_cor / AUX_LOSS_SCALE["loss_cor"]
            loss_cyc = loss_cyc / AUX_LOSS_SCALE["loss_cyc"]
            loss_div = loss_div / AUX_LOSS_SCALE["loss_div"]

            # 方案 v2：A1-A5（冻结时间分支）只反传 caption；从头联合训练时
            # ST_AUX_LOSS=1，恢复 cor/cyc/div（与 B0/C-Joint 的原损失一致）。
            _add_aux = os.environ.get('ST_AUX_LOSS', '1') == '1'
            if _add_aux:
                total_loss = total_loss + (gamma_1 * loss_cor) + (gamma_2 * loss_cyc) + (gamma_3 * loss_div)

            # 低秩正则（默认权重 0；独立对照才开）
            _cfg = getattr(model, 'config', None)
            if _cfg is None:
                _cfg = getattr(getattr(self.model, 'module', self.model), 'config', None)
            _rank_w = float(getattr(_cfg, 'st_rank_weight', 0.0)) if _cfg is not None \
                else float(os.environ.get('ST_RANK_WEIGHT', '0'))
            _st_rank = loss_data.get('st_rank_loss') if isinstance(loss_data, dict) else None
            if _st_rank is not None and _rank_w > 0:
                total_loss = total_loss + _rank_w * _st_rank
            _log = {
                "loss_ce": task_loss.detach().item(),
                "loss_cor": loss_cor.detach().item(),
                "loss_cyc": loss_cyc.detach().item(),
                "loss_div": loss_div.detach().item(),
            }
            if isinstance(loss_data, dict) and loss_data.get('st_rank_loss') is not None:
                _log['st_rank_loss'] = float(loss_data['st_rank_loss'].detach())
            if isinstance(loss_data, dict) and loss_data.get('st_delta_ratio') is not None:
                _log['st_delta_ratio'] = float(loss_data['st_delta_ratio'].detach())
            for _k in ('alpha', 'alpha_nte', 'pos_gain', 'sim_gain'):
                _v = loss_data.get(_k)
                if _v is not None:
                    _log['proj_' + _k] = float(_v.reshape(-1)[0])
            if loss_data.get('i_fwd') is not None:
                _log['proj_reset_rate'] = float(loss_data['i_fwd'].float().mean())
            self.log(_log)
            _pa = float(loss_data['alpha'].reshape(-1)[0]) if loss_data.get('alpha') is not None else -1.0
            _pnt = float(loss_data['alpha_nte'].reshape(-1)[0]) if loss_data.get('alpha_nte') is not None else -1.0
            _ppg = float(loss_data['pos_gain'].reshape(-1)[0]) if loss_data.get('pos_gain') is not None else -1.0
            _psg = float(loss_data['sim_gain'].reshape(-1)[0]) if loss_data.get('sim_gain') is not None else -1.0
            _prr = float(loss_data['i_fwd'].float().mean()) if loss_data.get('i_fwd') is not None else -1.0
            print(f"[Tracer] loss_ce={task_loss.detach().item():.4f} loss_cor={loss_cor.detach().item():.4f} loss_cyc={loss_cyc.detach().item():.4f} loss_div={loss_div.detach().item():.4f} alpha={_pa:.4f} a_nte={_pnt:.4f} pg={_ppg:.3f} sg={_psg:.3f} rr={_prr:.3f}", flush=True)

        return (total_loss, outputs) if return_outputs else total_loss