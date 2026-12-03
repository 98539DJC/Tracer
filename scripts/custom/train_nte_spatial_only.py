from importlib import import_module
import math
from transformers import TrainerCallback

entry = import_module("videollama2.train")
BASE_LRS = [2.5e-6, 2.5e-5, 2.5e-5, 5e-5, 5e-5]
EARLY_STEPS = (0, 10, 25, 50, 75, 100)
STC = (".mm_projector.s1.", ".mm_projector.sampler.", ".mm_projector.s2.", ".mm_projector.readout.")
FUSE = ".mm_projector.fuse."

def trainable_component(name):
    if FUSE in name:
        return "fusion"
    if any(marker in name for marker in STC):
        return "STC"
    if ".lora_" in name:
        return "LoRA"
    return None

class EarlyCheckpoints(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != 0 or state.max_steps != 813:
            raise ValueError("Expected a fresh run and the original 813-step scheduling horizon")
        scheduler = kwargs["lr_scheduler"]
        while not hasattr(scheduler, "base_lrs") and hasattr(scheduler, "scheduler"):
            scheduler = scheduler.scheduler
        rates = list(scheduler.base_lrs)
        if rates != BASE_LRS:
            raise RuntimeError(f"Unexpected spatial-only scheduler groups: {rates}")
        if state.is_world_process_zero:
            print(f"[SPATIAL_ONLY] scheduler base_lrs={rates}", flush=True)
        self.trainer._save_checkpoint(self.trainer.model, trial=None)
        args.distributed_state.wait_for_everyone()
        if state.is_world_process_zero:
            print("[SPATIAL_ONLY] Saved the exact step-0 model", flush=True)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step in (1,) + EARLY_STEPS[1:]:
            rates = [group["lr"] for group in kwargs["optimizer"].param_groups]
            warmup = args.get_warmup_steps(state.max_steps)
            scale = (step / warmup if step < warmup else
                     0.5 * (1 + math.cos(math.pi * (step - warmup) / (state.max_steps - warmup))))
            expected = [r * scale for r in BASE_LRS]
            if len(rates) != len(expected) or any(not math.isclose(a, b, rel_tol=1e-7)
                                                 for a, b in zip(rates, expected, strict=True)):
                raise RuntimeError(f"Spatial-only LR mismatch at {step}: {rates}, expected {expected}")
            if state.is_world_process_zero:
                print(f"[SPATIAL_ONLY] step={step} lora_lr={rates[0]} stc_lr={rates[1:3]} fusion_lr={rates[3:]}", flush=True)
        control.should_save = step in EARLY_STEPS[1:]
        if step >= EARLY_STEPS[-1]:
            control.should_training_stop = True
        return control

class SpatialOnlyTrainer(entry.VideoLLaMA2Trainer):
    def __init__(self, **kwargs):
        model, args = kwargs["model"], kwargs["args"]
        if (model.config.mm_projector_type != "tracer_nte_center_dual"
                or not model.config.nte_spatial_only
                or model.get_model().mm_projector.fuse.mix_delta is not None
                or args.trainable_scope != "nte_trajectory"
                or not args.lora_init_path):
            raise ValueError("Expected the initialized center-tracked spatial-only model")
        active = {category:[] for category in ("fusion", "STC", "LoRA")}
        for name, p in model.named_parameters():
            if p.requires_grad:
                category = trainable_component(name)
                if category is None:
                    raise ValueError(f"Unexpected trainable parameter {name}")
                active[category].append(p)
        if any(not p for p in active.values()):
            raise ValueError(f"Missing a trainable module: {[name for name, params in active.items() if not params]}")
        if args.local_rank in (0,-1):
            counts = {name: sum(p.numel() for p in params) for name, params in active.items()}
            print("[SPATIAL_ONLY] Trainable parameters", counts, flush=True)
        super().__init__(**kwargs)
        self.add_callback(EarlyCheckpoints(self))

if __name__ == "__main__":
    entry.VideoLLaMA2Trainer = SpatialOnlyTrainer
    entry.train("flash_attention_2")
