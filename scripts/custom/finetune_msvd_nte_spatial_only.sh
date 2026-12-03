#!/usr/bin/env bash
# Run from a Tracer environment with VideoLLaMA2.1-7B-16F and the MSVD feature caches.
# Usage: STAGE1_CHECKPOINT=/path/to/checkpoint-300 bash scripts/custom/finetune_msvd_nte_spatial_only.sh RUN_NAME
set -euo pipefail
cd "$(dirname "$0")/../.."

run="${1:?Pass a new run name}"
stage1="${STAGE1_CHECKPOINT:?Set STAGE1_CHECKPOINT to the center-trajectory stage-1 checkpoint}"
projector="$stage1/non_lora_trainables.bin"
adapter="$stage1/adapter_model.safetensors"
py="${PY:-python}"
train_data="datasets/train.json"
train_features="datasets/MSVD_sft/siglip_feat32"
eval_features="datasets/MSVD_sft/siglip_feat16"
checkpoint_dir="output/MSVD/checkpoints/$run"
export EVAL_OUT_DIR="output/MSVD/$run"

for entry in "$projector" "$adapter" "$train_data" "$train_features" "$eval_features"; do
    if [ ! -e "$entry" ]; then
        echo "Required input missing: $entry" >&2
        exit 1
    fi
done
if [ -e "$checkpoint_dir" ] || [ -e "$EVAL_OUT_DIR" ]; then
    echo "Choose an unused run name: $run" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export EVAL_GPUS="$CUDA_VISIBLE_DEVICES"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#gpus[@]}" -ne 2 ]; then
    echo "This experiment uses two GPUs and an effective batch of 60." >&2
    exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 ST_AUX_LOSS=0
mkdir -p "$EVAL_OUT_DIR/logs"
if command -v g++ >/dev/null; then
    export NTE_REGION_ORDER_LIB="$PWD/$EVAL_OUT_DIR/logs/nte_region_order.so"
    g++ -O3 -std=c++17 -shared -fPIC videollama2/model/nte_region_order.cpp -o "$NTE_REGION_ORDER_LIB"
fi

"$py" -u -m torch.distributed.run --standalone --nproc_per_node 2 scripts/custom/train_nte_spatial_only.py \
    --model_type videollama2_qwen2 --model_path DAMO-NLP-SG/VideoLLaMA2.1-7B-16F \
    --lora_enable True --lora_r 128 --lora_alpha 256 --bits 4 --deepspeed scripts/zero2.json \
    --vision_tower precomputed --use_precomputed_features True --video_feature_folder "$train_features" \
    --mm_projector_type tracer_nte_center_dual --trainable_scope nte_trajectory --nte_spatial_only True \
    --nte_region_threshold 0.50 --nte_cosine_temperature 0.30 \
    --pretrain_mm_mlp_adapter "$projector" --lora_init_path "$adapter" \
    --data_path "$train_data" --data_folder datasets/ --num_frames 16 \
    --mm_vision_select_layer -2 --image_aspect_ratio pad \
    --bf16 True --tf32 True --fp16 False --output_dir "$checkpoint_dir" \
    --num_train_epochs 1 --per_device_train_batch_size 10 --per_device_eval_batch_size 10 \
    --gradient_accumulation_steps 3 --gradient_checkpointing True \
    --save_strategy steps --save_steps 10 --save_total_limit 99 \
    --learning_rate 2.5e-6 --mm_projector_lr 2.5e-5 --nte_fusion_lr 5e-5 \
    --weight_decay 0. --warmup_ratio 0.03 --lr_scheduler_type cosine \
    --logging_steps 1 --logging_first_step True --log_level info --model_max_length 4096 \
    --seed 42 --dataloader_num_workers 16 --dataloader_pin_memory True \
    --use_wordweight_loss True --wordweight_normalize sum \
    --gamma_1 0.1 --gamma_2 0.7 --gamma_3 0.3 --report_to tensorboard --run_name "$run" \
    2>&1 | tee "$EVAL_OUT_DIR/logs/training.log"

export PY="$py" EVAL_SPLIT=test USE_FEATURE_CACHE=1
export EVAL_FEATURE_DIR="$eval_features" EVAL_NUM_CANDIDATES=1 EVAL_NUM_BEAMS=1 EVAL_TEMPERATURE=0.0
export EVAL_INSTRUCT='Use only one short sentence to describe the video.'
for step in 0 10 25 50 75 100; do
    EVAL_MODEL_DIR="$PWD/$checkpoint_dir/checkpoint-$step" EVAL_SPATIAL_PATH_STATS="$((step == 0))" \
        bash eval_msvd.sh "$run" "$step" 2
done
"$py" scripts/custom/summarize_nte_spatial_only.py "$EVAL_OUT_DIR" "$run"
