#!/bin/bash
#SBATCH --job-name=gradprune
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=30:00:00
#SBATCH --output=logs/%j.out


module load 2025 NCCL/2.26.6-GCCcore-14.2.0-CUDA-12.8.0

source .venv/bin/activate

export HF_TOKEN=...
export MODELSCOPE_CACHE=/scratch-shared/$USER/ms
export HF_HOME=/scratch-shared/$USER/hf
export MASTER_PORT=29508
export WANDB_PROJECT=...
export WANDB_ENTITY=...

CACHE_DIR=/scratch-shared/$USER/hf

#MODEL=meta-llama/Llama-3.1-8B-Instruct
MODEL=/scratch-shared/$USER/gradprune/merged-pairwise # --merge_pairs", type=int, nargs="+", default=[18,19,20,21,22,23,24,25,26,27,28,29]
# Set gradient accumulation steps and logging steps to 1 if saving LoRA gradients
swift sft \
    --model $MODEL \
    --train_type lora \
    --model_type llama3_1 \
    --dataset alpaca_cleaned_dutch_train_chatml.jsonl \
    --use_hf 1 \
    --per_device_train_batch_size 4 \
    --learning_rate 1e-4 \
    --gradient_accumulation_steps 4 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --save_strategy steps \
    --save_steps 40 \
    --eval_strategy no \
    --logging_steps 5 \
    --torch_dtype bfloat16 \
    --save_total_limit 20 \
    --save_only_model True \
    --output_dir /scratch-shared/$USER/swift-sft/$SLURM_JOB_ID/lora/dutch-alpaca \
    --gradient_checkpointing true \
    --max_length 2048 \
    --load_from_cache_file True \
    --report_to wandb \
    --dataset_num_proc 48 \
    --lora_rank 8 \
    --target_modules all-linear \
    --lora_alpha 32 \
    --num_train_epochs 3



swift export \
    --model $MODEL \
    --model_type llama3_1 \
    --use_hf 1 \
    --adapter /scratch-shared/$USER/swift-sft/$SLURM_JOB_ID/lora/dutch-alpaca \
    --merge_lora true \
    --output_dir /scratch-shared/$USER/swift-sft/$SLURM_JOB_ID/model/dutch-alpaca \
    --torch_dtype bfloat16

