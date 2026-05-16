#!/bin/bash
# DiagGym world model training on 8x A800-80GB

export PYTHONPATH=/ThetaAI/wenna/survey/code/DiagGym:$PYTHONPATH

cd /ThetaAI/wenna/survey/code/DiagGym/DiagGym/train

/ThetaAI/wenna/envs/diaggym/bin/accelerate launch --config_file deepspeed_config_zero3.yaml training.py \
    --model_name_or_path /ThetaAI/wenna/survey/diaggym_repro/models/Qwen2.5-7B-Instruct \
    --train_root_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_train_data.json \
    --eval_root_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_test_data.json \
    --bf16 True \
    --optim adamw_torch \
    --output_dir /ThetaAI/wenna/survey/diaggym_repro/models/DiagGym-7B \
    --model_max_length 8192 \
    --num_train_epochs 15 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 32 \
    --save_strategy "no" \
    --save_total_limit 5 \
    --learning_rate 4e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --eval_strategy steps \
    --eval_steps 1000 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --report_to tensorboard \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --tf32 True \
    --dataloader_pin_memory True \
    $@
