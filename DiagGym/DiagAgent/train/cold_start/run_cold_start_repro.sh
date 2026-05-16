#!/bin/bash
set -e
export PYTHONPATH=/ThetaAI/wenna/survey/code/DiagGym:$PYTHONPATH
cd /ThetaAI/wenna/survey/code/DiagGym/DiagAgent/train/cold_start

/ThetaAI/wenna/envs/diaggym/bin/accelerate launch --config_file deepspeed_config_zero2.yaml training.py --model_name_or_path /ThetaAI/wenna/survey/diaggym_repro/models/Qwen2.5-7B-Instruct --train_root_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_trajectories.json --system_prompt_path diagnose.txt --bf16 True --optim adamw_torch --output_dir /ThetaAI/wenna/survey/diaggym_repro/models/DiagAgent-7B-coldstart --num_train_epochs 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --save_strategy "epoch" --save_total_limit 1 --learning_rate 1e-5 --weight_decay 0.0 --warmup_ratio 0.03 --lr_scheduler_type "cosine" --logging_steps 1 --report_to "tensorboard" --gradient_checkpointing True --model_max_length 8192
