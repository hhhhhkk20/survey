#!/bin/bash
# GRPO RL training for DiagAgent-7B
#
# GPU allocation on single 8×A800-80GB node:
#   GPUs 0,1  — DiagGym vllm server (port 8079)
#   GPUs 2,3  — Judge vllm server (port 8082, Qwen2.5-14B)
#   GPUs 4,5,6,7 — GRPO training
#
# Start servers BEFORE running this script (in separate tmux windows):
#
#   # DiagGym server (window: diaggym-server)
#   CUDA_VISIBLE_DEVICES=0,1 /ThetaAI/wenna/envs/diaggym/bin/python -m vllm.entrypoints.openai.api_server \
#     --model /ThetaAI/wenna/survey/diaggym_repro/models/DiagGym-7B \
#     --served-model-name DiagGym --port 8079 --tensor-parallel-size 2
#
#   # Judge server (window: judge-server)
#   CUDA_VISIBLE_DEVICES=2,3 /ThetaAI/wenna/envs/diaggym/bin/python -m vllm.entrypoints.openai.api_server \
#     --model /ThetaAI/lmj/models/Qwen2.5-14B-Instruct \
#     --served-model-name Judger --port 8082 --tensor-parallel-size 2
#
#   # Verify both servers are ready:
#   curl http://localhost:8079/v1/models
#   curl http://localhost:8082/v1/models

set -e
export PYTHONPATH=/ThetaAI/wenna/survey/code/DiagGym/DiagAgent/train/rl/verl:$PYTHONPATH
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

DATA_DIR=/ThetaAI/wenna/survey/diaggym_repro/data/rl
ACTOR_MODEL=/ThetaAI/wenna/survey/diaggym_repro/models/DiagAgent-7B-coldstart
OUTPUT_DIR=/ThetaAI/wenna/survey/diaggym_repro/models/DiagAgent-7B-grpo

mkdir -p $OUTPUT_DIR

CUDA_VISIBLE_DEVICES=4,5,6,7 /ThetaAI/wenna/envs/diaggym/bin/python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo data.train_files=$DATA_DIR/train.parquet data.val_files=$DATA_DIR/test.parquet data.train_batch_size=16 data.max_prompt_length=1024 data.max_response_length=2048 data.filter_overlong_prompts=True data.truncation=error actor_rollout_ref.model.path=$ACTOR_MODEL actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.gpu_memory_utilization=0.7 actor_rollout_ref.rollout.n=16 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.ref.fsdp_config.param_offload=True algorithm.use_kl_in_reward=False trainer.val_before_train=False trainer.critic_warmup=0 "trainer.logger=[console,tensorboard]" trainer.project_name=DiagAgent trainer.experiment_name=GRPO_7B_repro trainer.n_gpus_per_node=4 trainer.nnodes=1 trainer.save_freq=20 trainer.test_freq=20 trainer.total_epochs=15 trainer.default_local_dir=$OUTPUT_DIR 2>&1 | tee /ThetaAI/wenna/survey/diaggym_repro/logs/grpo_train.log
