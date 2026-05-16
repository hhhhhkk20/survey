#!/bin/bash
# Prepare parquet data for GRPO RL training
# Run after diagagent_data.json is ready
set -e
DATA_DIR=/ThetaAI/wenna/survey/diaggym_repro/data/rl
mkdir -p $DATA_DIR
PYTHONPATH=/ThetaAI/wenna/survey/code/DiagGym/DiagAgent/train/rl/verl:$PYTHONPATH /ThetaAI/wenna/envs/diaggym/bin/python /ThetaAI/wenna/survey/code/DiagGym/DiagAgent/train/rl/verl/examples/data_preprocess/diagnose.py --local_dir $DATA_DIR --diaggym_ref_data_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json --diagagent_train_data_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_data.json --diaagent_test_data_path /ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_data.json
echo "RL data saved to $DATA_DIR"
