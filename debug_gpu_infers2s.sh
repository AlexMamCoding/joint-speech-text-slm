#!/usr/bin/env bash

############################################
# SLURM + debugpy one-click debug launcher
# for VSCode attach
############################################

PARTITION=gpu3node
GPUS=2
CPUS=16
MEM=64G
PORT=5678
SCRIPT=examples/infer_s2s.py

echo "========== SLURM Debug Launcher =========="
echo "Partition : $PARTITION"
echo "GPUs      : $GPUS"
echo "CPUs      : $CPUS"
echo "Mem       : $MEM"
echo "Port      : $PORT"
echo "Script    : $SCRIPT"
echo "=========================================="

srun \
  -p $PARTITION \
  --gres=gpu:$GPUS \
  --cpus-per-task=$CPUS \
  --mem=$MEM \
  --pty bash -c "
    echo 'Running on host:' \$(hostname)
    echo 'Waiting for VSCode to attach...'
    python -m debugpy \
      --listen 0.0.0.0:$PORT \
      --wait-for-client \
      $SCRIPT
  "