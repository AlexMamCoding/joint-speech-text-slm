#!/usr/bin/env bash

############################################
# SLURM + debugpy one-click debug launcher
# for VSCode attach
############################################

PARTITION=gpu3node
GPUS=1
CPUS=16
MEM=64G
PORT=5678
export PORT
SCRIPT=run_shell/run.sh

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
  bash $SCRIPT
"
