#!/bin/bash  # 使用 bash 作为脚本解释器

# ============================================================================
# Training Script for Fun-Audio-Chat
# ============================================================================
# This script trains the FunAudioChat model using LLaMA-Factory with multimodal
# audio capabilities through the funaudiochat and training.plugin modules.
#
# Requirements:
#   - LLaMA-Factory installed (see third_party/LLaMA-Factory)
#   - funaudiochat/ and training/plugin/ modules available
#   - Training configuration file (training/configs/sft.yaml)
#   - Dataset info (training/data/dataset_info.json)
#
# Usage:
#   Single GPU:     bash training/run_shell/run.sh
#   Multi-GPU:      Adjust NNODES and NODE_RANK as needed
#   Multi-node:     Set MASTER_ADDR, NNODES, NODE_RANK on each node
# ============================================================================

set -e  # 出错即退出，避免继续执行导致更大影响

export AUDIO_PLACEHOLDER="<|audio_bos|><|AUDIO|><|audio_eos|>"  # 训练中用于占位的音频标记

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 获取脚本所在目录的绝对路径
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"  # 计算项目根目录路径

# ============================================================================
# Environment Variables
# ============================================================================

# SwanLab configuration (optional, for experiment tracking)
# export SWANLAB_API_KEY="your_api_key_here"
# export SWANLAB_PROJECT="Fun-Audio-Chat"

# Disable version check for faster startup
export DISABLE_VERSION_CHECK=1  # 关闭版本检查以加快启动

# Force torchrun for distributed training
export FORCE_TORCHRUN=1  # 强制使用 torchrun 进行分布式训练启动

# Multi-node training configuration
# Number of nodes (default: 1 for single-node training)
export NNODES="${NNODES:-1}"  # 节点数，默认单机

# Node rank (0-indexed, set by your job scheduler in multi-node setup)
export NODE_RANK="${NODE_RANK:-${RANK:-0}}"  # 当前节点 rank，默认 0

# Master address for multi-node training (required when NNODES > 1)
# export MASTER_ADDR="10.0.0.1"

# Add project root and plugin dir to Python path
# Plugin dir contains sitecustomize.py which auto-registers plugins
PLUGIN_DIR="${PROJECT_ROOT}/training/plugin"  # 插件目录路径
export PYTHONPATH="${PLUGIN_DIR}:${PROJECT_ROOT}:${PYTHONPATH}"  # 将插件与项目根加入 PYTHONPATH

# DDP timeout (increase for slow networks or large models)
export TIMEOUT=180000000  # DDP 超时时间（毫秒）

# ============================================================================
# Configuration
# ============================================================================

# Path to training configuration file
CONFIG_FILE="${CONFIG_FILE:-configs/sft.yaml}"  # 训练配置文件路径

# Log directory
LOG_DIR="${LOG_DIR:-logs}"  # 日志目录
mkdir -p "${LOG_DIR}"  # 确保日志目录存在

# Timestamp for log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # 生成时间戳用于日志命名

# Extract experiment name from config file
EXPERIMENT_NAME=$(basename "${CONFIG_FILE}" .yaml)  # 从配置文件名提取实验名

# Log file path
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}_${TIMESTAMP}_RANK${NODE_RANK}.log"  # 日志文件路径

# ============================================================================
# Pre-flight Checks
# ============================================================================

echo "========================================"  # 分隔线
echo "Fun-Audio-Chat Training Script"  # 脚本标题
echo "========================================"  # 分隔线
echo "Configuration:"  # 配置信息标题
echo "  - Config file: ${CONFIG_FILE}"  # 打印配置文件路径
echo "  - Number of nodes: ${NNODES}"  # 打印节点数
echo "  - Node rank: ${NODE_RANK}"  # 打印节点 rank
echo "  - Master address: ${MASTER_ADDR:-localhost}"  # 打印 master 地址
echo "  - Log file: ${LOG_FILE}"  # 打印日志路径
echo "========================================"  # 分隔线

# Check if config file exists
if [ ! -f "${CONFIG_FILE}" ]; then  # 校验配置文件是否存在
    echo "Error: Configuration file not found: ${CONFIG_FILE}"  # 输出错误信息
    echo "Please create a training configuration file or specify CONFIG_FILE environment variable."  # 给出修复提示
    exit 1  # 退出脚本
fi  # 结束文件存在性检查

# Check if LLaMA-Factory is available
if ! command -v llamafactory-cli &> /dev/null; then  # 检查 llamafactory-cli 是否可用
    echo "Error: llamafactory-cli not found in PATH"  # 输出错误信息
    echo "Please install LLaMA-Factory:"  # 给出安装提示
    echo "  cd third_party/LLaMA-Factory && pip install -e ."  # 安装命令
    exit 1  # 退出脚本
fi  # 结束命令可用性检查

echo "Starting training..."  # 打印开始信息
echo ""  # 空行分隔

# ============================================================================
# Training
# ============================================================================

# Resume training (optional)
# Uncomment and set these variables to resume from a checkpoint:
# export SWANLAB_RESUME=must
# export SWANLAB_RUN_ID="your_run_id_here"
# Or modify config file to include: resume_from_checkpoint: true

# Clean up any previous training processes (use with caution!)
# pkill -f python

# Start training with logging
echo "Starting training at $(date)"  # 打印开始时间
echo "Config: ${CONFIG_FILE}"  # 打印使用的配置文件
echo "Logs will be saved to: ${LOG_FILE}"  # 打印日志输出路径
echo ""  # 空行分隔

# Use llamafactory-cli with sitecustomize.py for auto-registration
# The sitecustomize.py in training/plugin/ (added to PYTHONPATH) ensures
# plugins are registered in every Python process (including torchrun workers)
# 无debug版本
# llamafactory-cli train "${CONFIG_FILE}" 2>&1 | tee "${LOG_FILE}"  # 启动训练并将日志输出到文件
#单卡调试
PORT="${PORT:-5678}"
export PORT
export FORCE_TORCHRUN=0
export NNODES=1
export NODE_RANK=0


python -Xfrozen_modules=off -m debugpy \
  --listen 0.0.0.0:$PORT \
  --wait-for-client \
  -m llamafactory.cli train "${CONFIG_FILE}"


# ============================================================================
# Post-training
# ============================================================================

TRAINING_EXIT_CODE=${PIPESTATUS[0]}  # 获取训练命令的真实退出码（而非 tee 的退出码）

if [ ${TRAINING_EXIT_CODE} -eq 0 ]; then  # 判断训练是否成功
    echo ""  # 空行分隔
    echo "========================================"  # 分隔线
    echo "Training completed successfully!"  # 成功提示
    echo "Logs saved to: ${LOG_FILE}"  # 打印日志位置
    echo "========================================"  # 分隔线
else
    echo ""  # 空行分隔
    echo "========================================"  # 分隔线
    echo "Training failed with exit code: ${TRAINING_EXIT_CODE}"  # 失败提示
    echo "Please check logs: ${LOG_FILE}"  # 提示查看日志
    echo "========================================"  # 分隔线
    exit ${TRAINING_EXIT_CODE}  # 以训练退出码结束
fi  # 结束训练结果分支
