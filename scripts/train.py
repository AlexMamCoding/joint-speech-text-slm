#!/usr/bin/env python
# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training entrypoint for Fun-Audio-Chat.

This script wraps LLaMA-Factory training with the required plugin registration
and offers a single place to launch single-GPU, DDP, or LoRA training.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "training" / "configs" / "sft.yaml"
DEFAULT_LOG_DIR = REPO_ROOT / "logs"
DEFAULT_WORKDIR = REPO_ROOT / "training"


def _repo_root() -> Path:
    # 项目根目录
    return REPO_ROOT


def _timestamp() -> str:
    # 生成用于日志文件名的时间戳
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _build_env(args: argparse.Namespace) -> dict:
    # 构建训练所需的环境变量集合
    env = os.environ.copy()
    project_root = _repo_root()
    plugin_dir = project_root / "training" / "plugin"

    # 确保训练插件可被 LLaMA-Factory 自动发现
    env["PYTHONPATH"] = f"{plugin_dir}:{project_root}:{env.get('PYTHONPATH', '')}"

    # 训练默认环境变量
    env.setdefault("DISABLE_VERSION_CHECK", "1")
    env.setdefault("AUDIO_PLACEHOLDER", "<|audio_bos|><|AUDIO|><|audio_eos|>")

    # 默认强制使用 torchrun 启动分布式训练
    if not args.no_force_torchrun:
        env["FORCE_TORCHRUN"] = "1"

    # 分布式训练节点数/节点 rank/主节点信息
    if args.nnodes is not None:
        env["NNODES"] = str(args.nnodes)
    else:
        env.setdefault("NNODES", "1")

    if args.node_rank is not None:
        env["NODE_RANK"] = str(args.node_rank)
    else:
        env.setdefault("NODE_RANK", env.get("RANK", "0"))
    if args.master_addr:
        env["MASTER_ADDR"] = args.master_addr
    if args.master_port:
        env["MASTER_PORT"] = str(args.master_port)
    # DDP 超时（毫秒）
    if args.timeout is not None:
        env["TIMEOUT"] = str(args.timeout)
    else:
        env.setdefault("TIMEOUT", "180000000")

    # SwanLab 断点续跑
    if args.resume:
        env["SWANLAB_RESUME"] = "must"
        if args.swanlab_run_id:
            env["SWANLAB_RUN_ID"] = args.swanlab_run_id

    if args.extra_env:
        # 追加自定义环境变量
        for item in args.extra_env:
            if "=" not in item:
                raise ValueError(f"Invalid --extra-env '{item}', must be KEY=VALUE")
            key, value = item.split("=", 1)
            env[key] = value

    return env


def _detect_llamafactory_cmd(require_cli: bool = True) -> list[str]:
    # 优先使用已安装的 llamafactory-cli，否则回退到模块方式
    if shutil.which("llamafactory-cli"):
        return ["llamafactory-cli", "train"]
    if require_cli:
        raise FileNotFoundError(
            "llamafactory-cli not found in PATH. "
            "Please install LLaMA-Factory: cd third_party/LLaMA-Factory && pip install -e ."
        )
    return [sys.executable, "-m", "llamafactory.cli", "train"]


def _tee_process(cmd: list[str], env: dict, log_file: Path, cwd: Path) -> int:
    # 子进程输出同时写入控制台与日志文件
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
        return proc.wait()


def build_argparser() -> argparse.ArgumentParser:
    # 命令行参数定义
    parser = argparse.ArgumentParser(description="Fun-Audio-Chat training entrypoint")
    parser.add_argument(
        "--config",
        default=os.environ.get("TRAIN_CONFIG", str(DEFAULT_CONFIG)),
        help="Path to LLaMA-Factory training config (yaml)",
    )
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("TRAIN_LOG_DIR", str(DEFAULT_LOG_DIR)),
        help="Log directory",
    )
    parser.add_argument("--experiment", default=None, help="Optional experiment name override")

    parser.add_argument("--no-force-torchrun", action="store_true", help="Disable torchrun launcher")
    parser.add_argument("--nnodes", type=int, default=None, help="Number of nodes for DDP")
    parser.add_argument("--node-rank", type=int, default=None, help="Node rank for multi-node DDP")
    parser.add_argument("--master-addr", default=None, help="Master address for multi-node DDP")
    parser.add_argument("--master-port", type=int, default=None, help="Master port for DDP")
    parser.add_argument("--timeout", type=int, default=None, help="DDP timeout in ms")

    parser.add_argument("--resume", action="store_true", help="Resume training (SwanLab) if enabled")
    parser.add_argument("--swanlab-run-id", default=None, help="SwanLab run id to resume")

    parser.add_argument(
        "--debugpy",
        action="store_true",
        help="Enable debugpy and wait for client before training",
    )
    parser.add_argument("--debugpy-port", type=int, default=5678, help="debugpy port")

    parser.add_argument(
        "--extra-env",
        action="append",
        default=None,
        help="Extra env var KEY=VALUE (repeatable)",
    )
    parser.add_argument(
        "--workdir",
        default=os.environ.get("TRAIN_WORKDIR", str(DEFAULT_WORKDIR)),
        help="Working directory for training (affects relative paths in yaml)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print command without running")
    return parser


def main() -> int:
    args = build_argparser().parse_args()

    # 校验配置文件
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # 日志目录与日志文件命名
    log_dir = Path(args.log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    exp_name = args.experiment or config_path.stem
    node_rank = args.node_rank if args.node_rank is not None else int(os.environ.get("NODE_RANK", "0"))
    log_file = log_dir / f"{exp_name}_{_timestamp()}_RANK{node_rank}.log"

    # 构建环境变量与基础命令
    env = _build_env(args)
    base_cmd = _detect_llamafactory_cmd()

    # 训练工作目录（影响 yaml 内相对路径）
    workdir = Path(args.workdir).expanduser().resolve()
    if not workdir.exists():
        raise FileNotFoundError(f"Workdir not found: {workdir}")

    if args.debugpy:
        # 调试模式：匹配 run_shell/run.sh 的启动行为
        env["FORCE_TORCHRUN"] = "0"
        env["NNODES"] = "1"
        env["NODE_RANK"] = "0"
        base_cmd = _detect_llamafactory_cmd(require_cli=False)
        cmd = [
            sys.executable,
            "-Xfrozen_modules=off",
            "-m",
            "debugpy",
            "--listen",
            f"0.0.0.0:{args.debugpy_port}",
            "--wait-for-client",
        ] + base_cmd + [str(config_path)]
    else:
        # 正常训练：直接传入配置文件
        cmd = base_cmd + [str(config_path)]

    print("==============================")
    print("Fun-Audio-Chat Training")
    print("==============================")
    print(f"Config: {config_path}")
    print(f"Log: {log_file}")
    print(f"Workdir: {workdir}")
    if not args.no_force_torchrun:
        print("Launcher: torchrun (forced)")
    print("Command:")
    print(" ".join(cmd))
    print("==============================")

    if args.dry_run:
        # 仅打印命令，不实际启动训练
        return 0

    # 启动训练，并将输出写入日志
    return _tee_process(cmd, env, log_file, workdir)


if __name__ == "__main__":
    raise SystemExit(main())
