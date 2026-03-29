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

import datasets  # HuggingFace datasets 用于加载/处理数据集
import sys  # 系统相关接口
import os  # 文件路径与目录操作
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 将项目根目录加入模块搜索路径
from funaudiochat.configs.infer_config import DEFAULT_S2M_PROMPT, AUDIO_TEMPLATE
from funaudiochat.configs.model_config import AUDIO_PAD_TOKEN, TOKEN_FPS, AUDIO_BOS_TOKEN  # 训练所需常量
import soundfile as sf  # 音频读写
import json  # JSON 编解码
from utils.cosyvoice_tokenizer import extract_speech_token, get_audio_tokenizer  # 语音 token 提取与 tokenizer 加载
import torch  # PyTorch，主要用于 GPU 设备计数
from multiprocess import set_start_method  # 多进程启动方式设置
import argparse  # 命令行参数解析

# 使用全局字典存储每个进程的模型和处理器
process_globals = {}  # 进程级缓存，避免重复加载模型/会话

def convert_format(example, rank, audio_dir, delay_token_nums=10):  # 单条样本的格式转换函数
    global process_globals  # 引用进程级全局缓存
    num_gpus = torch.cuda.device_count()  # 获取可用 GPU 数量（用于分配设备）
    
    # 每个进程只加载一次 ort_session
    if "ort_session" not in process_globals:  # 若当前进程尚未加载 tokenizer 会话
        onnx_path = "../pretrained_models/Fun-CosyVoice3-0.5B-2512/speech_tokenizer_v3.onnx"  # 语音 tokenizer 的 ONNX 路径
        # 根据 rank 分配到不同的 GPU，使用取模运算实现轮询分配
        num_gpus = torch.cuda.device_count()  # 再次读取 GPU 数量，保证最新
        device_id = rank % num_gpus  # 按进程 rank 取模分配 GPU
        print(f"Loading audio tokenizer for process rank {rank} on GPU {device_id}")  # 打印加载信息
        process_globals["ort_session"] = get_audio_tokenizer(onnx_path, device_id=device_id)  # 加载并缓存 tokenizer 会话
    
    ort_session = process_globals["ort_session"]  # 从缓存中取出 tokenizer 会话
    
    messages = [  # 构造多轮对话的消息模板
        {"role": "user", "content": AUDIO_TEMPLATE},  # 用户侧使用音频模板占位
        {"role": "assistant", "content": AUDIO_TEMPLATE}  # 助手侧使用音频模板占位
    ]

    # Save input audio to local
    input_audio_data = example['input_audio']  # 读取输入音频字段
    input_audio_path = f"{audio_dir}/{input_audio_data['path']}"  # 生成输入音频本地路径
    sf.write(input_audio_path, input_audio_data['array'], input_audio_data['sampling_rate'])  # 将输入音频写入本地文件

    # Save output audio to local
    output_audio_data = example['output_audio']  # 读取输出音频字段
    output_audio_path = f"{audio_dir}/{output_audio_data['path']}"  # 生成输出音频本地路径
    sf.write(output_audio_path, output_audio_data['array'], output_audio_data['sampling_rate'])  # 将输出音频写入本地文件

    assistant_tokens = extract_speech_token(ort_session, output_audio_path)  # 提取输出音频的语音 token 序列

    audios = [  # 构造输入/输出音频的结构化描述
        {
            "path": os.path.realpath(input_audio_path),  # 输入音频绝对路径
            "text": "",  # 输入音频不带文本
            "token": AUDIO_PAD_TOKEN * int(input_audio_data['array'].shape[0] / input_audio_data['sampling_rate'] * TOKEN_FPS),  # 按时长生成 PAD token
            "ref_path": "",  # 输入侧不提供参考路径
            "ref_text": example['speech_input'],  # 输入侧参考文本（原始语音对应文本）
        },
        {
            "path": "",  # 输出侧文本为主，不提供音频路径
            "text": example['output'],  # 输出文本内容
            "token": AUDIO_BOS_TOKEN * delay_token_nums + ''.join([f'[AU{token:04d}]' for token in assistant_tokens]),  # 延迟 token + 语音 token 序列
            "ref_path": os.path.realpath(output_audio_path),  # 输出侧参考音频路径
            "ref_text": "",  # 输出侧不提供参考文本
        }
    ]
    audios = [json.dumps(audio, ensure_ascii=False, sort_keys=True) for audio in audios]  # 序列化为 JSON 字符串列表

    return {"system": DEFAULT_S2M_PROMPT, "messages": messages, "audio": audios}  # 返回训练所需字段

def main():  # 脚本入口
    parser = argparse.ArgumentParser(description="Process audio dataset for training")  # 初始化参数解析器
    parser.add_argument("--debug", action="store_true", help="Debug mode, only process limited samples")  # 是否开启调试模式
    parser.add_argument("--datapath", type=str, default="datasets/spoken-alpaca-gpt4", help="Path to dataset")  # 数据集路径
    parser.add_argument("--num_workers", type=int, default=None, help="Number of workers (default: torch.cuda.device_count() * 4)")  # 并行进程数
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of samples to process in debug mode")  # 调试模式样本数
    parser.add_argument("--delay_token_nums", type=int, default=10, help="Number of delay tokens")  # 延迟 token 数
    args = parser.parse_args()  # 解析命令行参数
    
    set_start_method("spawn")  # 设定多进程启动方式为 spawn
    
    num_workers = args.num_workers if args.num_workers is not None else torch.cuda.device_count() * 4  # 确定并行进程数

    datapath = args.datapath  # 读取数据集路径参数
    audio_dir = os.path.join(datapath, "audio")  # 构造音频输出目录
    os.makedirs(audio_dir, exist_ok=True)  # 确保音频目录存在

    dataset = datasets.load_from_disk(datapath)  # 从磁盘加载数据集
    if args.debug:  # 如果开启调试模式
        dataset = dataset.select(range(args.num_samples))  # 仅选取前 N 条样本
        
    dataset = dataset.map(  # 并行转换数据格式
        convert_format,  # 映射函数
        with_rank=True,  # 传入进程 rank 以做设备分配
        remove_columns=dataset.column_names,  # 转换后移除原始列
        num_proc=num_workers,  # 并行进程数
        fn_kwargs={"audio_dir": audio_dir, "delay_token_nums": args.delay_token_nums},  # 传递额外参数
        desc="Converting format of dataset",  # 进度条描述
    )
    dataset = dataset.remove_columns([ dn for dn in dataset.column_names if dn not in ["system", "messages", "audio"]])  # 仅保留训练字段
    
    output_filename = "train.jsonl" if not args.debug else f"train_{args.num_samples//1000}k.jsonl"  # 生成输出文件名
    output_path = os.path.join(datapath, output_filename)  # 输出文件路径
    dataset.to_json(output_path, orient="records", lines=True)  # 写出为 JSONL
    print(f"Saved to: {output_path}")  # 打印保存路径
    
if __name__ == "__main__":  # 作为脚本直接运行时执行
    main()  # 调用主函数
