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

import os
import sys
from typing import Optional
import json
import librosa
import torch
import math

# Ensure repo root is on sys.path when running as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
from funaudiochat.register import register_funaudiochat
register_funaudiochat()

from funaudiochat.configs.infer_config import (
    DEFAULT_S2T_PROMPT,
    AUDIO_TEMPLATE,
    FUNCTION_CALLING_PROMPT,
)

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def infer_example(model_path, audio_path, instruction: Optional[str] = None):
    """
    推理示例函数（仅生成文本，不生成语音）
    
    Args:
        model_path: 模型路径
        audio_path: 输入音频路径
        instruction: 输入音频指令，可选
    """
    # 加载模型和处理器
    # 读取模型配置
    config = AutoConfig.from_pretrained(model_path)
    # 加载处理器（文本+音频）
    processor = AutoProcessor.from_pretrained(model_path)
    # 加载模型并映射到设备
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config, torch_dtype=torch.bfloat16, device_map="auto")

    # 生成参数
    # 只生成文本，关闭语音分支
    model.sp_gen_kwargs.update({
        'text_greedy': True, 
        'disable_speech': True,
    })

    # 构建audio样例
    # 读取音频并重采样到 16k
    audio = [librosa.load(audio_path, sr=16000)[0]]
    
    # 根据是否有指令，构建对话 prompt
    if instruction is None:
        conversation = [
            {"role": "system", "content": DEFAULT_S2T_PROMPT},
            {"role": "user", "content": AUDIO_TEMPLATE},
        ]
    else:
        conversation = [
            {"role": "system", "content": DEFAULT_S2T_PROMPT},
            {"role": "user", "content": AUDIO_TEMPLATE + "\n" + instruction},
        ]
    # 构建输入并生成文本                  
    # 渲染对话为模型输入文本
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    print(text)
    # 文本+音频打包成模型输入张量
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    # for k, v in inputs.items():
    #     if hasattr(v, "shape"):
    #         print(k, v.shape, v.dtype)

    # 把所有输入移动到模型设备
    inputs = inputs.to(model.device)
    print(f"inputs: {inputs}")
    # 取出 input_ids 观察形状
    input_id = inputs["input_ids"]
    print(f"input_id_shape: {input_id.shape}, input_id_dtype: {input_id.dtype}")
    # print(help(input_id.dtype))
    # 取单条样本的 input_ids
    input_id_0 = inputs["input_ids"][0]

    print(f"input_id_element_shape: {input_id_0.shape}, input_id_element_dtype: {input_id_0.dtype}")
    # 观察音频特征 mask
    feature_attention_mask = inputs["feature_attention_mask"]
    print(f"feature_attention_mask_shape: {feature_attention_mask.shape}")  
    # 观察音频是否存在 mask
    feature_exist_mask = inputs["feature_exist_mask"]
    print(f"feature_exist_mask_shape: {feature_exist_mask.shape}")
    # 调用 generate，只返回文本 token
    generate_ids, _ = model.generate(**inputs)
    # 切掉 prompt，只保留新生成 token
    generate_ids = generate_ids[:, inputs.input_ids.size(1):]
    # 解码生成文本
    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)

    print("generate_text: ", generate_text)


def infer_function_calling_example(model_path, audio_path):
    """
    Function Calling 推理示例函数（仅生成文本，不生成语音）

    Args:
        model_path: 模型路径
        audio_path: 输入音频路径
    """
    # 读取配置
    config = AutoConfig.from_pretrained(model_path)
    # 加载处理器
    processor = AutoProcessor.from_pretrained(model_path)
    # 加载模型并映射到设备
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config, torch_dtype=torch.bfloat16,
                                                  device_map=device)

    # 生成参数
    # 仅文本生成，关闭语音分支
    model.sp_gen_kwargs.update({
        'text_greedy': True,
        'disable_speech': True,
    })

    # 构建audio样例
    # 读取音频并重采样到 16k
    audio = [librosa.load(audio_path, sr=16000)[0]]

    example_tools = [
        {"type": "function",
         "function": {"name": "get_weather", "description": "查询天气",
                      "parameters": {"type": "object", "properties": {
                          "location": {"type": "string", "description": "地点", "default": "当前位置"},
                          "time": {"type": "string", "description": "时间", "default": "当前时间"}},"required": []}}},
        {"type": "function",
         "function": {"name": "check_battery", "description": "电量查询，例如：现在还剩多少电",
                      "parameters": {"type": "object", "properties": {}, "required": []}}}
    ]
    
    # 把工具定义转成 JSON 字符串并拼接
    example_tools_definition = "\n".join([json.dumps(tool_item, ensure_ascii=False) for tool_item in example_tools])
    # 替换系统 prompt 中的 tools 定义
    system_prompt = FUNCTION_CALLING_PROMPT.replace("{tools_definition}", example_tools_definition)
    # 构建对话 prompt
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": AUDIO_TEMPLATE},
    ]

    # 渲染文本 prompt
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    # 文本+音频打包成模型输入
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    # 仅生成文本 token
    generate_ids, _ = model.generate(**inputs)
    # 切掉 prompt
    generate_ids = generate_ids[:, inputs.input_ids.size(1):]
    # 解码文本
    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)

    print("generate_text: ", generate_text)


if __name__ == "__main__":
    model_path = "pretrained_models/Fun-Audio-Chat-8B"
    audio_path = "examples/ck7vv9ag.wav"
    infer_example(model_path, audio_path)
