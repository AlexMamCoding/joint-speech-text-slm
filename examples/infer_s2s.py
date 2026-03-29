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
import json
import librosa
import torch
import math
import os
import uuid
import torchaudio

# Ensure repo root is on sys.path when running as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
from funaudiochat.register import register_funaudiochat
register_funaudiochat()

from utils.cosyvoice_detokenizer import get_audio_detokenizer, token2wav
from funaudiochat.configs.infer_config import (
    DEFAULT_S2M_GEN_KWARGS,
    DEFAULT_SP_GEN_KWARGS,
    DEFAULT_S2M_PROMPT,
    SPOKEN_S2M_PROMPT,
    AUDIO_TEMPLATE,
)

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def infer_example(model_path, audio_path):
    """
    推理示例函数
    
    Args:
        model_path: 模型路径
        audio_path: 输入音频路径
    """
    # 加载模型和处理器
    # 读取模型配置（包含模型结构、token id、生成参数默认值等）
    config = AutoConfig.from_pretrained(model_path)
    # 加载处理器（包含 tokenizer、speech_tokenizer、feature_extractor 等）
    processor = AutoProcessor.from_pretrained(model_path)
    # 加载模型权重并映射到设备
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config, torch_dtype=torch.bfloat16, device_map=device)

    # 生成参数
    # 复制语音生成相关默认参数
    sp_gen_kwargs = DEFAULT_SP_GEN_KWARGS.copy()
    # 文本解码使用贪心，保证稳定输出
    sp_gen_kwargs['text_greedy'] = True
    # 复制通用生成参数
    gen_kwargs = DEFAULT_S2M_GEN_KWARGS.copy()
    # 限制最大生成长度，避免无限生成
    gen_kwargs['max_new_tokens'] = 2048
    # 写回模型内部的语音生成配置
    model.sp_gen_kwargs.update(sp_gen_kwargs)

    # 构建audio样例
    # 读取音频并重采样到 16k，只取波形数组
    audio = [librosa.load(audio_path, sr=16000)[0]]
    
    # 构建对话上下文：系统提示 + 用户音频占位
    conversation = [
        {"role": "system", "content": SPOKEN_S2M_PROMPT},
        {"role": "user", "content": AUDIO_TEMPLATE},
    ]

    # 把多轮对话渲染为模型输入文本（包含 role 标记）
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    # 把文本与音频打包成模型输入张量，并搬到模型设备
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    # 调用模型生成，返回文本 token 和语音 token
    generate_ids, audio_ids = model.generate(**inputs, **gen_kwargs)
    # 切掉 prompt 部分，只保留新生成 token
    generate_ids = generate_ids[:, inputs.input_ids.size(1):]
    
    # 解码文本 token 为可读文本
    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)
    # 解码语音 token 为可读 token 串（调试用途）
    generate_audio = processor.speech_tokenizer.decode(audio_ids[0])

    print("generate_text: ", generate_text)
    print("generate_audio_token: ", generate_audio)
    
    # 过滤到 CosyVoice 可识别的 token 范围
    token_for_cosyvoice = list(filter(lambda x: 0 <= x < 6561, audio_ids[0].tolist()))

    # 加载CosyVoice detokenizer用于将token转换为wav
    print("Loading CosyVoice detokenizer...")
    # 载入语音反 tokenizer（token -> wav）
    cosyvoice_model = get_audio_detokenizer()
    
    # (使用默认的中文女声，你可以根据需要修改）
    print("Converting audio tokens to wav...")
    # 把语音 token 转成波形
    speech = token2wav(cosyvoice_model, token_for_cosyvoice, embedding=None, token_hop_len=25 * 30, pre_lookahead_len=3)
    
    # 保存wav文件
    # 生成随机文件名，避免覆盖
    output_uuid = str(uuid.uuid4())
    # 确保输出目录存在
    os.makedirs('saves', exist_ok=True)
    # 组装输出路径
    output_path = f'saves/output_audio_{output_uuid}.wav'
    # 写入 wav 文件
    torchaudio.save(output_path, speech.cpu(), cosyvoice_model.sample_rate)
    print(f"Audio saved to: {output_path}")
#定义“多轮语音对话推理”函数。输入是模型路径和多条音频路径列表。
def infer_multiturn_example(model_path, audio_paths):
    """
    多轮对话推理示例函数，这里我们采用assistant生成的text作为下一轮的输入
    
    Args:
        model_path: 模型路径
        audio_paths: 输入音频路径列表
    """
    # 加载模型和处理器
    # 读取模型配置
    config = AutoConfig.from_pretrained(model_path)
    # 加载处理器（文本+音频联合）
    processor = AutoProcessor.from_pretrained(model_path)
    # 加载模型权重，并自动映射设备
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, config=config, torch_dtype=torch.bfloat16, device_map="auto")

    # 加载CosyVoice detokenizer用于将token转换为wav
    print("Loading CosyVoice detokenizer...")
    #加载 CosyVoice 反tokenizer模型，用于把 audio_ids 还原成波形。
    cosyvoice_model = get_audio_detokenizer()

    # 生成参数
    # 复制语音生成默认参数
    sp_gen_kwargs = DEFAULT_SP_GEN_KWARGS.copy()
    #文本解码采用贪心策略（更稳定，可复现）。
    sp_gen_kwargs['text_greedy'] = True
    #复制通用生成参数模板。
    gen_kwargs = DEFAULT_S2M_GEN_KWARGS.copy()
    #设置本次最大生成长度。
    gen_kwargs['max_new_tokens'] = 2048
    #把语音生成相关参数写入模型内部配置。
    model.sp_gen_kwargs.update(sp_gen_kwargs)
    #初始化对话历史，只有 system 提示词（设定“说话风格/任务约束”）。
    conversation = [
        {"role": "system", "content": SPOKEN_S2M_PROMPT},
    ]
    #初始化音频缓存列表。后续每轮用户音频会累计进这个列表。
    audio = []
    #遍历所有输入音频路径，按顺序模拟多轮。
    for index, audio_path in enumerate(audio_paths):
        # ignore assistant ground truth audio
        #代码假设 audio_paths 里奇数位是“assistant ground truth audio”，推理时跳过，只用偶数位用户音频。
        if index % 2 == 1:
            continue
        #读取当前用户音频并重采样到16k，只取波形数组，追加到 audio 列表。
        audio.append(librosa.load(audio_path, sr=16000)[0])
        #在文本对话里新增一条用户消息，占位内容是音频模板（不是转写文本）。
        conversation.append({"role": "user", "content": AUDIO_TEMPLATE})
        #把当前 conversation 渲染成模型最终输入文本串（含角色标记和生成提示）
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        #把“当前完整对话文本 + 累积音频列表”打包成模型输入张量并搬到模型设备。
        #input_ids 就是 文本侧 prompt 的 token 序列（包含对话模板、角色标记、以及 <audio> 占位符被展开后的文本）。它来自 processor(...).tokenizer(text, ...) 的输出。

        # speech_ids 和 input_features 都来自 音频侧，但来源不同：

        # speech_ids
        # 含义：离散的“语音 token 序列”。
        # 来源：self.speech_tokenizer(speech, ...) 的 input_ids，被重命名为 speech_ids。
        # speech 来自：
        # wav_list：用 25Hz 帧率估算后生成的 audio_pad_token 重复串。
        # json_list：直接取 JSON 里 token 字段。
        # input_features
        # 含义：连续的音频特征（通常是 mel spectrogram 之类）。
        # 来源：self.feature_extractor(audio_wavs, ...) 的输出。
        # audio_wavs 来自：
        # wav_list：直接传入的波形（必要时已重采样）。
        # json_list：通过 _regularize_audios(audio_path, ...) 从文件路径读入波形。
        inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
        #模型同时生成两路输出：
        # generate_ids：文本token
        # audio_ids：语音离散token（assistant speech）
        generate_ids, audio_ids = model.generate(**inputs, **gen_kwargs)
        # 切掉 prompt，只保留新增文本 token
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]
        # 解码生成文本
        generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)
        #把语音token序列解码为可读token字符串（调试用途，不是wav）。
        generate_audio = processor.speech_tokenizer.decode(audio_ids[0])
        
        print("generate_text: ", generate_text)
        print("generate_audio_token: ", generate_audio)
        #过滤 audio_ids，只保留 CosyVoice 可识别词表范围内的token。
        token_for_cosyvoice = list(filter(lambda x: 0 <= x < 6561, audio_ids[0].tolist()))

        # 使用默认的中文女声，你可以根据需要修改
        print("Converting audio tokens to wav...")
        # 把语音 token 转为波形
        speech = token2wav(cosyvoice_model, token_for_cosyvoice, embedding=None, token_hop_len=25 * 30, pre_lookahead_len=3)
        
        # 保存wav文件,生成唯一文件名，防止多轮覆盖。
        output_uuid = str(uuid.uuid4())
        os.makedirs('saves', exist_ok=True)
        output_path = f'saves/multi_turn_s2s/output_audio_{output_uuid}.wav'
        
        # 写出 wav 文件
        torchaudio.save(output_path, speech.cpu(), cosyvoice_model.sample_rate)
        print(f"Audio saved to: {output_path}")
        #把本轮生成语音保存成 wav 文件。
        # add assistant response to conversation
        #把本轮 assistant 文本回复追加进对话历史，供下一轮上下文使用（这就是“多轮”核心）。
        conversation.append({"role": "assistant", "content": generate_text})

if __name__ == "__main__":
    model_path = "pretrained_models/Fun-Audio-Chat-8B"
    # 单轮模式
    # audio_path = "examples/ck7vv9ag.wav"
    # infer_example(model_path, audio_path)
    audio_paths = ["examples/s2s/01.wav","examples/s2s/02.wav","examples/s2s/03.wav",]
    infer_multiturn_example(model_path, audio_paths)
