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
"""Inference entrypoint for Fun-Audio-Chat.

This file is a direct merge of:
- examples/infer_s2s.py
- examples/infer_s2t.py

Default behavior: S2S single-turn (same as examples/infer_s2s.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

import librosa
import torch
import torchaudio

# Ensure repo root is on sys.path when running as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Provide export-like defaults for local models.
DEFAULT_MODEL_DIR = REPO_ROOT / "pretrained_models" / "Fun-Audio-Chat-8B"
DEFAULT_COSYVOICE_DIR = REPO_ROOT / "pretrained_models" / "Fun-CosyVoice3-0.5B-2512"
os.environ.setdefault("MODEL_DIR", str(DEFAULT_MODEL_DIR))
os.environ.setdefault("COSYVOICE_MODEL_DIR", str(DEFAULT_COSYVOICE_DIR))

from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
from register import register_funaudiochat

from utils.constant import (
    DEFAULT_S2M_GEN_KWARGS,
    DEFAULT_SP_GEN_KWARGS,
    DEFAULT_S2M_PROMPT,
    DEFAULT_S2T_PROMPT,
    FUNCTION_CALLING_PROMPT,
    SPOKEN_S2M_PROMPT,
    AUDIO_TEMPLATE,
)
from utils.cosyvoice_detokenizer import get_audio_detokenizer, token2wav

register_funaudiochat()

device = "cuda:0" if torch.cuda.is_available() else "cpu"


def _load_model(model_path: str):
    config = AutoConfig.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    return model, processor


def _load_audio(audio_path: str):
    return [librosa.load(audio_path, sr=16000)[0]]


def infer_s2t_example(model_path: str, audio_path: str, instruction: Optional[str] = None):
    """
    推理示例函数（仅生成文本，不生成语音）
    """
    model, processor = _load_model(model_path)

    model.sp_gen_kwargs.update({
        "text_greedy": True,
        "disable_speech": True,
    })

    audio = _load_audio(audio_path)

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

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    generate_ids, _ = model.generate(**inputs)
    generate_ids = generate_ids[:, inputs.input_ids.size(1) :]
    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)

    print("generate_text: ", generate_text)


def infer_s2t_function_calling_example(model_path: str, audio_path: str):
    """
    Function Calling 推理示例函数（仅生成文本，不生成语音）
    """
    model, processor = _load_model(model_path)

    model.sp_gen_kwargs.update({
        "text_greedy": True,
        "disable_speech": True,
    })

    audio = _load_audio(audio_path)

    example_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询天气",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "地点", "default": "当前位置"},
                        "time": {"type": "string", "description": "时间", "default": "当前时间"},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_battery",
                "description": "电量查询，例如：现在还剩多少电",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
    ]

    example_tools_definition = "\n".join([json.dumps(tool_item, ensure_ascii=False) for tool_item in example_tools])
    system_prompt = FUNCTION_CALLING_PROMPT.replace("{tools_definition}", example_tools_definition)

    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": AUDIO_TEMPLATE},
    ]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    generate_ids, _ = model.generate(**inputs)
    generate_ids = generate_ids[:, inputs.input_ids.size(1) :]
    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)

    print("generate_text: ", generate_text)


def infer_s2s_single_example(model_path: str, audio_path: str, spoken: bool = True):
    """
    单轮 S2S 推理示例函数（文本+语音）
    """
    model, processor = _load_model(model_path)

    sp_gen_kwargs = DEFAULT_SP_GEN_KWARGS.copy()
    sp_gen_kwargs["text_greedy"] = True
    gen_kwargs = DEFAULT_S2M_GEN_KWARGS.copy()
    gen_kwargs["max_new_tokens"] = 2048
    model.sp_gen_kwargs.update(sp_gen_kwargs)

    audio = _load_audio(audio_path)

    prompt = SPOKEN_S2M_PROMPT if spoken else DEFAULT_S2M_PROMPT
    conversation = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": AUDIO_TEMPLATE},
    ]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
    generate_ids, audio_ids = model.generate(**inputs, **gen_kwargs)
    generate_ids = generate_ids[:, inputs.input_ids.size(1) :]

    generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)
    generate_audio = processor.speech_tokenizer.decode(audio_ids[0])

    print("generate_text: ", generate_text)
    print("generate_audio_token: ", generate_audio)

    token_for_cosyvoice = list(filter(lambda x: 0 <= x < 6561, audio_ids[0].tolist()))

    print("Loading CosyVoice detokenizer...")
    cosyvoice_model = get_audio_detokenizer()

    print("Converting audio tokens to wav...")
    speech = token2wav(cosyvoice_model, token_for_cosyvoice, embedding=None, token_hop_len=25 * 30, pre_lookahead_len=3)

    output_uuid = str(uuid.uuid4())
    os.makedirs("saves", exist_ok=True)
    output_path = f"saves/output_audio_{output_uuid}.wav"
    torchaudio.save(output_path, speech.cpu(), cosyvoice_model.sample_rate)
    print(f"Audio saved to: {output_path}")


def infer_s2s_multiturn_example(model_path: str, audio_paths: list[str]):
    """
    多轮对话推理示例函数
    """
    model, processor = _load_model(model_path)

    print("Loading CosyVoice detokenizer...")
    cosyvoice_model = get_audio_detokenizer()

    sp_gen_kwargs = DEFAULT_SP_GEN_KWARGS.copy()
    sp_gen_kwargs["text_greedy"] = True
    gen_kwargs = DEFAULT_S2M_GEN_KWARGS.copy()
    gen_kwargs["max_new_tokens"] = 2048
    model.sp_gen_kwargs.update(sp_gen_kwargs)

    conversation = [
        {"role": "system", "content": SPOKEN_S2M_PROMPT},
    ]
    audio = []
    for index, audio_path in enumerate(audio_paths):
        if index % 2 == 1:
            continue
        audio.append(librosa.load(audio_path, sr=16000)[0])
        conversation.append({"role": "user", "content": AUDIO_TEMPLATE})
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=audio, return_tensors="pt", return_token_type_ids=False).to(model.device)
        generate_ids, audio_ids = model.generate(**inputs, **gen_kwargs)
        generate_ids = generate_ids[:, inputs.input_ids.size(1) :]
        generate_text = processor.decode(generate_ids[0], skip_special_tokens=True)
        generate_audio = processor.speech_tokenizer.decode(audio_ids[0])

        print("generate_text: ", generate_text)
        print("generate_audio_token: ", generate_audio)

        token_for_cosyvoice = list(filter(lambda x: 0 <= x < 6561, audio_ids[0].tolist()))
        print("Converting audio tokens to wav...")
        speech = token2wav(cosyvoice_model, token_for_cosyvoice, embedding=None, token_hop_len=25 * 30, pre_lookahead_len=3)

        output_uuid = str(uuid.uuid4())
        os.makedirs("saves", exist_ok=True)
        output_path = f"saves/multi_turn_s2s/output_audio_{output_uuid}.wav"
        torchaudio.save(output_path, speech.cpu(), cosyvoice_model.sample_rate)
        print(f"Audio saved to: {output_path}")

        conversation.append({"role": "assistant", "content": generate_text})


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fun-Audio-Chat inference (merged examples)")
    parser.add_argument("--mode", choices=["s2s", "s2t"], default="s2s")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    parser.add_argument("--audio", default="examples/ck7vv9ag.wav")
    parser.add_argument("--audio-list", default=None, help="Comma-separated audio list for multi-turn")
    parser.add_argument("--multiturn", action="store_true", help="Use multi-turn S2S (audio list)")
    parser.add_argument("--instruction", default=None, help="S2T extra instruction")
    parser.add_argument("--function-calling", action="store_true", help="S2T function calling example")
    parser.add_argument("--no-spoken", action="store_true", help="Use default S2M prompt instead of spoken")
    return parser


def main() -> int:
    args = build_argparser().parse_args()

    if args.mode == "s2t":
        if args.function_calling:
            infer_s2t_function_calling_example(args.model_path, args.audio)
        else:
            infer_s2t_example(args.model_path, args.audio, instruction=args.instruction)
        return 0

    # Default: S2S single-turn (same as examples/infer_s2s.py)
    if args.multiturn:
        if not args.audio_list:
            raise ValueError("--multiturn requires --audio-list (comma-separated)")
        audio_paths = [p.strip() for p in args.audio_list.split(",") if p.strip()]
        infer_s2s_multiturn_example(args.model_path, audio_paths)
        return 0

    infer_s2s_single_example(args.model_path, args.audio, spoken=not args.no_spoken)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
