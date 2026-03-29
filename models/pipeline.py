# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
from torch import nn

from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.generation.logits_process import LogitsProcessorList, NoBadWordsLogitsProcessor
from transformers.modeling_outputs import ModelOutput
from transformers.models.auto import AutoModelForCausalLM
from .base import FunAudioChatPreTrainedModel
from configs.funaudiochat_config import FunAudioChatConfig

#这个模块是模型前向返回值的数据结构（容器）。
# 作用
# 统一封装 Fun-Audio-Chat 一次前向/生成需要返回的所有结果。
# 同时承载文本分支和语音分支输出（text_logits + speech_logits）。
# 兼容 HuggingFace 常见接口：outputs.logits 默认映射到 text_logits。
@dataclass
class FunAudioChatCausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    aux_loss: Optional[torch.FloatTensor] = None
    text_loss: Optional[torch.FloatTensor] = None
    speech_loss: Optional[torch.FloatTensor] = None
    text_logits: torch.FloatTensor = None
    speech_logits: torch.FloatTensor = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    attention_mask: Optional[torch.FloatTensor] = None

    @property
    def logits(self) -> torch.FloatTensor:
        return self.text_logits
from modules.continuous_audio_encoder import (
    FunAudioChatAudioAttention,
    FunAudioChatAudioEncoder,
    FunAudioChatAudioEncoderLayer,
    SinusoidsPositionEmbedding,
)
from modules.discrete_audio_encoder import FunAudioChatDiscreteEncoder
from modules.speech_refined_head import FunAudioChatDecoder
# audio_embeds：可选语音条件（teacher-forcing辅助）
# labels：可选监督标签
# attention_mask / position_ids：时序控制信息
# 输出：

# logits：每个语音子步对 codebook 的预测分布
# loss：仅训练（有 labels）时存在
# 可选 hidden states/attentions
class FunAudioChatForConditionalGeneration(FunAudioChatPreTrainedModel, GenerationMixin):
    def __init__(self, config: FunAudioChatConfig):
        super().__init__(config)
        self.continuous_audio_tower = FunAudioChatAudioEncoder(config.audio_config)
        self.audio_tower = FunAudioChatDiscreteEncoder(config.audio_config)
        if getattr(config.audio_config, "enable_audio_invert_tower", True):
            self.audio_invert_tower = FunAudioChatDecoder(config.audio_config)
        else:
            self.audio_invert_tower = None

        self.vocab_size = config.text_config.vocab_size
        self.language_model = AutoModelForCausalLM.from_config(config.text_config)
        self.text_pad_token_id = (
            self.config.text_config.pad_token_id if self.config.text_config.pad_token_id is not None else -1
        )
        self.audio_pad_token_id = (
            self.config.audio_config.pad_token_id if self.config.audio_config.pad_token_id is not None else -1
        )
        self._padding_side = "left"  # set it to left by default, user can use setter to change padding_sides
        self.sp_gen_kwargs = {
            'text_greedy': False,
            'only_crq_sampling': True,
            'disable_speech': False,
            'force_text_abos': False,
        }
        self.post_init()

    @property
    def padding_side(self):
        return self._padding_side

    @padding_side.setter
    def padding_side(self, padding_side: str):
        if padding_side not in ["left", "right"]:
            raise ValueError(f"{padding_side} is not `left` or `right`.")
        self._padding_side = padding_side

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def set_decoder(self, decoder):
        self.language_model.set_decoder(decoder)

    def get_decoder(self):
        return self.language_model.get_decoder()

    def tie_weights(self):
        # audio tie weights
        if self.audio_invert_tower is not None:
            self._tie_or_clone_weights(self.audio_invert_tower.lm_head, self.audio_tower.embed_tokens)
        return self.language_model.tie_weights()

    def resize_token_embeddings(self, new_num_tokens: Optional[int] = None, pad_to_multiple_of=None) -> nn.Embedding:
        model_embeds = self.language_model.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
        # update vocab size
        self.config.text_config.vocab_size = model_embeds.num_embeddings
        self.vocab_size = model_embeds.num_embeddings
        return model_embeds

    def get_audio_features(
        self,
        input_features: torch.FloatTensor,
        feature_attention_mask: Optional[torch.LongTensor] = None,
        audio_feature_lengths: Optional[torch.LongTensor] = None,
        speech_maxlen: Optional[int] = None,
    ):
        """
        Encodes audios into continuous embeddings that can be forwarded to the language model.

        Args:
            input_features (`torch.FloatTensor`):
                The tensors corresponding to the input audios.
            feature_attention_mask (`torch.LongTensor`, *optional*):
                Mask to avoid performing attention on padding feature indices. Mask values selected in `[0, 1]`:
            audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
                The length of feature shape of each audio in LLM.
        """
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
        else:
            audio_feature_lengths = None

        audio_feat_lengths, audio_output_lengths = self.continuous_audio_tower._get_feat_extract_output_lengths(
            audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
        )
        feature_lens = audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
        audio_outputs = self.continuous_audio_tower(
            input_features,
            feature_lens=feature_lens,
            aftercnn_lens=audio_feat_lengths,
            speech_maxlen=speech_maxlen,
        )
        audio_features = audio_outputs.last_hidden_state

        return audio_features, audio_output_lengths


    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        speech_ids: Optional[torch.LongTensor] = None,
        text_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        speech_attention_mask: Optional[torch.Tensor] = None,
        feature_attention_mask: Optional[torch.Tensor] = None,
        feature_exist_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        text_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, FunAudioChatCausalLMOutputWithPast]:
        r"""
        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. These tokens can be text tokens or special tokens
                like the audio token placeholder.
            input_features (`torch.FloatTensor` of shape `(audio_batch_size, num_mel_bins, feature_sequence_length)`, *optional*):
                Continuous audio features (e.g., Mel spectrograms) used by the continuous audio tower.
            speech_ids (`torch.LongTensor` of shape `(audio_batch_size, speech_sequence_length)`, *optional*):
                Indices of discrete audio tokens from a speech tokenizer/codec. These are encoded by the discrete audio
                encoder.
            text_ids (`torch.LongTensor` of shape `(audio_batch_size, speech_sequence_length)`, *optional*):
                A separate tensor containing the tokenized transcripts of the audio segments. These tokens are not part
                of the main `input_ids` sequence. Instead, their embeddings are fused with audio features to create
                text-aware representations that replace the audio placeholder tokens in the language model's input.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices in `input_ids`.
            speech_attention_mask (`torch.Tensor` of shape `(audio_batch_size, speech_sequence_length)`, *optional*):
                Mask to avoid performing attention on padding tokens in `speech_ids`.
            feature_attention_mask (`torch.Tensor` of shape `(audio_batch_size, feature_sequence_length)`, *optional*):
                Mask to avoid performing attention on padding in `input_features`.
            feature_exist_mask (`torch.Tensor` of shape `(audio_batch_size,)`, *optional*):
                A boolean mask indicating which samples in the batch have continuous audio features, used for mixed
                data processing.
            text_attention_mask (`torch.Tensor` of shape `(batch_size,)`, *optional*):
                A sample-level boolean mask indicating which audio segments have a corresponding text transcript. If
                `False` for a sample, its text features are ignored.
            position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Indices of positions of each input sequence token in the position embeddings.
            past_key_values (`Cache`, *optional*):
                Contains pre-computed key and value hidden-states of the attention blocks. Used to speed up decoding.
            inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
                Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation.
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the language modeling loss. For text tokens, it's the next token ID. For audio
                placeholder tokens, the corresponding `speech_ids` are used to compute the audio reconstruction loss.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers.
            return_dict (`bool`, *optional*):
                Whether or not to return a `ModelOutput` instead of a plain tuple.

        Returns:
            A `Union[Tuple, FunAudioChatCausalLMOutputWithPast]`.

            - If `return_dict` is `False`, returns a `tuple` where the first element is the total loss.
            - If `return_dict` is `True`, returns an `FunAudioChatCausalLMOutputWithPast` object with the following fields:
                - `loss` (`torch.FloatTensor` of shape `(1,)`, *optional*): Total loss, which is the sum of `text_loss` and `speech_loss`.
                - `text_loss` (`torch.FloatTensor` of shape `(1,)`, *optional*): The Causal Language Modeling loss for text tokens.
                - `speech_loss` (`torch.FloatTensor` of shape `(1,)`, *optional*): The loss for reconstructing the discrete audio tokens.
                - `text_logits` (`torch.FloatTensor` of shape `(batch_size, sequence_length, vocab_size)`): Prediction scores of the language modeling head.
                - `speech_logits` (`torch.FloatTensor` of shape `(batch_size, sequence_length, speech_vocab_size)`, *optional*): Prediction scores for the discrete audio token reconstruction.
                - `past_key_values` (`List[torch.FloatTensor]`, *optional*): Contains pre-computed key and value hidden-states of the attention blocks.
                - `hidden_states` (`Tuple[torch.FloatTensor]`, *optional*): Tuple of `torch.FloatTensor` (one for the output of the embeddings, if applicable, and one for the output of each layer).
                - `attentions` (`Tuple[torch.FloatTensor]`, *optional*): Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length, sequence_length)`.
                - `attention_mask` (`torch.FloatTensor`, *optional*): The attention mask used for the forward pass.
        """
        # 读取是否返回 attention（优先使用传参，否则走 config 默认值）
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        #print(f"output_attentions:{output_attentions}")
        # 读取是否返回隐藏层（优先使用传参，否则走 config 默认值）
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
       #print(f"output_hidden_states:{output_hidden_states}")
        # 读取是否返回 dict（优先使用传参，否则走 config 默认值）
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        #print(f"return_dict:{return_dict}")
        # 语音监督标签（后面按需构建）
        speech_labels = None
        
        # 音频/文本特征与条件变量初始化
        audio_features = None
        text_features = None
        audio_embeds = None

        # 空 text_ids 视为未提供
        if text_ids is not None and text_ids.numel() == 0:
            text_ids = None

        # 语音塔所在设备（多卡/分片时用于对齐）
        target_device = self.audio_tower.device
        # debug("input_ids", input_ids)
        # debug("speech_ids", speech_ids)
        # debug("input_features", input_features)
        if inputs_embeds is None:
            # 1. Extract the input embeddings
            # 从 input_ids 得到文本 embedding
            inputs_embeds = self.get_input_embeddings()(input_ids)
            # print(f"inputs_embeds:{inputs_embeds}")
            # print(f"inputs_embeds.shape:{inputs_embeds.shape}")
            # 2. Merge text and audios
            ##只有在有语音 token、且不是单步解码（seq_len != 1）时才走这段。
            # input_ids.shape[1] == 1 常见于增量生成阶段，此时通常不重复做完整融合。
            #在自回归生成（model.generate()）的循环里，prefill 之后的每一步基本都是单步解码。
            # 第一步（prefill）：喂整段 prompt，seq_len 往往 > 1。
            # 后续每一步：只喂“最新 1 个 token”+ past_key_values，这就是单步解码，此时常见 input_ids.shape[1] == 1。
            # 所以你看到的判断 input_ids.shape[1] != 1，就是在跳过这些增量步，只在整段输入阶段做重处理逻辑。
            if speech_ids is not None and input_ids.shape[1] != 1:
                #把 speech_ids 移到目标设备（GPU/CPU），并把 dtype 对齐到 input_ids.dtype。
                # 目的是后续拼接/索引时避免 device 或 dtype 不一致报错。
                speech_ids = speech_ids.to(device=target_device, dtype=input_ids.dtype)
                #同样把语音 attention mask 搬到目标设备。
                speech_attention_mask = speech_attention_mask.to(target_device)
                #构造语音分支的训练标签：
                # mask 为 1 的真实 token 位置保留 speech_ids；
                # mask 为 0 的 padding 位置写成 ignore_index（loss 会忽略这些位置）。
                mid_speech_labels = torch.where(speech_attention_mask == 1, speech_ids, self.config.ignore_index)
                # 计算speech token padding之后应该有多长:等于对某个数向上取group size的整，如果是151->155
                speech_padding_target_length = (
                    (speech_ids.shape[-1] + self.audio_tower.group_size - 1) // self.audio_tower.group_size
                ) * self.audio_tower.group_size
                #只有当前长度不是整组时才补齐:需要padding补齐
                if speech_padding_target_length > speech_ids.shape[-1]:
                    padding_length = speech_padding_target_length - speech_ids.shape[-1]
                    #在最后一维右侧补 padding_length 个 audio_pad_token_id。
                    # (0, padding_length) 表示“左边补 0，右边补 N”。
                    speech_ids = torch.nn.functional.pad(
                        speech_ids, (0, padding_length), value=self.audio_pad_token_id
                    )
                    #对标签做同样长度补齐，但补的是 ignore_index，保证补齐位置不参与 loss。
                    mid_speech_labels = torch.nn.functional.pad(
                        mid_speech_labels, (0, padding_length), value=self.config.ignore_index
                    )
                #先用 speech_attention_mask.sum(-1) 得到每条样本“有效语音 token 长度”（不含 padding）。
                    # 再调用音频塔的长度映射函数，推导：
                    # audio_feat_lengths：特征提取阶段长度；
                    # audio_output_lengths：经过后续下采样/编码后的输出长度。
                    # 这些长度常用于后面做 pack/unpack、对齐 hidden states、或生成对应 mask。
                audio_feat_lengths, audio_output_lengths = self.audio_tower._get_feat_extract_output_lengths(
                    speech_attention_mask.sum(-1)
                )
                # 输出：audio_feat_lengths:tensor([150], device='cuda:0'), audio_output_lengths:tensor([30], device='cuda:0')

                #先初始化连续语音特征为 None，表示默认不使用连续音频分支。
                continuous_audio_features = None
                #初始化连续语音分支对应的有效长度为 None
                continuous_audio_output_lengths = None
                #上游确实传了 input_features（如 mel/fbank 特征）
                # 模型里有continuous_audio_tower 模块
                if input_features is not None and hasattr(self, "continuous_audio_tower"):
                    #调用函数提取连续语音特征，并返回其有效输出长度。
                    #输入参数含义：
                    #input_features.to(target_device): 把声学特征放到目标设备
                    # feature_attention_mask=feature_attention_mask.to(target_device): 对应的特征 mask
                    # speech_maxlen=speech_ids.shape[-1]: 以离散语音 token 长度作为上限/对齐参考
                    continuous_audio_features, continuous_audio_output_lengths = self.get_audio_features(
                        input_features.to(target_device),
                        feature_attention_mask=feature_attention_mask.to(target_device),
                        speech_maxlen=speech_ids.shape[-1],
                    )
                    #将连续语音特征对齐到文本 embedding 的设备和 dtype，便于后续融合计算。
                    continuous_audio_features = continuous_audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
                #把离散语音 token speech_ids（可带连续语音条件）输入 audio_tower，得到语音特征 audio_features。
                # 同时传入：

                # continuous_audio_features
                # continuous_audio_output_lengths
                # feature_exist_mask（控制哪些样本有有效音频）
                # 具体 audio_tower做了什么，todo 细化一下
                audio_features, *_ = self.audio_tower(
                    speech_ids,
                    continuous_audio_features=continuous_audio_features,
                    continuous_audio_output_lengths=continuous_audio_output_lengths,
                    feature_exist_mask=feature_exist_mask,
                )
                #初始化“中间文本标签”为 None，只有 text_ids 存在时才会构建。
                mid_text_labels = None
                # Combine text of audio to audio features
                if text_ids is not None:
                    # 将语音 token 长度（已 pad 到 group_size 倍数）换算为音频塔输出步数。
# 例如 155          // 5 = 31。
                    max_audio_output_length = int(speech_padding_target_length // self.audio_tower.group_size)
                    # 文本长度比音频步长长就截断。
                    if text_ids.shape[1] > max_audio_output_length:
                        #实际截断到目标长度。
                        text_ids = text_ids[:, :max_audio_output_length]
                    #文本比音频短则右侧 pad。
                    elif text_ids.shape[1] < max_audio_output_length:
                        #用 pad_token_id（若不存在则 eos_token_id）补到目标长度。
                        text_ids = torch.nn.functional.pad(
                            text_ids,
                            (0, max_audio_output_length - text_ids.shape[1]),
                            value=self.config.text_config.pad_token_id or self.config.text_config.eos_token_id,
                        )
                    #把 eos 替换成 sil_index（静音/空白类 token），避免把 EOS 当语义 token 参与该分支学习。   
                    text_ids[text_ids == self.config.text_config.eos_token_id] = self.config.text_config.sil_index
                    #若定义了 pad token，再做一次替换。
                    if self.config.text_config.pad_token_id is not None:
                        #把 pad 也替换为 sil_index，统一无效位语义。
                        text_ids[text_ids == self.config.text_config.pad_token_id] = self.config.text_config.sil_index
                    #对齐设备和 dtype。
                    text_ids = text_ids.to(device=target_device, dtype=input_ids.dtype)
                    

                    #按 speech_attention_mask（并按 group_size 下采样）生成文本侧标签：
                    # 有效语音步位置填真实 text_ids
                    # 无效位置填 ignore_index（loss 忽略）
                    mid_text_labels = torch.where(
                        speech_attention_mask[:, :: self.config.audio_config.group_size] == 1,
                        text_ids,
                        self.config.ignore_index,
                    )
                    #把文本 token 映射为 embedding。
                    text_features = self.get_input_embeddings()(text_ids)
                    #将 text_attention_mask 为假（无效）的位清零，避免污染融合。
                    text_features = text_features.masked_fill(~text_attention_mask[:, None, None], 0.0).to(
                        dtype=text_features.dtype
                    )
                    #文本无效位标签设为 ignore_index。
                    mid_text_labels.masked_fill_(~text_attention_mask[:, None], self.config.ignore_index)
                    #把标签 dtype 对齐到 input_ids.dtype。
                    mid_text_labels = mid_text_labels.to(dtype=input_ids.dtype)
                    #文本 embedding 和语音特征做简单平均融合，得到最终用于替换 <audio> token 的特征。
                    audio_features = (text_features + audio_features) / 2
                #拆出三维：音频数、每条最大步数、embedding 维度。
                num_audios, max_audio_tokens, embed_dim = audio_features.shape
                #构造 [1, T] 的位置索引。
                audio_features_mask = torch.arange(max_audio_tokens, device=audio_output_lengths.device)[None, :]
                #与每条样本有效长度比较，得到 [B, T] 的有效位布尔 mask。
                audio_features_mask = audio_features_mask < audio_output_lengths[:, None]
                #把三维特征压平成仅保留有效步的二维序列 [N_valid, D]
                audio_features = audio_features[audio_features_mask]
                #统计文本序列里 <audio> 占位 token 的总数量。
                n_audio_tokens = (input_ids == self.config.audio_token_index).sum().item()
                #统计有效音频特征条目数。
                n_audio_features = audio_features.shape[0]
                #数量不一致则报错，防止错位替换。
                if n_audio_tokens != n_audio_features:
                    raise ValueError(
                        f"Audio features and audio tokens do not match: tokens: {n_audio_tokens}, features {n_audio_features}"
                    )
                #构造 <audio> 位置 mask。
                special_audio_mask = (input_ids == self.config.audio_token_index).to(inputs_embeds.device)
                #扩一维以匹配 embedding 形状 [B, L, 1]。
                special_audio_mask = special_audio_mask.unsqueeze(-1)
                #把音频特征对齐到 inputs_embeds 的设备和 dtype。
                audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
                #用 audio_features 逐个替换文本序列中 <audio> token 的 embedding 位点。
                # 这一步完成“把音频信息注入 LLM 输入”。
                inputs_embeds = inputs_embeds.masked_scatter(
                    special_audio_mask.expand_as(inputs_embeds), audio_features
                )

                # 开始构建labels
                if labels is not None:
                    # Speech LLM
                    #先创建语音标签张量，形状 [B, L, group_size]，默认全忽略。
                    speech_labels = torch.full(
                        (*labels.shape, self.audio_tower.group_size),
                        self.config.ignore_index,
                        dtype=labels.dtype,
                        device=labels.device,
                    )
                    #把之前的一维语音标签按 group 还原为 [B, T, group_size]。
                    mid_speech_labels = mid_speech_labels.view(
                        mid_speech_labels.shape[0], -1, self.audio_tower.group_size
                    )
                    #仅提取有效音频步对应的标签，拉平成一维序列。
                    mid_speech_labels = mid_speech_labels[
                        audio_features_mask.unsqueeze(-1).expand_as(mid_speech_labels)
                    ]
                    #把有效语音标签散射回 <audio> 对应的位置
                    speech_labels = speech_labels.masked_scatter(
                        special_audio_mask.expand_as(speech_labels), mid_speech_labels
                    )
                    #记录原文本 labels 里本来就该忽略的位置。
                    non_labels_mask = labels == self.config.ignore_index
                    #这些原本无监督位置在语音标签里也保持忽略。
                    speech_labels = speech_labels.masked_fill(non_labels_mask.unsqueeze(-1), self.config.ignore_index)
                    #定位文本标签中的音频结束标记位置。
                    audio_eos_mask = labels == self.config.text_config.audio_eos_index
                    #把这些位置整组语音标签设成语音 EOS token，显式教模型结束音频。
                    speech_labels = speech_labels.masked_fill(
                        audio_eos_mask.unsqueeze(-1), self.config.audio_config.eos_token_id
                    )
                    #展平成 [B, L*group_size]，供语音逆塔/解码头使用。
                    speech_labels = speech_labels.reshape(speech_labels.shape[0], -1)

                    # Text LLM,文本 LLM 的监督中，<audio> 占位位点不参与文本 loss。
                    labels[labels == self.config.audio_token_index] = self.config.ignore_index
                    #如果构建了文本对齐标签，则回填到 <audio> 位置。
                    if mid_text_labels is not None:
                        #先只保留有效音频步的文本标签。
                        mid_text_labels = mid_text_labels[audio_features_mask]
                        #把这些标签写回文本 labels 的 <audio> 位点，实现文本分支上的对齐监督。
                        labels = labels.masked_scatter(special_audio_mask.squeeze(-1), mid_text_labels)
                        labels.masked_fill_(non_labels_mask, self.config.ignore_index)

        #调用主语言模型前向，输入是已经注入音频后的 inputs_embeds，并输出 hidden states。
        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=True,
        )
        #某些模型有辅助损失（如 MoE），有则取出。
        aux_loss = outputs.aux_loss if hasattr(outputs, 'aux_loss') else None
        speech_loss = None
        speech_logits = None
        #只有配置了“语音逆塔”（从隐藏态回归语音 token）才走语音生成训练分支。
        if self.audio_invert_tower is not None:
            #取 LLM 最后一层隐藏状态。
            last_hidden_state = outputs.hidden_states[-1]
            #训练时有语音标签则准备对应输入嵌入。
            if speech_labels is not None:
               #将 speech_labels（忽略位替换成 pad）送进 audio_tower，取其底层 hidden 作为条件。
              audio_embeds = self.audio_tower(
                    speech_labels.masked_fill(speech_labels == self.config.ignore_index, self.audio_pad_token_id),
                    return_dict=True,
                ).hidden_states[0]
            else:
                audio_embeds = None
            #若未禁用语音生成，则执行语音逆向建模。
            if not self.sp_gen_kwargs['disable_speech']:
                #先以 LLM 隐藏态为基础输入。
                speech_inputs_embeds = last_hidden_state
                if text_embeds is None:
                    #由原始 input_ids 得到文本 embedding。
                    text_embeds = self.get_input_embeddings()(input_ids)
                    #如果有融合用文本特征，则把 <audio> 位点替换成对应文本特征版本。
                    if text_features is not None:
                        text_embeds = text_embeds.masked_scatter(special_audio_mask.expand_as(text_embeds), text_features[audio_features_mask])
                # 确保与 speech_inputs_embeds 在同一设备，避免多卡/分片下设备不一致
                if text_embeds.device != speech_inputs_embeds.device:
                    text_embeds = text_embeds.to(speech_inputs_embeds.device)
                #把文本 embedding（detach，阻断梯度）加到语音输入 embedding 上，形成多源条件。
                speech_inputs_embeds = speech_inputs_embeds + text_embeds.detach()
                #运行语音逆塔，输入包括：

                # audio_embeds 条件
                # speech_inputs_embeds
                # speech_labels（若训练）
                # attention_mask, position_ids

                speech_output = self.audio_invert_tower(
                    audio_embeds=audio_embeds,
                    inputs_embeds=speech_inputs_embeds,
                    labels=speech_labels if labels is not None else None,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    return_dict=True,
                )
                #取语音分支损失。
                speech_loss = speech_output.loss
                #取语音分支 logits。
                speech_logits = speech_output.logits

        loss = None
        text_loss = None
        #训练模式下计算损失。
        if labels is not None:
            #文本分支 loss 来自主语言模型。
            text_loss = outputs.loss
            loss = text_loss + 0.0

            if speech_loss is not None:
                loss += speech_loss

        if not return_dict:
            #组装非字典返回值。
            output = (outputs.logits, speech_logits) + outputs[1:]
            return (loss, text_loss, speech_loss) + output if loss is not None else output
        #默认返回结构化字典对象，含：
        # loss/aux_loss/text_loss/speech_loss
        # text_logits/speech_logits
        # past_key_values/hidden_states/attentions/attention_mask
        return FunAudioChatCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            text_loss=text_loss,
            speech_loss=speech_loss,
            text_logits=outputs.logits,
            speech_logits=speech_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            attention_mask=attention_mask,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        # 从 kwargs 中取出语音相关输入
        speech_ids = kwargs.pop("speech_ids", None)
        # 标记是否只走单模态（仅文本或仅语音）
        single_modal = kwargs.pop("single_modal", False)
        # 语音 token 的 attention mask
        speech_attention_mask = kwargs.pop("speech_attention_mask", None)

        # 调用父类方法准备基础输入（含 attention_mask / past_key_values 等）
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        # 非 prefill 阶段，只取当前 step 的 token embedding 作为 text_features
        if not self.is_prefill:
            text_features = self.get_input_embeddings()(input_ids[:, -1]).unsqueeze(1)
            model_inputs.update({"text_embeds": text_features})

        # 如果还没有进入语音生成状态，重置语音逆塔的步数计数
        if not any(self.generate_speech) and self.audio_invert_tower is not None:
            self.audio_invert_tower.crq_grobal_step = 0

        # 9. Deal with speech generation
        # 当最后一个 token 是 audio_bos 时，开启语音生成
        self.generate_speech |= input_ids[:, -1] == self.config.text_config.audio_bos_index
        # 已进入语音生成且已有 speech_ids，则构建音频输入 embedding
        if any(self.generate_speech) and speech_ids is not None and speech_ids.shape[-1] != 0:
            # 取最后一组语音 token 作为语音塔输入
            audio_features = self.audio_tower(speech_ids[:, -self.config.audio_config.group_size:])[0]
            # 同步当前文本 token embedding
            text_features = self.get_input_embeddings()(input_ids[:, -1]).unsqueeze(1)
            # XXX: double generate
            # 若不是单模态，则把文本和语音特征做简单平均融合
            if not single_modal:
                audio_features = (text_features + audio_features) / 2
            # 在生成语音的样本上使用语音特征，其余样本仍用文本特征
            inputs_embeds = torch.where(self.generate_speech[:, None].unsqueeze(1), audio_features, text_features)
            # input_ids 置空，改为直接喂 inputs_embeds
            model_inputs.update({"input_ids": None, "inputs_embeds": inputs_embeds})

        # 把语音相关信息回传给后续 forward
        model_inputs.update(
            {
                "speech_attention_mask": speech_attention_mask,
                "speech_ids": speech_ids,
            }
        )
        return model_inputs

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: "LogitsProcessorList",
        stopping_criteria: "StoppingCriteriaList",
        generation_config: "GenerationConfig",
        synced_gpus: bool,
        streamer: Optional["BaseStreamer"],
        **model_kwargs,
    ) -> Union["GenerateNonBeamOutput", torch.LongTensor]:
        r"""
        Generates sequences of token ids for models with a language modeling head using **multinomial sampling** and
        can be used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.

        Parameters:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                The sequence used as a prompt for the generation.
            logits_processor (`LogitsProcessorList`):
                An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsProcessor`]
                used to modify the prediction scores of the language modeling head applied at each generation step.
            stopping_criteria (`StoppingCriteriaList`):
                An instance of [`StoppingCriteriaList`]. List of instances of class derived from [`StoppingCriteria`]
                used to tell if the generation loop should stop.
            generation_config ([`~generation.GenerationConfig`]):
                The generation configuration to be used as parametrization of the decoding method.
            synced_gpus (`bool`):
                Whether to continue running the while loop until max_length (needed to avoid deadlocking with
                `FullyShardedDataParallel` and DeepSpeed ZeRO Stage 3).
            streamer (`BaseStreamer`, *optional*):
                Streamer object that will be used to stream the generated sequences. Generated tokens are passed
                through `streamer.put(token_ids)` and the streamer is responsible for any further processing.
            model_kwargs:
                Additional model specific kwargs will be forwarded to the `forward` function of the model. If model is
                an encoder-decoder model the kwargs should include `encoder_outputs`.

        Return:
            [`~generation.GenerateDecoderOnlyOutput`], [`~generation.GenerateEncoderDecoderOutput`] or `torch.LongTensor`:
            A `torch.LongTensor` containing the generated tokens (default behaviour) or a
            [`~generation.GenerateDecoderOnlyOutput`] if `model.config.is_encoder_decoder=False` and
            `return_dict_in_generate=True` or a [`~generation.GenerateEncoderDecoderOutput`] if
            `model.config.is_encoder_decoder=True`.
        """
        # sample 模块职责：
        # 1) 负责完整“生成循环”（采样/贪心、停止条件、cache 更新、流式输出）。
        # 2) 每一步都会调用模型 forward（或编译版 forward）拿到 logits/hidden_states。
        # 3) 在本实现中还同时驱动语音分支的生成与自回灌。
        # init values
        #取 padding token，用于已结束样本后续步填充。
        pad_token_id = generation_config._pad_token_tensor
        #是否在生成时返回注意力。
        output_attentions = generation_config.output_attentions
        #是否返回隐藏层状态。
        output_hidden_states = generation_config.output_hidden_states
        #是否记录每一步分数。
        output_scores = generation_config.output_scores
        #是否记录每一步原始 logits。
        output_logits = generation_config.output_logits
        #是否记录每一步原始 logits。
        return_dict_in_generate = generation_config.return_dict_in_generate
        #是否记录每一步原始 logits。
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        #是否走采样（而不是贪心）
        do_sample = generation_config.do_sample
        #你自定义：文本是否强制 greedy。
        text_greedy = self.sp_gen_kwargs.get('text_greedy', False)
        #你自定义：语音是否只走 CRQ 内部采样。
        only_crq_sampling = self.sp_gen_kwargs.get('only_crq_sampling', False)
        #你自定义：是否强制下一文本 token 为 audio_bos。
        force_text_abos = self.sp_gen_kwargs.get('force_text_abos', False)

        # init attention / hidden states / scores tuples
        #按需初始化“每步分数”容器。
        scores = () if (return_dict_in_generate and output_scores) else None
        #按需初始化“每步原始logits”容器。
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        #按需初始化注意力容器。
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        #encoder-decoder 时交叉注意力容器。
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        #按需初始化隐藏态容器。
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        #只有 encoder-decoder 且需 dict 输出时，抓 encoder 侧结果。
        if return_dict_in_generate and self.config.is_encoder_decoder:
            #保存 encoder attentions。
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            #保存 encoder hidden states。
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        #初始 batch 大小和当前序列长度。
        batch_size, cur_len = input_ids.shape[:2]
        #多卡同步用：当前进程是否已完成。
        this_peer_finished = False
        #当前进程是否结束
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        #初始化 cache_position 等增量解码状态
        model_kwargs = self._get_initial_cache_position(cur_len, input_ids.device, model_kwargs)
        #默认 forward 调用句柄。
        model_forward = self.__call__
        #是否满足编译执行条件。
        compile_forward = self._valid_auto_compile_criteria(model_kwargs, generation_config)
        #满足则切换编译版 forward。
        if compile_forward:
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)

        if generation_config.prefill_chunk_size is not None:
        #对首轮长 prompt 进行分块预填充。
            model_kwargs = self._prefill_chunking(input_ids, generation_config, **model_kwargs)
            is_prefill = False
        else:
            is_prefill = True

        # CH: Generate speech init
        #初始化“已生成语音 token 序列”为长度0。
        speech_ids = torch.empty(input_ids.size(0), 0, dtype=input_ids.dtype, device=input_ids.device)
        #每个样本是否处于“正在生成语音”状态。
        self.generate_speech = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        #把语音逆塔切到生成专用 forward。
        self.audio_invert_tower.forward = self.audio_invert_tower.crq_generate_forward
        #清空语音分支 KV cache。
        self.audio_invert_tower.crq_past_key_values = None
        #清空语音分支上一步音频 embedding 状态。
        self.audio_invert_tower.crq_audio_embeds = None
        #同步语音分支采样策略
        self.audio_invert_tower.crq_do_sample = do_sample
        #同步当前语音 token 历史（起始为空）。
        self.audio_invert_tower.crq_speech_ids = speech_ids
        # Filter out NoBadWordsLogitsProcessor for crq (audio generation)
        crq_logits_processor = LogitsProcessorList([p for p in logits_processor if not isinstance(p, NoBadWordsLogitsProcessor)])
        self.audio_invert_tower.crq_logits_processor = crq_logits_processor
        self.audio_invert_tower.crq_grobal_step = 0
        #主循环：只要还有未结束序列就继续。
        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            # prepare model inputs
            self.is_prefill = is_prefill
            #主循环：只要还有未结束序列就继续。
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

            # prepare variable output controls (note: some models won't accept all output controls)
            #
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
            #记录当前是否首轮 prefill。
            if is_prefill:
                #首轮直接普通 forward。
                outputs = self(**model_inputs, return_dict=True)
                is_prefill = False
            else:
                #之后进入增量解码（仍然是 forward，只是带 cache）。
                outputs = model_forward(**model_inputs, return_dict=True)

            # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
            #更新 cache/past_key_values 等，供下一步复用。
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )
            if synced_gpus and this_peer_finished:
                continue

            # Copy is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
            # (the clone itself is always small)
            #取最后时刻文本 logits，拷贝成 float32 以稳定后处理。
            next_token_logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)

            # pre-process distribution
            if not text_greedy:
                # 走 logits_processor（温度、top-k/top-p、重复惩罚等）
                next_token_scores = logits_processor(input_ids, next_token_logits)
            else:
                # 纯 greedy 时不做采样后处理
                next_token_scores = next_token_logits

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    #保存本步文本分数。
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # token selection
            if do_sample and not text_greedy:
                # 按概率采样文本 token
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                # TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                # 贪心选择文本 token
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            if force_text_abos:
                next_tokens = torch.zeros_like(next_tokens) + self.config.text_config.audio_bos_index
                force_text_abos = False

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # update generated ids, model inputs, and length for next step
            # 文本 token 自回灌：把本轮新生成的 token 追加回 input_ids
            # 形状从 [B, T] 变成 [B, T+1]
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            # 如果开启流式输出，把本轮文本 token 推给 streamer（通常用于实时显示）
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            # 用停止条件更新“未结束样本”掩码：
            # stopping_criteria(...) 为 True 的样本表示应停止，取反后与当前 unfinished 做与运算
            this_peer_finished = unfinished_sequences.max() == 0
            # 当前设备/进程是否全部样本都结束（用于多卡同步逻辑）
            cur_len += 1
            # 当前生成长度 +1
            # CH: Add speech decoding
            # 至少有一个样本处于“语音生成模式”且没有禁用语音分支，才执行语音解码
            if any(self.generate_speech) and not self.sp_gen_kwargs["disable_speech"]:
                
                if only_crq_sampling:
                    # 直接复用语音逆塔内部采样结果
                    next_speech_tokens = self.audio_invert_tower.crq_generate_tokens
                # 直接使用 audio_invert_tower 内部已经生成好的组内语音 token，形状通常 [B, G]
                else:
                    # 取当前步 speech_logits 的最后一个 group_size 片段
                    next_speech_token_logits = outputs.speech_logits.clone()[
                        :, -self.config.audio_config.group_size :, :
                    ].float()
                    next_speech_token_logits = next_speech_token_logits.to(input_ids.device)
                     # 从 speech_logits 取最后 group_size 个时间步，作为当前轮语音token分布
                     # 形状 [B, G, V]，V为语音词表大小
                    # pre-process distribution
                    next_speech_token_scores = logits_processor(
                        speech_ids.view(speech_ids.size(0) * self.config.audio_config.group_size, -1),
                        next_speech_token_logits.view(-1, next_speech_token_logits.size(-1)),
                    )
                    
                    if do_sample:
                        # 语音 token 采样
                        speech_probs = nn.functional.softmax(next_speech_token_scores, dim=-1)
                        next_speech_tokens = torch.multinomial(speech_probs, num_samples=1)
                    else:
                        # 语音 token 贪心
                        next_speech_tokens = torch.argmax(next_speech_token_scores, dim=-1)
                    next_speech_tokens = next_speech_tokens.view(-1, self.config.audio_config.group_size)

                # 判断语音是否生成到 eos（任意一个 group 内出现 eos 即认为结束）
                finish_speech = (next_speech_tokens == self.config.audio_config.eos_token_id).any(dim=-1)

                # 如果结束，用 eos 覆盖整组；否则保持原组 token
                combined_next_speech_tokens = torch.where(
                    finish_speech[:, None], self.config.audio_config.eos_token_id, next_speech_tokens
                )

                if streamer is not None:
                    streamer.put(combined_next_speech_tokens.cpu())

                # 语音 token 自回灌：追加到 speech_ids 并传回下一步
                speech_ids = torch.cat([speech_ids, combined_next_speech_tokens], dim=-1)
                self.audio_invert_tower.crq_speech_ids = speech_ids
                model_kwargs["speech_ids"] = speech_ids

                # input_ids[:, -1].masked_fill_(self.generate_speech, self.config.audio_token_index)
                # 若语音结束，则把当前文本步的 token 改成 audio_eos，帮助文本侧同步结束
                input_ids[:, -1].masked_fill_(finish_speech, self.config.text_config.audio_eos_index)

                # 更新“仍在生成语音”的样本掩码
                self.generate_speech = torch.logical_and(self.generate_speech, ~finish_speech)
            else:
                # 若未生成语音，显式清空 speech_ids，避免后续 forward 误用
                model_kwargs["speech_ids"] = None

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        if streamer is not None:
            streamer.end()

        return input_ids, speech_ids


__all__ = [
    "FunAudioChatCausalLMOutputWithPast",
    "FunAudioChatForConditionalGeneration",
    "FunAudioChatPreTrainedModel",
    "FunAudioChatAudioEncoder",
]
