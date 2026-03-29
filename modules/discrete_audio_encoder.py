import torch
from torch import nn

from transformers.modeling_outputs import BaseModelOutput

from configs.funaudiochat_audioencoder_config import FunAudioChatAudioEncoderConfig
from models.base import FunAudioChatPreTrainedModel


class FunAudioChatDiscreteEncoder(FunAudioChatPreTrainedModel):
    config_class = FunAudioChatAudioEncoderConfig

    def __init__(self, config: FunAudioChatAudioEncoderConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.group_size = config.group_size
        self.hidden_size = config.output_dim
        self.continuous_features_mode = getattr(config, "continuous_features_mode", "add")  # "add", "replace"
        self.embed_tokens = nn.Embedding(config.codebook_size, self.hidden_size, self.padding_idx)
        self.output_matching = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.continual_output_matching = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        audio_ids,
        continuous_audio_features=None,
        continuous_audio_output_lengths=None,
        feature_exist_mask=None,
        return_dict=None,
    ):
        inputs_embeds = self.embed_tokens(audio_ids)
        continuous_audio_hidden_states = None
        # 将输入的离散音频特征按照 group_size 进行分组，并计算每组的平均值作为该组的表示
        inputs_embeds = inputs_embeds.reshape(inputs_embeds.shape[0], -1, self.group_size * self.hidden_size)
        # 这里的 reshape 是为了将连续的 group_size 个特征合并成一个维度，方便后续的线性变换
        inputs_embeds_mean_value = inputs_embeds.reshape(
            inputs_embeds.shape[0], -1, self.group_size, self.hidden_size
        ).mean(dim=2)
        hidden_states = self.output_matching(inputs_embeds_mean_value)

        if continuous_audio_features is not None:
            continuous_audio_features = continuous_audio_features.reshape(
                continuous_audio_features.shape[0], -1, self.group_size, self.hidden_size
            )
            continuous_audio_features = continuous_audio_features.mean(dim=2)
            continuous_audio_hidden_states = self.continual_output_matching(continuous_audio_features)
            if self.continuous_features_mode == "add":
                hidden_states[feature_exist_mask] += continuous_audio_hidden_states
            else:
                hidden_states[feature_exist_mask] = continuous_audio_hidden_states

        encoder_states = (inputs_embeds, hidden_states, continuous_audio_hidden_states)
        all_attentions = None
        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )

    def _get_feat_extract_output_lengths(self, input_lengths: torch.LongTensor):
        """
        Computes the output length of the convolutional layers and the output length of the audio encoder
        """
        # 离散编码器的输出长度是输入长度除以 group_size 向上取整
        input_lengths = input_lengths
        output_lengths = (input_lengths + self.group_size - 1) // self.group_size
        return input_lengths, output_lengths
