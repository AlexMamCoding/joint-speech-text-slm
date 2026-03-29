import torch
from torch import nn

from transformers.modeling_outputs import CausalLMOutput
from transformers.models.auto import AutoConfig, AutoModel

from configs.funaudiochat_audioencoder_config import FunAudioChatAudioEncoderConfig
from models.base import FunAudioChatPreTrainedModel


class FunAudioChatDecoder(FunAudioChatPreTrainedModel):
    """
    Transformer encoder consisting of *config.encoder_layers* self attention layers. Each layer is a
    [`FunAudioChatDecoderLayer`].

    Args:
        config: FunAudioChatAudioEncoderConfig
    """

    config_class = FunAudioChatAudioEncoderConfig
    main_input_name = "audio_ids"
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: FunAudioChatAudioEncoderConfig):
        super().__init__(config)
        self.group_size = config.group_size
        self.hidden_size = config.output_dim
        self.pre_matching = nn.Linear(self.hidden_size, self.hidden_size * self.group_size, bias=True)
        crq_transformer_config = AutoConfig.for_model(**config.crq_transformer_config)
        self.crq_transformer = AutoModel.from_config(crq_transformer_config)
        del self.crq_transformer.embed_tokens
        self.input_matching = nn.Linear(self.hidden_size, crq_transformer_config.hidden_size, bias=False)
        self.output_matching = nn.Linear(crq_transformer_config.hidden_size, self.hidden_size, bias=False)
        self.lm_head = nn.Linear(config.output_dim, config.codebook_size, bias=False)
        self.config = config

        # Initialize weights and apply final processing
        self.post_init()

    def get_embeddings(self, audio_tokens):
        return self.lm_head.weight.data[audio_tokens]

    def sampling_step(self, logits):
        next_token_logits = logits[:, -1, :].to(copy=True, dtype=torch.float32, device=logits.device)
        next_token_scores = self.crq_logits_processor(
            torch.cat([self.crq_speech_ids, *self.crq_generate_tokens], dim=-1), next_token_logits
        )

        if self.crq_do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        return next_tokens, logits

    def crq_generate_forward(
        self,
        inputs_embeds=None,
        audio_embeds=None,
        labels=None,
        attention_mask=None,
        position_ids=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        inputs_embeds = self.pre_matching(inputs_embeds)
        bs, slen, _ = inputs_embeds.shape
        hidden_states = inputs_embeds.reshape(bs, slen * self.group_size, -1)
        self.crq_audio_embeds = (
            self.get_embeddings(self.config.bos_token_id)[None, None, :]
            .repeat(bs, 1, 1)
            .to(dtype=hidden_states.dtype, device=hidden_states.device)
            if self.crq_audio_embeds is None
            else self.crq_audio_embeds.unsqueeze(1)
        )

        all_logits = []
        self.crq_generate_tokens = []
        for i in range(self.group_size):
            if i == 0:
                input_embeds = (
                    hidden_states[:, : slen * self.group_size - (self.group_size - i - 1)] + self.crq_audio_embeds
                )
            else:
                input_embeds = (
                    hidden_states[:, slen * self.group_size - (self.group_size - i)] + self.crq_audio_embeds
                ).unsqueeze(1)
            input_embeds = self.input_matching(input_embeds)
            outputs = self.crq_transformer(
                inputs_embeds=input_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                past_key_values=self.crq_past_key_values,
                use_cache=True,
                return_dict=True,
            )
            self.crq_past_key_values = outputs.past_key_values
            lhidden_states = outputs.last_hidden_state
            lhidden_states = self.output_matching(lhidden_states)
            logits = self.lm_head(lhidden_states)
            crq_audio_tokens, logits = self.sampling_step(logits)
            self.crq_generate_tokens.append(crq_audio_tokens.unsqueeze(1))
            if i == 0:
                all_logits.append(logits)
            else:
                all_logits.append(logits[:, -1, :].unsqueeze(1))
            self.crq_audio_embeds = self.get_embeddings(crq_audio_tokens)

        self.crq_generate_tokens = torch.cat(self.crq_generate_tokens, dim=1)
        logits = torch.cat(all_logits, dim=1)
        loss = None

        all_attentions = None
        encoder_hidden_states = None
        if output_hidden_states:
            encoder_hidden_states = (hidden_states,)
        if not return_dict:
            return tuple(v for v in [loss, logits, encoder_hidden_states, all_attentions] if v is not None)
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=encoder_hidden_states, attentions=all_attentions)

    def forward(
        self,
        inputs_embeds=None,
        audio_embeds=None,
        labels=None,
        attention_mask=None,
        position_ids=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        inputs_embeds = self.pre_matching(inputs_embeds)
        bs, slen, _ = inputs_embeds.shape
        hidden_states = inputs_embeds.reshape(bs, slen * self.group_size, -1)

        if audio_embeds is not None:
            audio_embeds = audio_embeds.view(bs, slen * self.group_size, -1)
            audio_embeds = torch.roll(audio_embeds, shifts=-(self.group_size - 1), dims=1)
            my_inputs_embeds = hidden_states + audio_embeds
        else:
            my_inputs_embeds = hidden_states
        my_inputs_embeds = self.input_matching(my_inputs_embeds)

        crq_attention_mask = None
        crq_position_ids = None
        if attention_mask is not None:
            assert attention_mask.dim() == 2, "attention_mask should be 2D"
            crq_attention_mask = attention_mask.repeat_interleave(self.group_size, dim=1)

        if position_ids is not None:
            base_positions = position_ids * self.group_size
            crq_position_ids = base_positions.unsqueeze(-1).repeat(1, 1, self.group_size)
            offsets = torch.arange(self.group_size, device=position_ids.device, dtype=position_ids.dtype)
            crq_position_ids = crq_position_ids + offsets.view(1, 1, -1)
            crq_position_ids = crq_position_ids.view(bs, -1)

            nonzero_mask = position_ids != 0
            reversed_nonzero = torch.flip(nonzero_mask, dims=[-1])
            first_nonzero_from_end = reversed_nonzero.to(torch.long).argmax(dim=-1)
            has_nonzero = nonzero_mask.any(dim=-1)
            orig_slen = position_ids.shape[1]
            ending_pos = torch.where(
                has_nonzero, orig_slen - first_nonzero_from_end, torch.zeros_like(first_nonzero_from_end)
            )
            seq_indices = torch.arange(orig_slen, device=position_ids.device).unsqueeze(0)
            padding_mask = seq_indices >= ending_pos.unsqueeze(-1)
            crq_padding_mask = padding_mask.repeat_interleave(self.group_size, dim=1)
            crq_position_ids = crq_position_ids.masked_fill(crq_padding_mask, 0)

        outputs = self.crq_transformer(
            inputs_embeds=my_inputs_embeds,
            attention_mask=crq_attention_mask,
            position_ids=crq_position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            use_cache=False,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        hidden_states = self.output_matching(hidden_states)

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            labels = nn.functional.pad(labels, (0, self.group_size), value=-100)
            shift_labels = labels[..., self.group_size :].contiguous()
            loss = self.loss_function(logits, labels, vocab_size=self.config.codebook_size, shift_labels=shift_labels)

        all_attentions = None
        encoder_hidden_states = None
        if output_hidden_states:
            encoder_hidden_states = (hidden_states,)
        if not return_dict:
            return tuple(v for v in [loss, logits, encoder_hidden_states, all_attentions] if v is not None)
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=encoder_hidden_states, attentions=all_attentions)
