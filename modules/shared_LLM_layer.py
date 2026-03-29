from torch import nn

from transformers.models.auto import AutoModelForCausalLM


class FunAudioChatSharedLLMLayer(nn.Module):
    def __init__(self, text_config):
        super().__init__()
        self.language_model = AutoModelForCausalLM.from_config(text_config)

    def forward(self, *args, **kwargs):
        return self.language_model(*args, **kwargs)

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
        return self.language_model.tie_weights()

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None):
        return self.language_model.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
