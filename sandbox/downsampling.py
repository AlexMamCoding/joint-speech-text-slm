import torch

B = 1
T = 8
group_size = 2
ignore_index = -100

speech_attention_mask = torch.tensor([[1,1,1,1,0,0,1,1]])
text_ids = torch.tensor([[10,20,30,40]])

mask_down = speech_attention_mask[:, ::group_size]

labels = torch.where(
    mask_down == 1,
    text_ids,
    ignore_index
)

print("down mask:", mask_down)
print("labels:", labels)