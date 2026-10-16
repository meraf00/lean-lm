import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(
        self, dim_in: int, dim_out: int, context_length: int, qkv_bias: bool = False
    ):
        super().__init__()
        self.W_query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_value = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.context_length = context_length

    def forward(self, x):
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.mT
        mask = torch.triu(
            torch.ones(self.context_length, self.context_length), diagonal=1
        )
        masked_scores = attn_scores.masked_fill(mask.bool(), -torch.inf)
        attn_weights = torch.softmax(masked_scores / keys.shape[-1] ** 0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec
