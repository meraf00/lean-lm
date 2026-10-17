import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ):
        super().__init__()

        assert dim_out % num_heads == 0, "dim_out must be divisible by num_head"

        self.W_query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_value = nn.Linear(dim_in, dim_out, bias=qkv_bias)

        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        self.dim_out = dim_out

        self.dropout = nn.Dropout(dropout)

        self.out_proj = nn.Linear(dim_out, dim_out)

        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), 1)
        )

    def forward(self, x):
        batch, num_tokens, _ = x.shape

        # batch, num_tokens, d_out
        keys = self.W_key(x)
        values = self.W_value(x)
        queries = self.W_query(x)

        # batch, num_tokens, num_heads, head_dim
        keys = keys.view(batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch, num_tokens, self.num_heads, self.head_dim)

        # batch, num_heads, num_tokens, head_dim
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        queries = queries.transpose(1, 2)

        # batch, num_heads, num_tokens, num_tokens
        attn_scores = queries @ keys.mT
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        attn_weights = self.dropout(attn_weights)

        # batch, num_tokens, num_heads, head_dim
        context_vec = (attn_weights @ values).transpose(1, 2)

        # batch, num_tokens, d_out
        context_vec = context_vec.contiguous().view(batch, num_tokens, self.dim_out)
        context_vec = self.out_proj(context_vec)

        return context_vec
