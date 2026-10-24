import torch
import torch.nn as nn
from dataclasses import dataclass
from attention import MultiHeadAttention


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int
    embedding_dim: int
    n_heads: int
    n_layers: int
    drop_rate: float
    qkv_bias: bool


class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.position_embedding = nn.Embedding(cfg.context_length, cfg.embedding_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)

        self.transformer_block = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )

        self.final_norm = LayerNorm(cfg.embedding_dim)
        self.out_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size, bias=False)

    def forward(self, in_idx):
        batch, seq_len = in_idx.shape
        token_embeddings = self.token_embedding(in_idx)
        position_embeddings = self.position_embedding(
            torch.arange(seq_len, device=in_idx.device)
        )

        x = token_embeddings + position_embeddings
        x = self.dropout(x)
        x = self.transformer_block(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.layer_norm1 = LayerNorm(cfg.embedding_dim)
        self.attention = MultiHeadAttention(
            cfg.embedding_dim,
            cfg.embedding_dim,
            cfg.context_length,
            cfg.drop_rate,
            cfg.n_heads,
            cfg.qkv_bias,
        )
        self.layer_norm2 = LayerNorm(cfg.embedding_dim)
        self.ffn = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.drop_rate)

    def forward(self, x):
        residual = x
        x = self.layer_norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual

        x = self.layer_norm2(x)
        x = self.ffn(x)
        x = self.dropout(x)

        return x + residual


class LayerNorm(nn.Module):
    def __init__(self, embedding_dim, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(embedding_dim))
        self.shift = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2.0 / torch.pi))
                    * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        )


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.embedding_dim, 4 * cfg.embedding_dim),
            GELU(),
            nn.Linear(4 * cfg.embedding_dim, cfg.embedding_dim),
        )

    def forward(self, x):
        return self.layers(x)
