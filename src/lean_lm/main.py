import os
import torch
from dotenv import load_dotenv

from data.loader import create_dataloader

load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH")
max_length = 4

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    raw_text = f.read()
    dataloader, n_vocab = create_dataloader(
        raw_text,
        batch_size=8,
        max_length=max_length,
        stride=max_length,
        shuffle=False,
    )
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    inputs, targets = first_batch
    print(inputs, "\n", targets)

vocab_size = n_vocab
embedding_dim = 256
token_embedding_layer = torch.nn.Embedding(
    vocab_size,
    embedding_dim,
)
token_embeddings = token_embedding_layer(inputs)
print("Token Embeddings:")
print(token_embeddings.shape)
print(token_embeddings)

context_length = max_length
position_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)
position_embeddings = position_embedding_layer(torch.arange(context_length))

print("Position Embeddings:")
print(position_embeddings.shape)
print(position_embeddings)

input_embeddings = token_embeddings + position_embeddings
print("Input Embeddings:")
print(input_embeddings.shape)
print(input_embeddings)


context = input_embeddings[0]
query = input_embeddings[0][0]
print(context.shape, query.shape)

attention_weights = torch.empty(context.shape[0])
context_vector = torch.zeros(query.shape)

for i, token in enumerate(context):
    w = torch.dot(token, query)
    attention_weights[i] = w
    print(w)

print(attention_weights.shape)
print(attention_weights)
attention_weights = torch.softmax(attention_weights, dim=0)
print(attention_weights)

for batch in input_embeddings:
    print("Shape:", batch.shape)
    print(batch)
    print()
    attn_score = batch @ batch.T
    print(attn_score)
    print()

    print("Score:")
    print(attn_score)
    attn_weights = torch.softmax(attn_score / (embedding_dim**0.5), dim=-1)
    print(attn_weights)

    context_vecs = attn_weights @ batch
    print(context_vecs)

print(input_embeddings @ input_embeddings.transpose(-2, -1))

print()
print()
print()
print()
print()
print()
print()
print(input_embeddings)
print()

print()
print(input_embeddings.mT)


# learnable attention

d_in, d_out = embedding_dim, embedding_dim

Wk = torch.nn.Parameter(torch.rand(d_in, d_out) * 0.02)
Wq = torch.nn.Parameter(torch.rand(d_in, d_out) * 0.02)
Wv = torch.nn.Parameter(torch.rand(d_in, d_out) * 0.02)

print(input_embeddings.shape, Wk.shape)

queries = input_embeddings @ Wq
print("queries", queries.shape)

keys = input_embeddings @ Wk
print("keys", keys.shape, keys.shape[-1])
print("keys.mT", keys.mT.shape)

values = input_embeddings @ Wv
print("values", values.shape)
print()


print("STD")
print(queries.std().item())
print(keys.std().item())
print(values.std().item())

print()

score = queries @ keys.mT
print(score)
weight = torch.softmax(score / keys.shape[-1] ** 0.5, dim=-1)
print(weight)
print("weight", weight.shape)

context_vector = weight @ values
print("context", context_vector.shape)


from attention import CausalSelfAttention, NaiveMultiHeadAttention, MultiHeadAttention

layer = CausalSelfAttention(d_in, d_out, context_length, 0.5)
out = layer.forward(input_embeddings)
print(out.shape)

multi = NaiveMultiHeadAttention(d_in, d_out, context_length, 0.5, 5)
out = multi.forward(input_embeddings)
print(out.shape)


multi = MultiHeadAttention(d_in, d_out, context_length, 0.5, 2)
out = multi.forward(input_embeddings)
print(out.shape)


from gpt import GPTConfig, GPTModel, GELU, FeedForward
import tiktoken

batch = []
text1 = "Hello and good morning"
text2 = "Hello and good afternoon"

tokenizer = tiktoken.get_encoding("gpt2")

batch.append(torch.tensor(tokenizer.encode(text1)))
batch.append(torch.tensor(tokenizer.encode(text2)))
batch = torch.stack(batch, dim=0)
print(batch)

GPT_CONFIG_124M = GPTConfig(
    vocab_size=50257,
    context_length=1024,
    embedding_dim=768,
    n_heads=12,
    n_layers=12,
    drop_rate=0.1,
    qkv_bias=False,
)


x = torch.ones(1)
print(x)
gelu = GELU()
print(gelu(x))

ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768)
print(ffn(x))

from torch import nn


class Sin(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
                nn.GELU(),
                nn.Linear(1, 1),
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            output = layer(x)
            if x.shape == output.shape:
                x = output + x

        return x


model = Sin()
output = model(torch.tensor([30 * torch.pi / 180]))
target = torch.tensor([0.6])
# l1Loss = nn.L1Loss()
# l1Loss = l1Loss(output, target)
mseLoss = nn.MSELoss()
mseLoss = mseLoss(output, target)
print("Loss:", mseLoss)
mseLoss.backward()
for name, param in model.named_parameters():
    if "weight" in name:
        print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")


model = GPTModel(GPT_CONFIG_124M)
logit = model(batch)
print("Logit shape: ", logit.shape)
print(logit)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters: {total_params:,}")
print(f"Token embeddings: {model.token_embedding.weight.shape}")
print(f"Output embeddings: {model.out_head.weight.shape}")


def generate_text_sample(model, idx, max_num_tokens, context_size):
    for _ in range(max_num_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)
        idx = torch.cat(
            (idx, idx_next),
            dim=-1,
        )
    return idx


from pretraining import token_ids_to_text, text_to_token_ids, generate_text

text = "Hello, I am"
tokenizer = tiktoken.get_encoding("gpt2")
tokenized = text_to_token_ids(text, tokenizer)
print(tokenized)

model.eval()
generated = generate_text_sample(model, tokenized, 10, GPT_CONFIG_124M.context_length)
print(generated)

print(token_ids_to_text(generated, tokenizer))

print()
print()

texts = ["Hello, I am", "Hi, my name"]

tokenized = torch.stack([text_to_token_ids(text, tokenizer) for text in texts]).squeeze(
    1
)
print(tokenized.shape)
pred = generate_text(model, tokenized)
print(pred.shape)
print(pred)

for text in pred:
    print(text.flatten(0))
    print(token_ids_to_text(text.flatten(0), tokenizer))
