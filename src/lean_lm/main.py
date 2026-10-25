import os
import torch
from dotenv import load_dotenv

from data.loader import create_dataloader, get_device
from gpt import GPTConfig, GPTModel, GELU, FeedForward
from pretraining import calc_loss_loader

load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH")


with open(DATASET_PATH, "r", encoding="utf-8") as f:
    text_data = f.read()


TRAIN_RATIO = 0.90
BATCH_SIZE = 2
GPT_CONFIG_124M = GPTConfig(
    vocab_size=50257,
    context_length=256,
    embedding_dim=768,
    n_heads=12,
    n_layers=12,
    drop_rate=0.1,
    qkv_bias=False,
)

split_idx = int(TRAIN_RATIO * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

train_loader, _ = create_dataloader(
    train_data,
    batch_size=BATCH_SIZE,
    max_length=GPT_CONFIG_124M.context_length,
    stride=GPT_CONFIG_124M.context_length,
    drop_last=True,
    shuffle=True,
    num_workers=0,
)
val_loader, _ = create_dataloader(
    val_data,
    batch_size=BATCH_SIZE,
    max_length=GPT_CONFIG_124M.context_length,
    stride=GPT_CONFIG_124M.context_length,
    drop_last=False,
    shuffle=False,
    num_workers=0,
)

print("Train dataloader:")
for x, y in train_loader:
    print(x.shape, y.shape)

print("\n\nValidation dataloader:")
for x, y in val_loader:
    print(x.shape, y.shape)


device = get_device()
print(f"Using device {device}")

model = GPTModel(GPT_CONFIG_124M)
model.to(device)

with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)

print("Training loss:", train_loss)
print("Validation loss:", val_loss)
