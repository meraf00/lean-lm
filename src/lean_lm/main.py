import torch
import os
import torch
import tiktoken
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from data.loader import create_dataloader, get_device
from gpt import GPTConfig, GPTModel
from pretraining import (
    train_model,
    generate_text,
    text_to_token_ids,
    token_ids_to_text,
    load_model,
)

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

train_iter = iter(train_loader)
x, y = next(train_iter)
print("Train dataloader:", len(train_loader), x.shape, y.shape)
# for x, y in train_loader:
#     print(x.shape, y.shape)

val_iter = iter(val_loader)
x, y = next(val_iter)
print("\n\nValidation dataloader:", len(val_loader), x.shape, y.shape)
# for x, y in val_loader:
#     print(x.shape, y.shape)


device = get_device()
print(f"Using device {device}")

model_state_dict, optimizer_state_dict = load_model(
    "model_and_optimizer_checkpoint.pth", device
)

model = GPTModel(GPT_CONFIG_124M)
model.to(device)
model.load_state_dict(model_state_dict)

learning_rate = 0.0004
optimzer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
optimzer.load_state_dict(optimizer_state_dict)
num_epochs = 10

tokenizer = tiktoken.get_encoding("gpt2")

train_losses, val_losses, tokens_seen = train_model(
    model,
    optimizer=optimzer,
    num_epochs=num_epochs,
    train_loader=train_loader,
    val_loader=val_loader,
    tokenizer=tokenizer,
    eval_iter=5,
    eval_freq=5,
    device=device,
    start_context="Every effort moves you",
    context_size=GPT_CONFIG_124M.context_length,
)


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.show()


epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
plot_losses(
    list(map(float, epochs_tensor.squeeze(0))),
    tokens_seen,
    list(map(float, train_losses)),
    list(map(float, val_losses)),
)

model.eval()
token_ids = generate_text(
    model=model,
    token_ids=text_to_token_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=64,
    context_size=GPT_CONFIG_124M.context_length,
    top_k=25,
    temperature=1.4,
)


print(token_ids_to_text(token_ids, tokenizer))
