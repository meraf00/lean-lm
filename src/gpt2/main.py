import tiktoken
import torch

from data.loader import get_device
from gpt2 import load_gpt2
from pretraining import generate_text, text_to_token_ids, token_ids_to_text

device = get_device()
torch.manual_seed(123)
model, config = load_gpt2("./models/gpt2/124M")
model.to(device)

tokenizer = tiktoken.get_encoding("gpt2")

while True:
    text = input("> ")
    if text == "!q":
        quit()

    token_ids = generate_text(
        model,
        token_ids=text_to_token_ids(text, tokenizer).to(device),
        max_new_tokens=100,
        context_size=config.context_length,
        top_k=50,
        temperature=1.5,
    )

    print(token_ids_to_text(token_ids, tokenizer))
