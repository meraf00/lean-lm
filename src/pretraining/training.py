import tiktoken
import torch


def text_to_token_ids(text: str, tokenizer: tiktoken.Encoding) -> torch.Tensor:
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(
    batch_text_ids: torch.Tensor, tokenizer: tiktoken.Encoding
) -> str:
    flat = batch_text_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


def generate_text(model: torch.nn.Module, token_ids: torch.Tensor):
    with torch.no_grad():
        logits = model(token_ids)

    probs = torch.softmax(logits, dim=-1)
    token_ids = torch.argmax(probs, dim=-1, keepdim=True)
    return token_ids
