import tiktoken
import torch
from typing import Optional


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


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: torch.nn.Module,
    device: str,
):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss


def calc_loss_loader(
    dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    device: str,
    num_batches: Optional[int] = None,
):
    total_loss = 0
    if len(dataloader) == 0:
        return float("nan")
    elif num_batches == None:
        num_batches = len(dataloader)
    else:
        num_batches = min(num_batches, len(dataloader))

    for batch_idx, (x, y) in enumerate(dataloader):
        if batch_idx < num_batches:
            total_loss += calc_loss_batch(x, y, model, device)
        else:
            break

    return total_loss / num_batches
