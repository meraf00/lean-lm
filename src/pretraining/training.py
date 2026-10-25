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


def generate_text(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature=0.0,
    top_k=None,
    eos_id=None,
):
    for _ in range(max_new_tokens):
        idx_cond = token_ids[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        if top_k:
            top_logits, _ = torch.topk(logits, k=top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                condition=logits < min_val,
                input=torch.tensor(float("-inf")),
                other=logits,
            )

        if temperature > 0:
            logits /= temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(
                probs,
                num_samples=1,
            )
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if idx_next == eos_id:
            break
        token_ids = torch.cat((token_ids, idx_next), dim=1)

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


def evaluate_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: str,
    num_batches: int,
):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches)
    return train_loss, val_loss


def generate_sample_text(
    model: torch.nn.Module,
    tokenizer: tiktoken.Encoding,
    context_size: int,
    device: str,
    start_context: str,
):
    model.eval()
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text(model, encoded, 50, context_size)
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    return decoded_text


def train_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    tokenizer: tiktoken.Encoding,
    eval_iter: int,
    eval_freq: int,
    device: str,
    start_context: str,
    context_size: int,
    save_best_model: bool = True,
    save_path: str = "model_and_optimizer_checkpoint.pth",
):
    train_losses, val_losses, total_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    min_val_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            # show progress
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                total_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )
                if save_best_model and val_loss < min_val_loss:
                    print("Saving model...")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                        },
                        save_path,
                    )
                min_val_loss = min(val_loss, min_val_loss)
        print(
            generate_sample_text(
                model, tokenizer, context_size, device, start_context
            ).replace("\n", " ")
        )
        print()

    return train_losses, val_losses, total_tokens_seen


def load_model(model_path: str, device: str):
    checkpoint = torch.load(model_path, map_location=device)
    return checkpoint["model"], checkpoint["optimizer"]
