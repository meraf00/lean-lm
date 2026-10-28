import json
import os
import numpy as np
import tensorflow as tf
import torch

from gpt import GPTConfig, GPTModel, TransformerBlock


def assign(left: torch.Tensor, right: torch.Tensor) -> torch.nn.Parameter:
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape},  Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_gpt2_tf_params(tf_checkpoint_path: str, settings: dict[str, any]):
    # Initialize parameters dictionary with empty blocks for each layer
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    for name, _ in tf.train.list_variables(tf_checkpoint_path):
        # Load the variable and remove singleton dimensions
        variable_array = np.squeeze(tf.train.load_variable(tf_checkpoint_path, name))

        # Process the variable name to extract relevant parts
        variable_name_parts = name.split("/")[1:]  # Skip the 'model/' prefix

        # Identify the target dictionary for the variable
        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        # Recursively access or create nested dictionaries
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        # Assign the variable array to the last key
        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    return params


def load_gpt2(tf_checkpoint_path):
    with open(
        os.path.join(tf_checkpoint_path, "hparams.json"), "r", encoding="utf-8"
    ) as f:
        settings = json.load(f)

    params = load_gpt2_tf_params(tf_checkpoint_path, settings)

    config = GPTConfig(
        vocab_size=settings["n_vocab"],
        context_length=settings["n_ctx"],
        embedding_dim=settings["n_embd"],
        n_heads=settings["n_head"],
        n_layers=settings["n_layer"],
        qkv_bias=True,
    )
    model = GPTModel(config)

    model.position_embedding.weight = assign(
        model.position_embedding.weight, params["wpe"]
    )
    model.token_embedding.weight = assign(model.token_embedding.weight, params["wte"])

    for b, block in enumerate(params["blocks"]):
        trf_block: TransformerBlock = model.transformer_block[b]

        # Layer Norm 1
        trf_block.layer_norm1.scale = assign(
            trf_block.layer_norm1.scale, block["ln_1"]["g"]
        )
        trf_block.layer_norm1.shift = assign(
            trf_block.layer_norm1.shift, block["ln_1"]["b"]
        )

        # Attention
        attn = trf_block.attention

        q_w, k_w, v_w = np.split(block["attn"]["c_attn"]["w"], 3, axis=-1)
        attn.W_query.weight = assign(attn.W_query.weight, q_w.T)
        attn.W_key.weight = assign(attn.W_key.weight, k_w.T)
        attn.W_value.weight = assign(attn.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(block["attn"]["c_attn"]["b"], 3, axis=-1)
        attn.W_query.bias = assign(attn.W_query.bias, q_b)
        attn.W_key.bias = assign(attn.W_key.bias, k_b)
        attn.W_value.bias = assign(attn.W_value.bias, v_b)

        attn.out_proj.weight = assign(
            attn.out_proj.weight, block["attn"]["c_proj"]["w"].T
        )
        attn.out_proj.bias = assign(attn.out_proj.bias, block["attn"]["c_proj"]["b"])

        # Layer Norm 2
        trf_block.layer_norm2.scale = assign(
            trf_block.layer_norm2.scale, block["ln_2"]["g"]
        )
        trf_block.layer_norm2.shift = assign(
            trf_block.layer_norm2.shift, block["ln_2"]["b"]
        )

        # FFN
        trf_block.ffn.layers[0].weight = assign(
            trf_block.ffn.layers[0].weight, block["mlp"]["c_fc"]["w"].T
        )
        trf_block.ffn.layers[0].bias = assign(
            trf_block.ffn.layers[0].bias, block["mlp"]["c_fc"]["b"]
        )
        trf_block.ffn.layers[2].weight = assign(
            trf_block.ffn.layers[2].weight, block["mlp"]["c_proj"]["w"].T
        )
        trf_block.ffn.layers[2].bias = assign(
            trf_block.ffn.layers[2].bias, block["mlp"]["c_proj"]["b"]
        )

    # Final Norm
    model.final_norm.scale = assign(model.final_norm.scale, params["g"])
    model.final_norm.shift = assign(model.final_norm.shift, params["b"])

    # Output Head (Weight tied with token embedding on GPT2)
    model.out_head.weight = assign(model.out_head.weight, params["wte"])

    return model, config
