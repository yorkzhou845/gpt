#!/usr/bin/env python3

import numpy as np


def gelu(x):
    #tanh approx
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def softmax(x):
    #subtract max for stability
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def layer_norm(x, g, b, eps: float = 1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(variance + eps)  #mean 0 var 1
    return g * x + b  #gamma/beta scale+shift


def linear(x, w, b):  #[m,in] -> [m,out]
    return x @ w + b


def ffn(x, c_fc, c_proj):  #[n_seq,n_embd] -> [n_seq,n_embd]
    a = gelu(linear(x, **c_fc))  #up to 4*n_embd
    x = linear(a, **c_proj)  #back down to n_embd
    return x


def attention(q, k, v, mask):  #[n_q,d_k],[n_k,d_k],[n_k,d_v],[n_q,n_k] -> [n_q,d_v]
    return softmax(q @ k.T / np.sqrt(q.shape[-1]) + mask) @ v


def mha(x, c_attn, c_proj, n_head):  #[n_seq,n_embd] -> [n_seq,n_embd]
    x = linear(x, **c_attn)  #qkv proj -> [n_seq,3*n_embd]
    qkv = np.split(x, 3, axis=-1)  #split q,k,v
    qkv_heads = list(map(lambda x: np.split(x, n_head, axis=-1), qkv))  #split heads
    causal_mask = (1 - np.tri(x.shape[0], dtype=x.dtype)) * -1e10  #hide future tokens
    out_heads = [attention(q, k, v, causal_mask) for q, k, v in zip(*qkv_heads)]  #attn per head
    x = np.hstack(out_heads)  #merge heads
    x = linear(x, **c_proj)  #out proj
    return x


def transformer_block(x, mlp, attn, ln_1, ln_2, n_head):  #[n_seq,n_embd] -> [n_seq,n_embd]
    x = x + mha(layer_norm(x, **ln_1), **attn, n_head=n_head)  #pre-norm attn + residual
    x = x + ffn(layer_norm(x, **ln_2), **mlp)  #pre-norm ffn + residual
    return x


def gpt2(inputs, wte, wpe, blocks, ln_f, n_head):  #[n_seq] -> [n_seq,n_vocab]
    x = wte[inputs] + wpe[range(len(inputs))]  #token + pos embeddings
    for block in blocks:
        x = transformer_block(x, **block, n_head=n_head)  #decoder stack
    x = layer_norm(x, **ln_f)  #final norm
    return x @ wte.T  #project to vocab, tied weights


def generate(inputs, params, n_head, n_tokens_to_generate):
    from tqdm import tqdm

    for _ in tqdm(range(n_tokens_to_generate), "generating"):  #autoregressive loop
        logits = gpt2(inputs, **params, n_head=n_head)  #forward pass
        next_id = np.argmax(logits[-1])  #greedy
        inputs.append(int(next_id))  #append prediction

    return inputs[len(inputs) - n_tokens_to_generate :]  #generated ids only


def main(prompt: str, n_tokens_to_generate: int = 40, model_size: str = "124M", models_dir: str = "models"):
    from utils import load_encoder_hparams_and_params

    encoder, hparams, params = load_encoder_hparams_and_params(model_size, models_dir)  #openai gpt-2 weights
    input_ids = encoder.encode(prompt)  #bpe encode
    assert len(input_ids) + n_tokens_to_generate < hparams["n_ctx"]  #ctx limit
    output_ids = generate(input_ids, params, hparams["n_head"], n_tokens_to_generate)
    output_text = encoder.decode(output_ids)  #ids -> text
    return output_text


if __name__ == "__main__":
    import fire

    fire.Fire(main)
