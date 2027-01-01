"""Emit synthetic Qwen3 logits on stdout with CPU PyTorch. No model files."""
import csv
import sys

import torch
from torch.nn import functional as F


HIDDEN, QUERY_HEADS, KV_HEADS, HEAD_DIM, MLP, VOCAB = 6, 4, 2, 4, 7, 9
TOKENS = [3, 1, 8, 3, 0]


def parameter(shape, salt, mean=0.0):
    index = torch.arange(torch.Size(shape).numel(), device="cpu")
    values = ((17 * index + 23 * salt + (index * index) % 29) % 31) - 15
    return (values.to(torch.float64) / 32 + mean).reshape(shape)


def norm(inputs, salt):
    inverse_rms = torch.rsqrt(inputs.square().mean(dim=-1, keepdim=True) + 1e-6)
    return inputs * inverse_rms * parameter((inputs.shape[-1],), salt, mean=1.0)


def rotate(inputs, angles):
    left, right = inputs.chunk(2, dim=-1)
    shifted = torch.cat((-right, left), dim=-1)
    return inputs * angles.cos() + shifted * angles.sin()


@torch.no_grad()
def oracle():
    # Compute frequencies in f32, as the Transformers model does for default RoPE.
    frequencies = 16.0 ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    angles = torch.outer(torch.arange(len(TOKENS), dtype=torch.float32), frequencies)
    angles = torch.cat((angles, angles), dim=-1)
    embedding = parameter((VOCAB, HIDDEN), 1)
    state = embedding[TOKENS]
    for salt in (10, 30):
        inputs = norm(state, salt)
        q = F.linear(inputs, parameter((QUERY_HEADS * HEAD_DIM, HIDDEN), salt + 1))
        k = F.linear(inputs, parameter((KV_HEADS * HEAD_DIM, HIDDEN), salt + 2))
        v = F.linear(inputs, parameter((KV_HEADS * HEAD_DIM, HIDDEN), salt + 3))
        q = norm(q.reshape(-1, QUERY_HEADS, HEAD_DIM), salt + 4).transpose(0, 1)
        k = norm(k.reshape(-1, KV_HEADS, HEAD_DIM), salt + 5).transpose(0, 1)
        v = v.reshape(-1, KV_HEADS, HEAD_DIM).transpose(0, 1)
        repeats = QUERY_HEADS // KV_HEADS
        attended = F.scaled_dot_product_attention(
            rotate(q, angles),
            rotate(k, angles).repeat_interleave(repeats, dim=0),
            v.repeat_interleave(repeats, dim=0),
            is_causal=True,
        )
        attended = attended.transpose(0, 1).reshape(len(TOKENS), -1)
        state = state + F.linear(attended, parameter((HIDDEN, QUERY_HEADS * HEAD_DIM), salt + 6))
        inputs = norm(state, salt + 7)
        gate = F.linear(inputs, parameter((MLP, HIDDEN), salt + 8))
        up = F.linear(inputs, parameter((MLP, HIDDEN), salt + 9))
        state = state + F.linear(F.silu(gate) * up, parameter((HIDDEN, MLP), salt + 10))
    return F.linear(norm(state, 2), embedding)


if __name__ == "__main__":
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for token, logits in zip(TOKENS, oracle().tolist()):
        writer.writerow([token, *(f"{value:.15g}" for value in logits)])
