"""Inference-only replacements for the optional compiled extensions."""
import math
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads, cross_attn):
        super().__init__()
        if not cross_attn or embed_dim % num_heads:
            raise ValueError("Expected cross-attention with equal head sizes")
        self.heads = num_heads
        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wkv = nn.Linear(embed_dim, 2 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, x_kv):
        def split(t):
            return t.reshape(*t.shape[:-1], self.heads, -1).transpose(-3, -2)
        q = split(self.Wq(x))
        k, v = map(split, self.Wkv(x_kv).chunk(2, dim=-1))
        result = scaled_dot_product_attention(q, k, v)
        return self.out_proj(result.transpose(-3, -2).reshape_as(x))


def segment_csr(src, indptr, reduce):
    return torch.segment_reduce(src, reduce, offsets=indptr.long())


def fps(pos, batch, ratio, random_start=False):
    # The caller flattens equally sized point clouds in batch order.
    batches = int(batch[-1]) + 1
    points = pos.float().reshape(batches, -1, pos.shape[-1])
    n = points.size(1)
    rows = torch.arange(batches, device=pos.device)
    index = torch.randint(n, (batches,), device=pos.device) if random_start else torch.zeros_like(rows)
    nearest = points.new_full((batches, n), float("inf"))
    selected = []
    for _ in range(math.ceil(n * ratio)):
        selected.append(rows * n + index)
        delta = points - points[rows, index].unsqueeze(1)
        nearest = torch.minimum(nearest, delta.square().sum(-1))
        index = nearest.argmax(-1)
    return torch.stack(selected, dim=1).flatten()
