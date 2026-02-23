"""
tensor_parallel.py
------------------
Splits weight matrices across TP ranks to fit large layers on multiple GPUs.

Key pattern — Column + Row parallel pair:
  ColumnParallelLinear  →  no comm (each rank produces an output shard)
  RowParallelLinear     →  AllReduce (sums partial results across TP group)

This pairing means only ONE AllReduce per transformer block,
regardless of the number of linear layers inside it.

For MLP:        [B,T,H] → Col(H→4H) → GELU → Row(4H→H) + AllReduce
For Attention:  heads split across TP ranks, same Col/Row pattern for projections
"""

import math
import torch
import torch.nn as nn
import torch.distributed as dist

from process_groups import ProcessGroups


class ColumnParallelLinear(nn.Module):
    """
    Linear(in, out) with output features split across TP ranks.
    Rank r owns output columns [r * out/TP : (r+1) * out/TP].
    No communication — each rank computes its shard independently.
    """
    def __init__(self, in_features: int, out_features: int, pg: ProcessGroups):
        super().__init__()
        assert out_features % pg.tp_size == 0
        self.pg = pg
        self.linear = nn.Linear(in_features, out_features // pg.tp_size, bias=False)

    def forward(self, x):
        # [B, T, in] → [B, T, out/TP]  — no comm needed
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """
    Linear(in, out) with input features split across TP ranks.
    Each rank holds rows [r * in/TP : (r+1) * in/TP].
    Requires AllReduce to sum partial dot products across TP group.
    """
    def __init__(self, in_features: int, out_features: int, pg: ProcessGroups):
        super().__init__()
        assert in_features % pg.tp_size == 0
        self.pg = pg
        self.linear = nn.Linear(in_features // pg.tp_size, out_features, bias=False)

    def forward(self, x):
        # [B, T, in/TP] → partial [B, T, out]
        out = self.linear(x)
        # Sum partials across TP group → full [B, T, out]
        dist.all_reduce(out, group=self.pg.tp_group)
        return out


class TensorParallelMLP(nn.Module):
    """
    FFN with tensor parallelism. One AllReduce per forward pass.

    Single GPU:  Linear(H, 4H) → GELU → Linear(4H, H)
    With TP=2:   rank 0 owns first  2H of the expansion
                 rank 1 owns second 2H of the expansion
                 RowParallelLinear AllReduces to recover full H output
    """
    def __init__(self, hidden: int, pg: ProcessGroups):
        super().__init__()
        self.fc1 = ColumnParallelLinear(hidden, 4 * hidden, pg)
        self.act = nn.GELU()
        self.fc2 = RowParallelLinear(4 * hidden, hidden, pg)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TensorParallelAttention(nn.Module):
    """
    Multi-head attention with heads split across TP ranks.
    Each rank owns (n_head / TP) heads — no head is ever split across ranks.

    ColumnParallelLinear for QKV (no comm, each rank computes its heads).
    RowParallelLinear for output projection (AllReduce to merge head outputs).
    """
    def __init__(self, hidden: int, n_head: int, block_size: int, pg: ProcessGroups):
        super().__init__()
        assert n_head % pg.tp_size == 0
        self.pg             = pg
        self.n_head_local   = n_head // pg.tp_size
        self.head_dim       = hidden // n_head
        self.hidden_local   = hidden // pg.tp_size

        self.qkv  = ColumnParallelLinear(hidden, 3 * hidden, pg)
        self.proj = RowParallelLinear(hidden, hidden, pg)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
                  .view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.shape

        # [B, T, 3 * hidden/TP] — each rank computes its head subset
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.hidden_local, dim=2)

        def reshape(t):
            return t.view(B, T, self.n_head_local, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        y   = torch.softmax(att, dim=-1) @ v

        # Merge heads back, then AllReduce across TP group
        y = y.transpose(1, 2).contiguous().view(B, T, self.hidden_local)
        return self.proj(y)   # AllReduce happens inside RowParallelLinear
