"""Shared MLP classification heads."""

from collections.abc import Sequence

import torch
import torch.nn as nn


def build_head_layers(in_dim: int, out_dim: int, dropout: float, norm_act: str) -> list[nn.Module]:
    """Create [Linear, activation (+ optional LayerNorm), Dropout] layers for one MLP block."""
    if norm_act == "relu":
        return [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
    if norm_act == "softplus":
        return [nn.Linear(in_dim, out_dim), nn.Softplus(), nn.Dropout(dropout)]
    if norm_act == "ln_silu":
        return [nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.SiLU(), nn.Dropout(dropout)]
    raise ValueError(f"Unsupported head_norm_act '{norm_act}'. Choose 'relu', 'softplus', or 'ln_silu'.")


def resolve_hidden_dims(
    ffn_hidden_dim: int | tuple[int, ...] | list[int],
    ffn_num_layers: int,
) -> tuple[int, ...]:
    """Turn hidden-dim config (int or tuple/list) + layer count into a tuple of layer widths."""
    if isinstance(ffn_hidden_dim, (tuple, list)):
        return () if ffn_num_layers == 0 else tuple(int(dim) for dim in ffn_hidden_dim)
    if ffn_num_layers <= 0 or int(ffn_hidden_dim) <= 0:
        return ()
    return tuple(int(ffn_hidden_dim) for _ in range(ffn_num_layers))


class StandardMLPHead(nn.Module):
    """Multi-layer MLP classification head mapping molecule embeddings to `n_tasks` logits."""

    def __init__(
        self,
        input_dim: int,
        n_tasks: int,
        hidden_dims: tuple[int, ...],
        dropout: float = 0.0,
        norm_act: str = "relu",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Sequential(*build_head_layers(prev_dim, hidden_dim, dropout, norm_act)))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, n_tasks))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TaskGroupBranchedHead(nn.Module):
    """Shared trunk splitting into Tox21 (12), CYP450 (5), and hERG (1) prediction branches."""

    def __init__(
        self,
        input_dim: int,
        n_tasks: int = 18,
        trunk_dim: int = 512,
        branch_dim: int = 256,
        dropout: float = 0.2,
        branch_dropouts: Sequence[float] | None = None,
        norm_act: str = "relu",
        group_sizes: tuple[int, ...] = (12, 5, 1),
        min_herg_dim: int = 128,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(*build_head_layers(input_dim, trunk_dim, dropout, norm_act))

        # Smaller hidden width for the single-task hERG branch than multi-task Tox21/CYP450.
        branch_dims = (branch_dim, branch_dim, max(branch_dim // 2, min_herg_dim))
        dropouts = branch_dropouts if branch_dropouts is not None else [dropout] * len(group_sizes)

        self.branches = nn.ModuleList()
        for out_tasks, hidden_dim, branch_dropout in zip(group_sizes, branch_dims, dropouts):
            layers = build_head_layers(trunk_dim, hidden_dim, float(branch_dropout), norm_act)
            layers.append(nn.Linear(hidden_dim, out_tasks))
            self.branches.append(nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.trunk(x)
        return torch.cat([branch(shared) for branch in self.branches], dim=-1)
