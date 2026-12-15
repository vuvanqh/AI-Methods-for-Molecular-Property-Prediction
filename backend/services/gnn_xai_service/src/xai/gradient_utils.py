from collections.abc import Callable
from typing import Any

import torch

from ..gnn_models.gnn_interface import GNNPredictor


def make_input_forward_func(
    model: GNNPredictor,
    mol_graph: Any,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Wrap forward so Captum can pass 3D `(V, E)` tensors `[B, N, 72]` and `[B, 2M, 14]`.

    Chemprop's `BatchMolGraph` builds its tensors from NumPy arrays (which would break
    PyTorch autograd). Instead, we build a `BatchMolGraph` skeleton of `B` copies of
    `mol_graph` to get the shifted bond indices (`edge_index`, `rev_edge_index`, `batch`),
    then overwrite `V` and `E` with Captum's flattened differentiable tensors `[B*N, 72]`
    and `[B*2M, 14]` before calling `model.forward(batch_graph)`.
    """

    def forward_func(
        batched_atom_features: torch.Tensor,
        batched_bond_features: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = batched_atom_features.shape[0]
        batch_graph = model.build_batch_mol_graph([mol_graph] * batch_size)
        batch_graph.V = batched_atom_features.reshape(
            -1, batched_atom_features.shape[-1]
        )
        batch_graph.E = batched_bond_features.reshape(
            -1, batched_bond_features.shape[-1]
        )
        return model.forward(batch_graph)

    return forward_func


def project_edge_attributions_to_atoms(
    atom_attributions: torch.Tensor,
    bond_attributions: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Combine atom `[N, 72]` and directed-bond `[E, 14]` attributions into `[N]` scores.

    Chemprop stores each bond as two directed edges `(u -> v)` and `(v -> u)` -
    we are splitting each directed edge's summed attribution 50/50 onto `u` and `v`.
    """
    # reduce feature dim
    atom_scores = atom_attributions.sum(dim=-1)
    if bond_attributions.shape[0] > 0:
        # reduce feature dim
        bond_scores = bond_attributions.sum(dim=-1)
        atom_scores = atom_scores.clone()
        atom_scores.index_add_(0, edge_index[0], 0.5 * bond_scores)
        atom_scores.index_add_(0, edge_index[1], 0.5 * bond_scores)
    return atom_scores
