from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import torch
from rdkit import Chem


class GNNPredictor(ABC):
    """Abstract interface for molecular Graph Neural Network predictors."""

    device: torch.device

    @abstractmethod
    def predict(self, mol: Chem.Mol) -> dict[str, torch.Tensor]:
        """Predict molecular properties (`probabilities`, `predictions`) for one RDKit molecule."""

    @abstractmethod
    def build_mol_graph(self, mol: Chem.Mol) -> Any:
        """Convert one RDKit molecule into a graph object exposing `.V`, `.E`, and `.edge_index`."""

    @abstractmethod
    def build_batch_mol_graph(self, mol_graphs: Sequence[Any]) -> Any:
        """Batch graph objects into a single batched graph moved to `self.device`."""

    @abstractmethod
    def forward(self, batch_graph: Any) -> torch.Tensor:
        """Compute differentiable task logits `[batch_size, n_tasks]` from a batched graph."""
