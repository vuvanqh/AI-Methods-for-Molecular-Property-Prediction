"""CheMeleon model wrapper."""

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from chemprop.data import BatchMolGraph, MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BinaryClassificationFFN, BondMessagePassing, MeanAggregation
from rdkit import Chem
from torch import nn

from ..config import (
    CHECKPOINT_PATH,
    CYP450,
    HERG,
    TASKS_NUMBER,
    TOX_21,
    TRAIN_MEAN_BASELINES_PATH,
)
from ..exceptions import ModelInferenceError
from .gnn_interface import GNNPredictor


class TaskGroupBranchedMLP(nn.Module):
    """
    Best multi-task prediction head (`2048 -> 1024 -> {512->12, 512->5, 256->1}`).

    Shared 1024-dim trunk splits into three task-group branches for `TASKS`:
    12 Tox21, 5 CYP450, and 1 hERG.
    """

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1024, 512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, len(TOX_21)),
                ),
                nn.Sequential(
                    nn.Linear(1024, 512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, len(CYP450)),
                ),
                nn.Sequential(
                    nn.Linear(1024, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, len(HERG)),
                ),
            ]
        )

    def forward(self, molecule_embeddings: torch.Tensor) -> torch.Tensor:
        trunk_features = self.trunk(molecule_embeddings)
        # concatenate along the last dim to get [B, num_tasks]
        return torch.cat([branch(trunk_features) for branch in self.branches], dim=-1)


def load_train_mean_baselines(
    baselines_path: Path = TRAIN_MEAN_BASELINES_PATH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load training-set mean `(atom_mean [72], bond_mean [14])` baseline vectors for Input IG."""
    data = json.loads(Path(baselines_path).read_text(encoding="utf-8"))
    atom_mean = torch.tensor(data["atom_mean"], dtype=torch.float32)
    bond_mean = torch.tensor(data["bond_mean"], dtype=torch.float32)
    return atom_mean, bond_mean


class CheMeleon(GNNPredictor):
    """Trained 6-layer 2048-dim CheMeleon D-MPNN wrapper for production inference and Input IG."""

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        thresholds: Sequence[float],
        checkpoint_path: Path | None = CHECKPOINT_PATH,
    ) -> None:
        if n_tasks <= 0:
            raise ValueError(f"n_tasks must be positive, got {n_tasks}")
        if len(thresholds) != n_tasks:
            raise ValueError(
                f"thresholds length ({len(thresholds)}) must match n_tasks ({n_tasks})"
            )
        if n_tasks != TASKS_NUMBER:
            raise ValueError(
                f"CheMeleon TaskGroupBranchedMLP requires n_tasks={TASKS_NUMBER}, got {n_tasks}"
            )

        self.device = device
        self.thresholds = torch.tensor(
            thresholds, dtype=torch.float32, device=self.device
        )
        self.n_tasks = n_tasks
        self.featurizer = SimpleMoleculeMolGraphFeaturizer()

        # CheMeleon architecture
        mp = BondMessagePassing(d_h=2048, depth=6)
        agg = MeanAggregation()
        ffn = BinaryClassificationFFN(n_tasks=self.n_tasks, input_dim=2048)
        ffn.ffn = TaskGroupBranchedMLP()
        self.model = MPNN(mp, agg, ffn, batch_norm=False)

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)
        self.model.eval()
        self.model = self.model.to(self.device)

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """Load trained CheMeleon weights."""
        checkpoint_file = Path(checkpoint_path)
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

        state_dict = torch.load(
            checkpoint_file, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict, strict=True)

    def build_mol_graph(self, mol: Chem.Mol) -> MolGraph:
        """Convert one RDKit molecule into a Chemprop MolGraph.
        https://chemprop.readthedocs.io/en/latest/tutorial/python/featurizers/molgraph_molecule_featurizer.html
        """
        if mol is None:
            raise ModelInferenceError(
                "Cannot run CheMeleon prediction on None molecule."
            )
        num_atoms = mol.GetNumAtoms()
        if num_atoms == 0:
            raise ModelInferenceError("Molecule contains 0 atoms.")

        mol_graph = self.featurizer(mol)
        if mol_graph is None:
            raise ModelInferenceError("Failed to featurize molecule into MolGraph.")

        atom_features = torch.as_tensor(mol_graph.V, dtype=torch.float32)
        bond_features = torch.as_tensor(mol_graph.E, dtype=torch.float32)
        if atom_features.ndim != 2 or atom_features.shape[0] != num_atoms:
            raise ModelInferenceError(
                f"Expected 2D atom features [{num_atoms}, F_v], got shape {list(atom_features.shape)}"
            )
        if bond_features.ndim != 2:
            raise ModelInferenceError(
                f"Expected 2D bond features [E, F_e], got shape {list(bond_features.shape)}"
            )
        if (
            not torch.isfinite(atom_features).all()
            or not torch.isfinite(bond_features).all()
        ):
            raise ModelInferenceError(
                "NaN or Inf values detected in input graph features."
            )

        return mol_graph

    def build_batch_mol_graph(self, mol_graphs: Sequence[MolGraph]) -> BatchMolGraph:
        """Batch MolGraphs into a Chemprop BatchMolGraph.
        https://chemprop.readthedocs.io/en/latest/tutorial/python/featurizers/molgraph_molecule_featurizer.html
        """
        batch_graph = BatchMolGraph(list(mol_graphs))
        batch_graph.to(self.device)
        return batch_graph

    def get_embeddings(self, batch_graph: BatchMolGraph) -> torch.Tensor:
        """Generate atom embeddings with Chemprop message passing.
        https://chemprop.readthedocs.io/en/latest/autoapi/chemprop/nn/message_passing/index.html
        """
        return self.model.message_passing(batch_graph)

    def forward_from_embeddings(
        self,
        atom_embeddings: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Chemprop forward pass from atom embeddings to prediction logits."""
        molecule_embeddings = self.model.agg(atom_embeddings, batch)
        molecule_embeddings = self.model.bn(molecule_embeddings)
        logits = self.model.predictor.ffn(molecule_embeddings)
        return logits

    def forward(self, batch_graph: BatchMolGraph) -> torch.Tensor:
        """Full forward pass from BatchMolGraph to logits `[batch_size, 18]`."""
        atom_embeddings = self.get_embeddings(batch_graph)
        return self.forward_from_embeddings(atom_embeddings, batch_graph.batch)

    def predict(self, mol: Chem.Mol) -> dict[str, torch.Tensor]:
        """Predict probabilities and thresholded binary predictions for one RDKit molecule."""
        mol_graph = self.build_mol_graph(mol)
        batch_graph = self.build_batch_mol_graph([mol_graph])

        with torch.no_grad():
            logits = self.forward(batch_graph)

        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != self.n_tasks:
            raise ModelInferenceError(
                f"Expected logits of shape [1, {self.n_tasks}], got {list(logits.shape)}"
            )
        if not torch.isfinite(logits).all():
            raise ModelInferenceError("NaN or Inf detected in model output logits.")

        probabilities = logits.sigmoid().squeeze(0)
        predictions = (probabilities > self.thresholds).int()

        if probabilities.shape[0] != self.n_tasks:
            raise ModelInferenceError(
                f"Expected {self.n_tasks} probabilities, got {probabilities.shape[0]}"
            )

        return {
            "probabilities": probabilities,
            "predictions": predictions,
        }
