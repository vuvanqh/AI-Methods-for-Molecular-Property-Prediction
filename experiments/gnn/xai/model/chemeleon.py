"""CheMeleon model wrapper with the final champion config, mirroring `backend/services/gnn_xai_service/src/gnn_models/chemprop.py`."""

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn
from chemprop.data import BatchMolGraph, MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BinaryClassificationFFN, BondMessagePassing, MeanAggregation
from rdkit import Chem

from model.config import ALL_TASKS, CYP450_TASKS, HERG_TASKS, TOX21_TASKS


def smiles_to_canonical_mol(smiles: str) -> Chem.Mol:
    """
    Convert SMILES -> RDKit Mol -> canonical SMILES -> RDKit Mol 
    to get the same Mol objects for the same molecules written in different ways.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: {smiles}")

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to re-parse canonical SMILES: {canonical_smiles}")

    return mol


class TaskGroupBranchedMLP(nn.Module):
    """
    Best multi-task prediction head (`2048 -> 1024 -> {512->12, 512->5, 256->1}`).

    Shared 1024-dim trunk splits into three task-group branches for `ALL_TASKS`:
    12 Tox21, 5 CYP450, and 1 hERG.
    """

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, len(TOX21_TASKS))
                ),
                nn.Sequential(
                    nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, len(CYP450_TASKS))
                ),
                nn.Sequential(
                    nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, len(HERG_TASKS))
                ),
            ]
        )

    def forward(self, molecule_embeddings: torch.Tensor) -> torch.Tensor:
        trunk_features = self.trunk(molecule_embeddings)
        # concatenate along the last dim to get [B, num_tasks]
        return torch.cat([branch(trunk_features) for branch in self.branches], dim=-1)


class CheMeleon(nn.Module):
    """CheMeleon model for XAI benchmarking - best model and config from GNN experiments."""

    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.n_tasks = len(ALL_TASKS)
        self.featurizer = SimpleMoleculeMolGraphFeaturizer()

        # Chemeleon architecture
        mp = BondMessagePassing(d_h=2048, depth=6)
        agg = MeanAggregation()
        ffn = BinaryClassificationFFN(n_tasks=self.n_tasks, input_dim=2048)
        ffn.ffn = TaskGroupBranchedMLP()
        self.model = MPNN(mp, agg, ffn, batch_norm=False)

        self.load_checkpoint(checkpoint_path)
        self.model.eval()
        self.model = self.model.to(self.device)

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """Load trained CheMeleon weights"""
        checkpoint_file = Path(checkpoint_path)
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

        state_dict = torch.load(checkpoint_file, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)

    def build_mol_graph(self, mol: Chem.Mol) -> MolGraph:
        """Convert one RDKit molecule into a Chemprop MolGraph.
        https://chemprop.readthedocs.io/en/latest/tutorial/python/featurizers/molgraph_molecule_featurizer.html
        """
        return self.featurizer(mol)

    def build_batch_mol_graph(self, mol_graphs: Sequence[MolGraph]) -> BatchMolGraph:
        """
        Batch MolGraphs into a Chemprop BatchMolGraph.
        https://chemprop.readthedocs.io/en/latest/tutorial/python/featurizers/molgraph_molecule_featurizer.html
        """
        batch_graph = BatchMolGraph(list(mol_graphs))
        batch_graph.to(self.device)
        return batch_graph

    def get_embeddings(self, batch_graph: BatchMolGraph) -> torch.Tensor:
        """
        Generate atom embeddings with Chemprop message passing.
        https://chemprop.readthedocs.io/en/latest/autoapi/chemprop/nn/message_passing/index.html
        """
        return self.model.message_passing(batch_graph)

    def forward_from_embeddings(
        self,
        atom_embeddings: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Chemprop forward pass from atom embeddings to prediction logits."""
        # aggregate from atom embeddings to molecule embeddings using BatchMolGraph.batch indices
        molecule_embeddings = self.model.agg(atom_embeddings, batch)
        molecule_embeddings = self.model.bn(molecule_embeddings)
        logits = self.model.predictor.ffn(molecule_embeddings)
        return logits

    def forward(self, batch_graph: BatchMolGraph) -> torch.Tensor:
        """Full forward pass from BatchMolGraph to logits `[batch_size, 18]`."""
        atom_embeddings = self.get_embeddings(batch_graph)
        return self.forward_from_embeddings(atom_embeddings, batch_graph.batch)

    
    def predict_mol_graphs(
        self,
        mol_graphs: Sequence[MolGraph],
        batch_size: int = 256,
    ) -> torch.Tensor:
        """
        Used by perturbation methods to evaluate different perturbations in one batch.
        """
        logit_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(mol_graphs), batch_size):
                batch_graph = self.build_batch_mol_graph(mol_graphs[start : start + batch_size])
                logit_chunks.append(self.forward(batch_graph))

        return torch.cat(logit_chunks, dim=0)
