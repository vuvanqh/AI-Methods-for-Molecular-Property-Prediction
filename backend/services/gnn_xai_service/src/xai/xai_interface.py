from abc import ABC, abstractmethod

from rdkit import Chem


class XAIExplainer(ABC):
    """Abstract interface for atom-level XAI attribution explainers."""

    @abstractmethod
    def explain(
        self,
        mol: Chem.Mol,
        num_targets: int,
    ) -> list[list[float]]:
        """Calculate atom-level attribution scores `[target_index][atom_index]` for all model targets."""
