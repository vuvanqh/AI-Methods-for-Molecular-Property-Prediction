"""CheMeleon: a pretrained D-MPNN molecular encoder, and the representation extractor for it.

CheMeleon (Burns, Zalte & Green, arXiv:2506.15792) is Chemprop's directed bond-level message-passing
network pretrained on 1M PubChem molecules against their computed Mordred descriptors --- 8.7M parameters,
2048 dimensions. Messages travel along *bonds* rather than being aggregated at atoms, which is what makes
it a genuinely different architecture from the GIN next door and not just different weights.

Like the GIN it is a 2D graph model: no conformer generation, so CPU inference is fast and deterministic.

The checkpoint is the released `{hyper_parameters, state_dict}` pair, and `finetune_embeddings.py` saves
fine-tuned weights back in that same shape, so one loader reads both.
"""

import sys
import types
import urllib.request
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem

from ..config import chemeleonSettings
from ..morgan_fingerprint_helper import get_canonical_smiles

# chemprop imports cuik_molmaker at module scope for its Cuikmolmaker* featurizers. That wheel ships a
# cp314 extension and publishes no 3.15 build, so on this interpreter the import dies looking for
# python314.dll. SimpleMoleculeMolGraphFeaturizer --- the only featurizer used here --- never calls into
# it, so a stub lets the rest of chemprop import normally.
# shortcut: remove once cuik-molmaker-pin ships a cp315 wheel, then `import chemprop` works unaided.
sys.modules.setdefault("cuik_molmaker", types.ModuleType("cuik_molmaker"))


@cache
def _chemprop() -> SimpleNamespace:
    """chemprop on first use: it pulls in lightning, too slow to pay for at app startup."""
    from chemprop import featurizers, nn
    from chemprop.data import BatchMolGraph

    return SimpleNamespace(nn=nn, BatchMolGraph=BatchMolGraph, featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())


def weights_path() -> Path:
    """The released CheMeleon weights, downloaded into the cache directory on first use."""
    path = Path(chemeleonSettings.weights_dir) / "chemeleon_mp.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading pretrained CheMeleon weights: {chemeleonSettings.weights_url}")
        urllib.request.urlretrieve(chemeleonSettings.weights_url, path)  # noqa: S310 - fixed https URL from settings
    return path


def featurize(smiles: str):
    """SMILES -> a chemprop MolGraph, or None if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return _chemprop().featurizer(mol)


def _canonical(smiles: str) -> str | None:
    """Canonical form, or None when it is not a molecule at all.

    `get_canonical_smiles` raises on junk input rather than returning None, and an embedder asked for a
    batch must not lose the whole batch to one bad row.
    """
    try:
        return get_canonical_smiles(smiles) or smiles
    except ValueError:
        return None


def collate(graphs: list, device: str | torch.device | None = None):
    """MolGraphs -> one BatchMolGraph, moved to `device`. `.batch` maps each atom to its molecule."""
    batch = _chemprop().BatchMolGraph(list(graphs))
    if device is not None:
        batch.to(device)  # in place
    return batch


def build_encoder(checkpoint: str | None = None) -> tuple[torch.nn.Module, torch.nn.Module, dict]:
    """(message passing, aggregation, hyper_parameters) from a fine-tuned checkpoint, else pretrained.

    The architecture comes out of the checkpoint's own `hyper_parameters`, so there is no second copy of
    d_h / depth in settings to drift out of step with the weights.
    """
    source = Path(checkpoint) if checkpoint else weights_path()
    blob = torch.load(source, map_location="cpu", weights_only=True)
    if not {"hyper_parameters", "state_dict"} <= blob.keys():
        raise ValueError(f"{source} is not a CheMeleon checkpoint: expected hyper_parameters + state_dict")
    nn = _chemprop().nn
    message_passing = nn.BondMessagePassing(**blob["hyper_parameters"])
    message_passing.load_state_dict(blob["state_dict"])  # strict: a partial load would silently un-pretrain it
    return message_passing, nn.MeanAggregation(), dict(blob["hyper_parameters"])


class ChemeleonRepr:
    """Inference wrapper for pretrained/fine-tuned CheMeleon, mirroring GINRepr's `get_repr` interface."""

    def __init__(
        self,
        pretrained_model_path: str | None = None,
        batch_size: int = chemeleonSettings.batch_size,
        use_cuda: bool = False,
    ):
        self.batch_size = batch_size
        self.device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        message_passing, aggregation, _ = build_encoder(pretrained_model_path)
        self.message_passing = message_passing.to(self.device).eval()
        self.aggregation = aggregation
        self.emb_dim = int(message_passing.output_dim)

    def get_repr(self, smiles: list[str]) -> np.ndarray:
        out = np.zeros((len(smiles), self.emb_dim), dtype=np.float32)
        for start in range(0, len(smiles), self.batch_size):
            graphs = []
            for index, raw in enumerate(smiles[start : start + self.batch_size], start):
                canonical = _canonical(raw)
                graph = featurize(canonical) if canonical is not None else None
                if graph is not None:
                    graphs.append((index, graph))
            if not graphs:
                continue  # an unparseable molecule keeps its zero row, as GINRepr does
            batch = collate([g for _, g in graphs], self.device)
            with torch.no_grad():
                vectors = self.aggregation(self.message_passing(batch), batch.batch).cpu().numpy()
            for position, (index, _) in enumerate(graphs):
                out[index] = vectors[position]
        return out
