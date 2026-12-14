"""Pretrained molecular GIN/GINE backbone and representation extractor (Hu et al.,
"Strategies for Pre-training Graph Neural Networks").

The molecule is embedded as a 2D graph (atoms = nodes, bonds = edges) with no 3D conformer
generation, making CPU inference fast, deterministic, and strictly permutation-invariant.

The checkpoint is the released `chem/model_gin/*.pth` state dict: 5 GINE layers, 300 dimensions,
atom type + chirality node embeddings and bond type + direction edge embeddings. Parameter names
and featurisation match the released checkpoints exactly.
"""

from pathlib import Path
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from torch import nn

from ..config import ginSettings
from ..morgan_fingerprint_helper import get_canonical_smiles

# sizes are fixed by the released weights, not free parameters
NUM_ATOM_TYPE = 120  # 119 elements + a mask token the pretraining used
NUM_CHIRALITY = 3
NUM_BOND_TYPE = 6  # 4 real bond types + a self-loop type + a mask token
NUM_BOND_DIRECTION = 3
SELF_LOOP_BOND_TYPE = 4

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_DIRS = [
    Chem.rdchem.BondDir.NONE,
    Chem.rdchem.BondDir.ENDUPRIGHT,
    Chem.rdchem.BondDir.ENDDOWNRIGHT,
]
CHIRALITY = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]


class GINConv(nn.Module):
    """One GIN layer with edge features (GINE), matching the released weights' parameter names."""

    def __init__(self, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim), nn.ReLU(), nn.Linear(2 * emb_dim, emb_dim)
        )
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ):
        # every node also sends to itself, tagged with a bond type reserved for the purpose
        loops = torch.arange(x.size(0), device=x.device)
        edge_index = torch.cat([edge_index, loops.repeat(2, 1)], dim=1)
        loop_attr = torch.zeros(x.size(0), 2, dtype=torch.long, device=x.device)
        loop_attr[:, 0] = SELF_LOOP_BOND_TYPE
        edge_attr = torch.cat([edge_attr, loop_attr], dim=0)

        messages = (
            x[edge_index[0]]
            + self.edge_embedding1(edge_attr[:, 0])
            + self.edge_embedding2(edge_attr[:, 1])
        )
        aggregated = torch.zeros_like(x).index_add_(0, edge_index[1], messages)
        return self.mlp(aggregated)


class GIN(nn.Module):
    """The pretrained backbone. Parameter names must match the checkpoint exactly."""

    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        self.num_layer = num_layer
        self.x_embedding1 = nn.Embedding(NUM_ATOM_TYPE, emb_dim)
        self.x_embedding2 = nn.Embedding(NUM_CHIRALITY, emb_dim)
        self.gnns = nn.ModuleList([GINConv(emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)]
        )

    def forward(self, x, edge_index, edge_attr):
        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        for layer in range(self.num_layer):
            h = self.batch_norms[layer](self.gnns[layer](h, edge_index, edge_attr))
            if layer < self.num_layer - 1:
                h = F.relu(h)
        return h


def featurize(smiles: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """SMILES -> (node features, edge index, edge features), or None if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    nodes = [
        [
            atom.GetAtomicNum() - 1,  # the pretraining indexed elements from 1
            # CHI_OTHER is outside the released embedding, so it falls back to the last slot
            min(
                CHIRALITY.index(atom.GetChiralTag())
                if atom.GetChiralTag() in CHIRALITY
                else 0,
                2,
            ),
        ]
        for atom in mol.GetAtoms()
    ]
    edges, edge_features = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = [
            BOND_TYPES.index(bond.GetBondType())
            if bond.GetBondType() in BOND_TYPES
            else 0,
            BOND_DIRS.index(bond.GetBondDir()) if bond.GetBondDir() in BOND_DIRS else 0,
        ]
        edges += [[i, j], [j, i]]  # undirected, so both directions carry a message
        edge_features += [feature, feature]
    return (
        torch.tensor(nodes, dtype=torch.long),
        torch.tensor(edges, dtype=torch.long).t().reshape(2, -1),
        torch.tensor(edge_features, dtype=torch.long).reshape(-1, 2),
    )


def weights_path(pretrained: str) -> Path:
    """The released checkpoint for `pretrained`, downloaded into the cache directory on first use."""
    path = Path(ginSettings.weights_dir) / f"{pretrained}.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = ginSettings.weights_url.format(name=pretrained)
        print(f"downloading pretrained GIN weights: {url}")
        urllib.request.urlretrieve(url, path)
    return path


class GINRepr:
    """Inference wrapper for pretrained/fine-tuned GIN, mirroring UniMolRepr's `get_repr` interface."""

    def __init__(
        self,
        pretrained: str = ginSettings.pretrained,
        pretrained_model_path: str | None = None,
        num_layer: int = ginSettings.num_layer,
        emb_dim: int = ginSettings.emb_dim,
        batch_size: int = ginSettings.batch_size,
        use_cuda: bool = False,
    ):
        self.emb_dim = emb_dim
        self.batch_size = batch_size
        self.device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"

        model = GIN(num_layer, emb_dim)
        source = (
            Path(pretrained_model_path)
            if pretrained_model_path
            else weights_path(pretrained)
        )
        state = torch.load(source, map_location="cpu", weights_only=True)
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(
                f"checkpoint {source} is missing {len(missing)} tensors: {missing[:4]}"
            )
        self.model = model.to(self.device).eval()

    def get_repr(self, smiles: list[str]) -> np.ndarray:
        out = np.zeros((len(smiles), self.emb_dim), dtype=np.float32)
        for start in range(0, len(smiles), self.batch_size):
            chunk = list(enumerate(smiles[start : start + self.batch_size], start))
            graphs = [(i, featurize(get_canonical_smiles(s) or s)) for i, s in chunk]
            graphs = [(i, g) for i, g in graphs if g is not None and g[0].numel()]
            if not graphs:
                continue
            # one big disconnected graph, with an offset per molecule, then mean-pool per molecule
            nodes, edges, features, batch, offset = [], [], [], [], 0
            for position, (x, edge_index, edge_attr) in enumerate(g for _, g in graphs):
                nodes.append(x)
                edges.append(edge_index + offset)
                features.append(edge_attr)
                batch.append(torch.full((x.size(0),), position, dtype=torch.long))
                offset += x.size(0)
            x = torch.cat(nodes).to(self.device)
            edge_index = torch.cat(edges, dim=1).to(self.device)
            edge_attr = torch.cat(features).to(self.device)
            batch_index = torch.cat(batch).to(self.device)
            with torch.no_grad():
                h = self.model(x, edge_index, edge_attr)
            pooled = torch.zeros(len(graphs), h.size(1), device=self.device).index_add_(
                0, batch_index, h
            )
            counts = torch.zeros(len(graphs), 1, device=self.device).index_add_(
                0, batch_index, torch.ones_like(batch_index, dtype=h.dtype).unsqueeze(1)
            )
            pooled = (pooled / counts.clamp(min=1)).float().cpu().numpy()
            for row, (i, _) in enumerate(graphs):
                out[i] = pooled[row]
        return out
