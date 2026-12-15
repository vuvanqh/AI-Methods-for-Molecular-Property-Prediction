"""
Molecular graph featurizer and DataLoader for MolCLR and SNAP GINE models.

Atom and bond feature vocabularies are adapted from MolCLR and SNAP pretrained official repositories.
"""

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdchem import BondDir, BondType, ChiralType
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# Note: x_embedding2 in the pretrained checkpoints has shape (3, 300), so rare
# CHI_OTHER are exluded and mapped to CHI_UNSPECIFIED (crash prevention)
ATOM_LIST = list(range(1, 119))
CHIRALITY_LIST = [
    ChiralType.CHI_UNSPECIFIED,
    ChiralType.CHI_TETRAHEDRAL_CW,
    ChiralType.CHI_TETRAHEDRAL_CCW,
]
BOND_LIST = [
    BondType.SINGLE,
    BondType.DOUBLE,
    BondType.TRIPLE,
    BondType.AROMATIC,
]
BONDDIR_LIST = [
    BondDir.NONE,
    BondDir.ENDUPRIGHT,
    BondDir.ENDDOWNRIGHT,
]
NUM_BOND_FEATURES = 2


def smiles_to_gine_graph(smiles: str, add_hs: bool = True) -> Data:
    """Convert one SMILES string into a PyTorch Geometric `Data` graph.

    Uses explicit hydrogens (`add_hs=True`) for MolCLR and heavy atoms only (`add_hs=False`)
    for SNAP, matching each official repository for the pretrained checkpoints.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    if add_hs:
        mol = Chem.AddHs(mol)

    atom_features = [
        (
            ATOM_LIST.index(atom.GetAtomicNum()),
            CHIRALITY_LIST.index(atom.GetChiralTag()) if atom.GetChiralTag() in CHIRALITY_LIST else 0,
        )
        for atom in mol.GetAtoms()
    ]
    x = torch.tensor(atom_features, dtype=torch.long)

    if mol.GetNumBonds() > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            edge_feature = (BOND_LIST.index(bond.GetBondType()), BONDDIR_LIST.index(bond.GetBondDir()))
            edges_list.append((begin_idx, end_idx))
            edge_features_list.append(edge_feature)
            edges_list.append((end_idx, begin_idx))
            edge_features_list.append(edge_feature)
        edge_index = torch.tensor(edges_list, dtype=torch.long).t()
        edge_attr = torch.tensor(edge_features_list, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, NUM_BOND_FEATURES), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_gine_loader(
    df: pd.DataFrame,
    tasks: list[str],
    batch_size: int = 64,
    shuffle: bool = False,
    add_hs: bool = True,
) -> DataLoader:
    """Build PyTorch Geometric DataLoader for MolCLR and SNAP models."""
    labels = torch.tensor(df[tasks].to_numpy(dtype="float32"))
    data_list = []
    for smiles, label_row in zip(df["smiles"], labels):
        data = smiles_to_gine_graph(smiles, add_hs=add_hs)
        # Store with shape [1, num_tasks] so PyG stacks batches into [batch_size, num_tasks]
        # to match the train logic
        data.Y = label_row.unsqueeze(0)
        data_list.append(data)
    return DataLoader(data_list, batch_size=batch_size, shuffle=shuffle)
