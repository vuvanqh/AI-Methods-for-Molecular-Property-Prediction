"""Graph masking utilities (`MolGraph -> MolGraph`) for Atom Occlusion, SME"""

from collections.abc import Iterable

import numpy as np
from chemprop.data import MolGraph


def build_induced_subgraph(
    mol_graph: MolGraph,
    keep_atom_indices: Iterable[int],
) -> MolGraph:
    """Remove dropped atoms and their bonds in `MolGraph` arrays.

    Editing `MolGraph` tensors (rather than deleting atoms from an RDKit `Mol`) prevents
    creation of new functional groups in the moelcule, sometimes invalid.

    When no atoms remain, returns a 1-atom all-zero graph (`V = 0`, 0 bonds), 
    which evaluates the zero-information prediction.
    https://chemprop.readthedocs.io/en/latest/_modules/chemprop/data/molgraph.html
    """
    # MolGraph shapes: V: [N, d_v], E: [E, d_e], edge_index: [2, E], rev_edge_index: [E].
    kept_atom_indices = sorted(set(keep_atom_indices))  # [N_kept] old atom indices
    if not kept_atom_indices:
        return MolGraph(
            V=np.zeros((1, mol_graph.V.shape[1]), dtype=np.float32),
            E=np.zeros((0, mol_graph.E.shape[1]), dtype=np.float32),
            edge_index=np.zeros((2, 0), dtype=np.int64),
            rev_edge_index=np.zeros((0,), dtype=np.int64),
        )

    kept_atom_features = mol_graph.V[kept_atom_indices]  # [N_kept, d_v]

    # Map each old atom index -> new index in [0, N_kept), or -1 if dropped.
    old_to_new_atom_idx = np.full(mol_graph.V.shape[0], -1, dtype=np.int64)  # [N]
    old_to_new_atom_idx[kept_atom_indices] = np.arange(len(kept_atom_indices), dtype=np.int64)

    # Keep only directed edges whose source and target atoms are both kept.
    edge_source_atom_indices = mol_graph.edge_index[0]  # [E]: source atom index per edge
    edge_target_atom_indices = mol_graph.edge_index[1]  # [E]: target atom index per edge
    kept_edge_indices = np.flatnonzero(
        (old_to_new_atom_idx[edge_source_atom_indices] >= 0)
        & (old_to_new_atom_idx[edge_target_atom_indices] >= 0)
    )  # [E_kept] old edge indices
    if len(kept_edge_indices) == 0:
        return MolGraph(
            V=kept_atom_features,
            E=np.zeros((0, mol_graph.E.shape[1]), dtype=np.float32),
            edge_index=np.zeros((2, 0), dtype=np.int64),
            rev_edge_index=np.zeros((0,), dtype=np.int64),
        )

    # extract kept bond features and remap edge endpoints from old -> new atom indices.
    kept_bond_features = mol_graph.E[kept_edge_indices]  # [E_kept, d_e]

    kept_edge_old_sources = edge_source_atom_indices[kept_edge_indices]  # [E_kept]
    kept_edge_old_targets = edge_target_atom_indices[kept_edge_indices]  # [E_kept]
    kept_edge_new_sources = old_to_new_atom_idx[kept_edge_old_sources]   # [E_kept]
    kept_edge_new_targets = old_to_new_atom_idx[kept_edge_old_targets]   # [E_kept]
    remapped_edge_index = np.vstack((kept_edge_new_sources, kept_edge_new_targets))  # [2, E_kept]

    # Map each old edge index -> new index in [0, E_kept), or -1 if dropped.
    old_to_new_edge_idx = np.full(mol_graph.E.shape[0], -1, dtype=np.int64)  # [E]
    old_to_new_edge_idx[kept_edge_indices] = np.arange(len(kept_edge_indices), dtype=np.int64)

    # Remap each kept edge's reverse-edge partner from old -> new edge indices.
    kept_old_rev_edge_indices = mol_graph.rev_edge_index[kept_edge_indices]  # [E_kept]
    remapped_rev_edge_index = old_to_new_edge_idx[kept_old_rev_edge_indices]  # [E_kept]

    return MolGraph(
        V=kept_atom_features,
        E=kept_bond_features,
        edge_index=remapped_edge_index,
        rev_edge_index=remapped_rev_edge_index,
    )


def build_feature_zeroed_graph(
    mol_graph: MolGraph,
    drop_atom_indices: Iterable[int],
) -> MolGraph:
    """Zero out dropped atoms and their bonds."""
    zeroed_atom_features = mol_graph.V.copy()  # [N, d_v]
    zeroed_bond_features = mol_graph.E.copy()  # [E, d_e]

    dropped_atom_indices = sorted(set(drop_atom_indices))
    if dropped_atom_indices:
        drop_atom_mask = np.zeros(mol_graph.V.shape[0], dtype=bool)  # [N]
        drop_atom_mask[dropped_atom_indices] = True
        zeroed_atom_features[drop_atom_mask] = 0.0

        # Zero every directed bond touching any dropped atom (edge_index shape is [2, E]).
        if mol_graph.edge_index.shape[1] > 0:
            edge_source_atom_indices = mol_graph.edge_index[0]  # [E]
            edge_target_atom_indices = mol_graph.edge_index[1]  # [E]
            incident_edge_mask = (
                drop_atom_mask[edge_source_atom_indices]
                | drop_atom_mask[edge_target_atom_indices]
            )  # [E]
            zeroed_bond_features[incident_edge_mask] = 0.0

    return MolGraph(
        V=zeroed_atom_features,
        E=zeroed_bond_features,
        edge_index=mol_graph.edge_index.copy(),
        rev_edge_index=mol_graph.rev_edge_index.copy(),
    )
