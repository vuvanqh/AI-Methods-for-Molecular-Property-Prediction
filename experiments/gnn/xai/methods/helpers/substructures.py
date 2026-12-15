"""RDKit substructure decomposition helpers for Substructure Mask Explanation (SME)."""

import os

from rdkit import Chem, RDConfig
from rdkit.Chem import FragmentCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold


def load_rdkit_functional_groups() -> list[tuple[Chem.Mol, list[int]]]:
    """Load RDKit's 39 built-in `FunctionalGroups.txt` SMARTS query patterns.

    Returns `(query_mol, real_atom_indices)` pairs where `*` wildcard attachment
    atoms are excluded from `real_atom_indices`.
    """
    functional_groups_path = os.path.join(RDConfig.RDDataDir, "FunctionalGroups.txt")
    if not os.path.exists(functional_groups_path):
        return []

    fragment_params = FragmentCatalog.FragCatParams(1, 6, functional_groups_path)
    patterns: list[tuple[Chem.Mol, list[int]]] = []

    for group_idx in range(fragment_params.GetNumFuncGroups()):
        # Copy each SMARTS pattern as a mol
        query_mol = Chem.Mol(fragment_params.GetFuncGroup(group_idx))
        # Save indices of real atoms only, skipping the leading "*" attachment point
        real_atom_indices = [
            atom.GetIdx()
            for atom in query_mol.GetAtoms()
            if atom.GetSmarts() != "*"
        ]
        if real_atom_indices:
            patterns.append((query_mol, real_atom_indices))

    return patterns


def extract_functional_group_substructures(mol: Chem.Mol) -> set[frozenset[int]]:
    """Find all atom-index sets matching RDKit's standard functional groups."""
    substructures: set[frozenset[int]] = set()
    for query_mol, real_atom_indices in load_rdkit_functional_groups():
        for match in mol.GetSubstructMatches(query_mol):
            matched_atoms = frozenset(match[query_idx] for query_idx in real_atom_indices)
            substructures.add(matched_atoms)
    return substructures


def extract_brics_fragments(mol: Chem.Mol) -> set[frozenset[int]]:
    """Split mol at BRICS bonds and return atom index sets."""
    num_atoms = mol.GetNumAtoms()
    # FragmentOnBRICSBonds appends dummy "*" atoms at indices >= num_atoms in the places of broken bonds,
    # so we filter them out
    fragmented_mol = Chem.FragmentOnBRICSBonds(mol)
    return {
        frozenset(atom_idx for atom_idx in fragment if atom_idx < num_atoms)
        for fragment in Chem.GetMolFrags(fragmented_mol)
    }


def extract_murcko_substructures(mol: Chem.Mol) -> set[frozenset[int]]:
    """Extract the Bemis-Murcko scaffold and its disconnected sidechains."""
    substructures: set[frozenset[int]] = set()

    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold_mol is not None and scaffold_mol.GetNumAtoms() > 0:
        scaffold_atoms = frozenset(mol.GetSubstructMatch(scaffold_mol))
        if scaffold_atoms:
            substructures.add(scaffold_atoms)

            # Cut bonds connecting the scaffold to non-scaffold atoms to extract fragments not in scaffolds
            boundary_bond_indices = [
                bond.GetIdx()
                for bond in mol.GetBonds()
                if (bond.GetBeginAtomIdx() in scaffold_atoms) != (bond.GetEndAtomIdx() in scaffold_atoms)
            ]
            fragmented_mol = (
                Chem.FragmentOnBonds(mol, boundary_bond_indices, addDummies=False)
                if boundary_bond_indices
                else mol
            )
            for fragment in Chem.GetMolFrags(fragmented_mol):
                fragment_atoms = frozenset(fragment)
                if not (fragment_atoms <= scaffold_atoms):
                    substructures.add(fragment_atoms)

    return substructures


def extract_sme_substructures(mol: Chem.Mol) -> list[frozenset[int]]:
    """Extract deduplicated chemically coherent substructures.

    Combines three base splits: BRICS fragments, Bemis-Murcko
    scaffold + sidechains, and RDKit `FunctionalGroups.txt` matches. Keeps only
    strict non-empty subsets of the molecule and adds single-atom fallbacks for
    any uncovered atoms.
    """
    num_atoms = mol.GetNumAtoms()

    candidates: set[frozenset[int]] = set()
    candidates |= extract_brics_fragments(mol)
    candidates |= extract_murcko_substructures(mol)
    candidates |= extract_functional_group_substructures(mol)

    # make sure we only have proper substructures
    substructures = {
        atom_indices for atom_indices in candidates if 1 <= len(atom_indices) < num_atoms
    }

    # Add a single atom fallback for any atom not covered by the substructures
    covered_atoms = {atom_idx for substructure in substructures for atom_idx in substructure}
    if num_atoms > 1:
        for atom_idx in range(num_atoms):
            if atom_idx not in covered_atoms:
                substructures.add(frozenset((atom_idx,)))

    return sorted(
        substructures, key=lambda atom_indices: (len(atom_indices), sorted(atom_indices))
    )
