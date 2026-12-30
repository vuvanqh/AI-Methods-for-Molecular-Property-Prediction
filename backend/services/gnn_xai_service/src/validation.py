from rdkit import Chem

from .exceptions import MoleculeValidationError, ValidationErrorCode

# taken from dataset distribution
MIN_HEAVY_ATOMS = 5
MAX_HEAVY_ATOMS = 65

# atoms that appear in at least a few molecules in the dataset
ALLOWED_ATOMIC_NUMS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
)

# This model prevents exception string leakage (security concern)
VALIDATION_ERROR_MESSAGES: dict[ValidationErrorCode, str] = {
    ValidationErrorCode.INVALID_SMILES: "Invalid molecular input.",
    ValidationErrorCode.NO_BONDS: "The molecule must contain at least one chemical bond.",
    ValidationErrorCode.MULTI_FRAGMENT: (
        "Salts and multi-fragment mixtures are not supported. "
        "Please provide a single organic molecule."
    ),
    ValidationErrorCode.INORGANIC: (
        "Inorganic molecules (without carbon) are not supported."
    ),
    ValidationErrorCode.UNSUPPORTED_ELEMENT: (
        "Molecule contains unsupported elements. "
        "Supported elements are H, B, C, N, O, F, Si, P, S, Cl, Br, and I."
    ),
    ValidationErrorCode.TOO_SMALL: (
        f"Molecule is too small. Minimum supported size is {MIN_HEAVY_ATOMS} heavy atoms."
    ),
    ValidationErrorCode.TOO_LARGE: (
        f"Molecule is too large. Maximum supported size is {MAX_HEAVY_ATOMS} heavy atoms."
    ),
}


def validate_smiles(smiles: str) -> Chem.Mol:
    """Validate SMILES syntax and chemical domain, returning canonical RDKit Mol."""
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        raise MoleculeValidationError(
            "SMILES must not be empty.", code=ValidationErrorCode.INVALID_SMILES
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise MoleculeValidationError(
            "RDKit could not parse the provided SMILES.",
            code=ValidationErrorCode.INVALID_SMILES,
        )

    if len(Chem.GetMolFrags(mol)) > 1:
        raise MoleculeValidationError(
            "Multi-fragment or salt inputs are not supported.",
            code=ValidationErrorCode.MULTI_FRAGMENT,
        )

    if mol.GetNumBonds() == 0:
        raise MoleculeValidationError(
            "The molecule must contain at least one bond.",
            code=ValidationErrorCode.NO_BONDS,
        )

    atomic_nums = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
    if 6 not in atomic_nums:
        raise MoleculeValidationError(
            "Purely inorganic molecules are not supported.",
            code=ValidationErrorCode.INORGANIC,
        )

    if not atomic_nums.issubset(ALLOWED_ATOMIC_NUMS):
        raise MoleculeValidationError(
            "Molecule contains unsupported elements.",
            code=ValidationErrorCode.UNSUPPORTED_ELEMENT,
        )

    heavy_atoms = mol.GetNumHeavyAtoms()
    if heavy_atoms < MIN_HEAVY_ATOMS:
        raise MoleculeValidationError(
            f"Molecule has {heavy_atoms} heavy atoms; minimum is {MIN_HEAVY_ATOMS}.",
            code=ValidationErrorCode.TOO_SMALL,
        )
    if heavy_atoms > MAX_HEAVY_ATOMS:
        raise MoleculeValidationError(
            f"Molecule has {heavy_atoms} heavy atoms; maximum is {MAX_HEAVY_ATOMS}.",
            code=ValidationErrorCode.TOO_LARGE,
        )

    # Normalize to canonical SMILES so chiral tags (@/@@) and atom indices are traversal-independent
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:
        raise MoleculeValidationError(
            "RDKit could not re-parse the canonicalized SMILES.",
            code=ValidationErrorCode.INVALID_SMILES,
        )
    if canonical_mol.GetNumBonds() == 0:
        raise MoleculeValidationError(
            "The molecule must contain at least one bond.",
            code=ValidationErrorCode.NO_BONDS,
        )

    return canonical_mol
