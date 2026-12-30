from enum import StrEnum

from rdkit import Chem

# taken from dataset distribution
MIN_HEAVY_ATOMS = 5
MAX_HEAVY_ATOMS = 65

# atoms that appear in at least a few molecules in the dataset
ALLOWED_ATOMIC_NUMS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}  
)


class ValidationErrorCode(StrEnum):
    """Static error codes mapped to clear HTTP 422 messages in the controller."""

    INVALID_SMILES = "INVALID_SMILES"
    NO_BONDS = "NO_BONDS"
    MULTI_FRAGMENT = "MULTI_FRAGMENT"
    INORGANIC = "INORGANIC"
    UNSUPPORTED_ELEMENT = "UNSUPPORTED_ELEMENT"
    TOO_SMALL = "TOO_SMALL"
    TOO_LARGE = "TOO_LARGE"


class MoleculeValidationError(ValueError):
    """Raised when input SMILES is invalid or outside the supported chemical domain."""

    def __init__(
        self,
        message: str = "The molecule could not be processed.",
        *,
        code: ValidationErrorCode = ValidationErrorCode.INVALID_SMILES,
    ) -> None:
        super().__init__(message)
        self.code = code


# This model prevents exception string leakage (security concern)
VALIDATION_ERROR_MESSAGES: dict[ValidationErrorCode, str] = {
    ValidationErrorCode.INVALID_SMILES: (
        "Invalid SMILES string. Please check the structure and try again."
    ),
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


def validate_smiles(smiles: str) -> None:
    """Validate SMILES syntax and chemical domain before processing a molecule."""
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
