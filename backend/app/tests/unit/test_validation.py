from typing import Any

import pytest

from src.validation import (
    MAX_HEAVY_ATOMS,
    MIN_HEAVY_ATOMS,
    MoleculeValidationError,
    ValidationErrorCode,
    validate_smiles,
)


@pytest.mark.parametrize(
    ("smiles", "expected_code"),
    [
        ("", ValidationErrorCode.INVALID_SMILES),
        ("   ", ValidationErrorCode.INVALID_SMILES),
        (None, ValidationErrorCode.INVALID_SMILES),
        ("not_a_smiles", ValidationErrorCode.INVALID_SMILES),
        ("C(C)(C)(C)(C)C", ValidationErrorCode.INVALID_SMILES),
        ("[Na+]", ValidationErrorCode.NO_BONDS),
        ("C", ValidationErrorCode.NO_BONDS),
        ("[Na+].[Cl-]", ValidationErrorCode.MULTI_FRAGMENT),
        ("CCCCO.[Na+]", ValidationErrorCode.MULTI_FRAGMENT),
        ("c1ccccc1.c1ccccc1", ValidationErrorCode.MULTI_FRAGMENT),
        ("O=O", ValidationErrorCode.INORGANIC),
        ("O=S(=O)(O)O", ValidationErrorCode.INORGANIC),
        ("c1ccccc1[Hg]Cl", ValidationErrorCode.UNSUPPORTED_ELEMENT),
        ("CCCC[Sn](CCCC)(CCCC)CCCC", ValidationErrorCode.UNSUPPORTED_ELEMENT),
        ("CCO", ValidationErrorCode.TOO_SMALL),
        ("O=C=O", ValidationErrorCode.TOO_SMALL),
        ("C" * (MAX_HEAVY_ATOMS + 1), ValidationErrorCode.TOO_LARGE),
    ],
)
def test_validate_smiles_rejects_invalid_and_out_of_domain_inputs(
    smiles: Any, expected_code: ValidationErrorCode
) -> None:
    with pytest.raises(MoleculeValidationError) as exc_info:
        validate_smiles(smiles)
    assert exc_info.value.code == expected_code


@pytest.mark.parametrize(
    "smiles",
    [
        "C" * MIN_HEAVY_ATOMS,
        "C" * MAX_HEAVY_ATOMS,
        "CCCCO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "OB(O)c1ccccc1",
        "C[Si](C)(C)c1ccccc1",
    ],
)
def test_validate_smiles_accepts_in_domain_molecules(smiles: str) -> None:
    validate_smiles(smiles)
