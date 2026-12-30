from enum import StrEnum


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
        message: str = "Invalid molecular input.",
        *,
        code: ValidationErrorCode = ValidationErrorCode.INVALID_SMILES,
    ) -> None:
        super().__init__(message)
        self.code = code


class ModelInferenceError(RuntimeError):
    """Raised when internal invariant checks, tensor shapes, or model calculations fail (HTTP 500)."""
