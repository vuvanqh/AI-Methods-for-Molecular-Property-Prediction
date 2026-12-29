from dataclasses import dataclass
from typing import Literal

from ...db.models import Molecule

MatchType = Literal["structural", "semantic", "both"]


@dataclass(frozen=True)
class RetrievedMolecule:
    """
    Represents a molecule retrieved from the database along with its similarity score(s).

    `score` is kept for single-score consumers (API response / UI). Stratified hybrid fusion
    also populates `fingerprint_score` (exact Morgan Tanimoto), `semantic_score` (exact
    embedding cosine) and `match_type` so the prompt can distinguish close structural
    analogues from property-similar scaffold hops.
    """

    molecule: Molecule
    score: float
    fingerprint_score: float | None = None
    semantic_score: float | None = None
    match_type: MatchType | None = None
