import logging

from rdkit import DataStructs, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from ..morgan_fingerprint_helper import generate_morgan_fingerprint
from ..result_types.retrieved_molecules import RetrievedMolecule
from .retrieval_base import Retrieval

logger = logging.getLogger(__name__)
rdBase.DisableLog("rdApp.*")


def _scaffold(smiles: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles) or ""
    except Exception:  # noqa: BLE001
        return ""


def _tanimoto(query_fp: DataStructs.ExplicitBitVect | None, smiles: str) -> float | None:
    if query_fp is None:
        return None
    try:
        return float(DataStructs.TanimotoSimilarity(query_fp, generate_morgan_fingerprint(smiles)))
    except ValueError:
        return None


class HybridRetrieval(Retrieval):
    """Stratified complementary fusion of structural (fingerprint) and property (semantic) channels.

    Retrieves an equal number (`top_k`) of hits from each independent channel with no arbitrary weights:
    - Structural channel: top `top_k` Morgan fingerprint analogues.
    - Semantic channel: top `top_k` distinct semantic neighbours not already in the structural set,
      preferring molecules with a different Bemis-Murcko scaffold (scaffold hops) and falling back to
      the next highest semantic hit when needed.

    Every returned molecule carries its exact `fingerprint_score` (Morgan Tanimoto), exact
    `semantic_score` (embedding cosine, fetched via one batch lookup when available), and `match_type`
    (`structural`, `semantic`, or `both` when a molecule landed in both independent top-`top_k` lists).

    Results are interleaved (`[fp1, sem1, fp2, sem2, ...]`) so evaluation at any cutoff `k` scores an
    equal mix of both channels fairly, while `prompt_builder.order_neighbours_for_prompt` groups them
    into consecutive structural and property-similar sections for the LLM and API response.
    """

    def __init__(
        self,
        fingerprint: Retrieval,
        semantic: Retrieval,
        semantic_pool_multiplier: int = 3,
    ):
        self.fingerprint = fingerprint
        self.semantic = semantic
        self.semantic_pool_multiplier = semantic_pool_multiplier

    def retrieve(self, smiles: str, top_k: int) -> list[RetrievedMolecule]:
        if top_k <= 0:
            return []

        fp_results = self.fingerprint.retrieve(smiles, top_k)
        sem_pool_k = max(top_k * self.semantic_pool_multiplier, top_k * 2 + 5)
        sem_results = self.semantic.retrieve(smiles, sem_pool_k)

        sem_top_ids = {r.molecule.id for r in sem_results[:top_k]}
        sem_score_by_id = {r.molecule.id: float(r.score) for r in sem_results}
        fp_ids = {r.molecule.id for r in fp_results}

        # Prefer scaffold-diverse semantic neighbours (scaffold hops), falling back to remaining semantic hits
        q_scaffold = _scaffold(smiles)
        blocked_scaffolds = {_scaffold(r.molecule.standardized_smiles) for r in fp_results} - {""}
        if q_scaffold:
            blocked_scaffolds.add(q_scaffold)

        diverse_sem, fallback_sem = [], []
        for r in sem_results:
            if r.molecule.id in fp_ids:
                continue
            scaf = _scaffold(r.molecule.standardized_smiles)
            if scaf and scaf not in blocked_scaffolds:
                diverse_sem.append(r)
            else:
                fallback_sem.append(r)
        sem_selected = (diverse_sem + fallback_sem)[:top_k]

        # Exact semantic cosine for structural hits that fell outside the semantic pool (one SQL query, no re-embed)
        missing_sem_ids = [r.molecule.id for r in fp_results if r.molecule.id not in sem_score_by_id]
        if missing_sem_ids and hasattr(self.semantic, "score_molecules"):
            try:
                sem_score_by_id |= self.semantic.score_molecules(smiles, missing_sem_ids)
            except Exception:
                logger.debug(
                    "Semantic cross-scoring skipped for structural hits", exc_info=True
                )

        # Exact Morgan Tanimoto for semantic hits not in the structural top-k (<1 ms in RDKit)
        try:
            query_fp = generate_morgan_fingerprint(smiles)
        except ValueError:
            query_fp = None

        fp_entries: list[RetrievedMolecule] = []
        for r in fp_results:
            fp_s = float(r.score)
            sem_s = sem_score_by_id.get(r.molecule.id)
            match_type = "both" if r.molecule.id in sem_top_ids else "structural"
            score = max(fp_s, sem_s) if (match_type == "both" and sem_s is not None) else fp_s
            fp_entries.append(
                RetrievedMolecule(
                    molecule=r.molecule,
                    score=score,
                    fingerprint_score=fp_s,
                    semantic_score=sem_s,
                    match_type=match_type,
                )
            )

        sem_entries: list[RetrievedMolecule] = []
        for r in sem_selected:
            sem_s = float(r.score)
            fp_s = _tanimoto(query_fp, r.molecule.standardized_smiles)
            sem_entries.append(
                RetrievedMolecule(
                    molecule=r.molecule,
                    score=sem_s,
                    fingerprint_score=fp_s,
                    semantic_score=sem_s,
                    match_type="semantic",
                )
            )

        interleaved: list[RetrievedMolecule] = []
        for i in range(max(len(fp_entries), len(sem_entries))):
            if i < len(fp_entries):
                interleaved.append(fp_entries[i])
            if i < len(sem_entries):
                interleaved.append(sem_entries[i])
        return interleaved
