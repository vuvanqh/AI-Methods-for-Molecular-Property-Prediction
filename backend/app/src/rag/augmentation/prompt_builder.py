import math
from collections.abc import Iterable

from rdkit import Chem

from ..config import (
    ENDPOINT_TARGET_IDS,
    ENDPOINT_TARGET_PRIORITY,
    ENDPOINT_TARGETS,
    promptBuilderSettings,
)
from ..result_types.molecular_evidence import MolecularEvidence
from ..result_types.retrieved_molecules import RetrievedMolecule

INSTRUCTIONS = """Write a scientific interpretation of the GNN predictions above for a chemist, in at most 250 words of plain text (no markdown, no lists).
- Prioritize risks in clinical safety order: hERG (cardiotoxicity) first, then CYP450 (drug-drug interactions), then Tox21 (nuclear-receptor and cellular stress alerts). Still name every endpoint predicted positive and explain which substructures drive them using the most contributing atoms.
- Use the measured data (both active/toxic and inactive/clean results) to support or question each prediction. You decide which measured targets relate to which property (for example KCNH2 is the hERG channel); ignore unrelated measurements.
- Data of the queried molecule itself is direct evidence. Data of similar molecules is indirect and comes from two complementary channels; cite each molecule as [n]:
  * Structurally similar molecules (high Tanimoto) support substructure comparison, but watch for activity cliffs where small structural differences flip toxicity—rely on their measured data rather than structure alone.
  * Property-similar molecules (high semantic score, even at low Tanimoto) capture shared biological profiles across different scaffolds (scaffold hops) and provide converging evidence when their measured target matches the endpoint.
  * Molecules matching both channels carry the strongest indirect support.
- Say clearly when the evidence contradicts the model or when there is no relevant evidence. Never invent measurements or references.
- A source shown as unknown or unreachable means the data was not retrieved, not that it does not exist. Never conclude a molecule has no measured data in that case; say the check could not be completed."""


def order_neighbours_for_prompt(
    neighbours: list[RetrievedMolecule],
) -> list[RetrievedMolecule]:
    """Group hybrid neighbours into [structural/both..., semantic...] while keeping relative rank order.

    Single-channel lists (all structural, all semantic, or untagged) are returned unchanged.
    Call this before `gather_evidence` and before building `similar_compounds` so `[1]..[N]` citations
    match the API response order 1-to-1.
    """
    structural = [n for n in neighbours if n.match_type in ("structural", "both")]
    semantic = [n for n in neighbours if n.match_type == "semantic"]
    if structural and semantic and (len(structural) + len(semantic) == len(neighbours)):
        return structural + semantic
    return list(neighbours)


def _rank(e: MolecularEvidence) -> float:
    """
    Potency on one scale (-log10 molar concentration, higher = more potent), so screening rows
    carrying a concentration but no -log10 value compete with pChEMBL rows instead of sorting last.
    Censored lower bounds (`>` / `>=`, e.g. `IC50 > 1000 nM`) and qualitative inactive/negative rows
    score 0 so real active measurements win per target, while negatives remain preserved via
    endpoint-tier selection.
    """
    if e.log_potency is not None:
        return e.log_potency
    if e.units == "nM" and e.value is not None and e.value > 0 and e.relation not in (">", ">="):
        return 9 - math.log10(e.value)
    return 0.0


def _select(
    evidence: list[MolecularEvidence],
    positive_tasks: Iterable[str] | None = None,
) -> list[MolecularEvidence]:
    """
    Select at most `max_evidence_per_molecule` measurements, keeping the highest-ranked measurement per
    target so every tracked safety/metabolism endpoint gets a slot (both active and inactive/negative
    results) without being crowded out by unrelated potent targets.

    Priority tiers:
        0. Targets mapped to endpoints the GNN predicted positive (safety priority tie-break).
        1. All remaining tracked 18-endpoint targets (preserves clean/negative results and catches
           GNN false negatives).
        2. Remaining general ChEMBL targets sorted by potency.
    """
    measured = [e for e in evidence if e.value is not None or e.outcome]
    measured.sort(key=_rank, reverse=True)

    # Keep the single best measurement per target first
    per_target: list[MolecularEvidence] = []
    seen_targets: set[str] = set()
    for e in measured:
        if e.target_identifier not in seen_targets:
            seen_targets.add(e.target_identifier)
            per_target.append(e)

    positive_target_ids: set[str] = set()
    for task in positive_tasks or ():
        positive_target_ids |= ENDPOINT_TARGETS.get(task, set())

    def _tier_key(e: MolecularEvidence) -> tuple[int, float, int]:
        tid = e.target_identifier
        if tid in positive_target_ids:
            return (0, -_rank(e), ENDPOINT_TARGET_PRIORITY.get(tid, 999))
        if tid in ENDPOINT_TARGET_IDS:
            return (1, -_rank(e), ENDPOINT_TARGET_PRIORITY.get(tid, 999))
        return (2, -_rank(e), 999)

    per_target.sort(key=_tier_key)
    return per_target[: promptBuilderSettings.max_evidence_per_molecule]


def _format_measurement(e: MolecularEvidence) -> str:
    value = None if e.value is None else f"{e.value:g}"
    text = " ".join(p for p in (e.measurement, e.relation, value, e.units) if p)
    if e.log_potency is not None:
        text += f" (-log10[M] {e.log_potency:g})"
    if e.outcome:
        text += f" [{e.outcome}]"
    reference = f"; {e.document_title} ({e.document_year})" if e.document_title else ""
    return f"- {e.target_name} ({e.provider}): {text}; assay: {e.assay_description}{reference}"


def _format_evidence(
    evidence: list[MolecularEvidence],
    unavailable: set[str],
    positive_tasks: Iterable[str] | None = None,
) -> list[str]:
    selected = _select(evidence, positive_tasks=positive_tasks)
    if not selected:
        if unavailable:
            return [f"- unknown: {', '.join(sorted(unavailable))} could not be reached"]
        return ["- no measured data found"]
    lines = [_format_measurement(e) for e in selected]
    for e in selected:
        if e.document_abstract:
            abstract = e.document_abstract[: promptBuilderSettings.abstract_max_chars]
            lines.append(f'  Abstract of "{e.document_title}": {abstract}')
            break
    return lines


def _format_neighbour_header(number: int, neighbour: RetrievedMolecule) -> str:
    smiles = neighbour.molecule.standardized_smiles
    fp = getattr(neighbour, "fingerprint_score", None)
    sem = getattr(neighbour, "semantic_score", None)
    match_type = getattr(neighbour, "match_type", None)

    if fp is not None and sem is not None:
        if match_type == "both":
            return f"[{number}] {smiles} (Tanimoto {fp:.2f}, semantic {sem:.2f}; structural + semantic match)"
        if match_type == "semantic":
            return f"[{number}] {smiles} (semantic {sem:.2f}, Tanimoto {fp:.2f})"
        return f"[{number}] {smiles} (Tanimoto {fp:.2f}, semantic {sem:.2f})"
    if match_type == "structural" and fp is not None:
        return f"[{number}] {smiles} (Tanimoto {fp:.2f})"
    if match_type == "semantic" and sem is not None:
        return f"[{number}] {smiles} (semantic {sem:.2f})"
    return f"[{number}] {smiles} (score {neighbour.score:.2f})"


def _atom_environment(mol: Chem.Mol, index: int) -> str:
    atom = mol.GetAtomWithIdx(index)
    neighbours = [n.GetIdx() for n in atom.GetNeighbors()]
    return Chem.MolFragmentToSmiles(mol, atomsToUse=[index, *neighbours])


def _top_atoms(mol: Chem.Mol, scores: dict) -> str:
    # keys arrive as strings after JSON; hydrogens carry no score
    ranked = sorted(
        ((score, int(index)) for index, score in scores.items() if score is not None),
        reverse=True,
    )[: promptBuilderSettings.top_attributed_atoms]
    return ", ".join(
        f"{mol.GetAtomWithIdx(i).GetSymbol()}{i} in {_atom_environment(mol, i)} ({score:.3g})"
        for score, i in ranked
    )


def build_prompt(
    smiles: str,
    molecule: dict,
    gnn_data: dict,
    neighbours: list[RetrievedMolecule],
    evidence: list[list[MolecularEvidence]],
    unavailable: set[str],
) -> str:
    """
    Combine the GNN predictions, their atom attributions and the retrieved evidence
    into one prompt. evidence[0] belongs to the queried molecule, evidence[n] to
    neighbour n, matching the numbered sources the frontend shows.
    """
    # the GNN indexes atoms in the order of the SMILES it received, not the canonical one
    mol = Chem.MolFromSmiles(smiles)
    positive_tasks = [t for t, positive in gnn_data["predictions"].items() if positive]
    lines = [
        f"Queried molecule: {molecule['smiles']} ({molecule['formula']}, {molecule['molar_mass']:.1f} g/mol)",
        "",
        "GNN predictions (probability of the positive class):",
    ]
    for task, positive in gnn_data["predictions"].items():
        line = f"- {task}: {'positive' if positive else 'negative'} (p={gnn_data['probabilities'][task]:.2f})"
        if positive:
            line += f"; most contributing atoms: {_top_atoms(mol, gnn_data['atomscores'][task])}"
        lines.append(line)

    lines += [
        "",
        "Measured data for the queried molecule:",
        *_format_evidence(evidence[0], unavailable, positive_tasks=positive_tasks),
    ]

    numbered = list(enumerate(zip(neighbours, evidence[1:]), start=1))
    has_structural = any(getattr(n, "match_type", None) in ("structural", "both") for n, _ in (p for _, p in numbered))
    has_semantic = any(getattr(n, "match_type", None) == "semantic" for n, _ in (p for _, p in numbered))

    if has_structural and has_semantic:
        lines += ["", "Structurally similar molecules (Morgan fingerprint):"]
        for number, (neighbour, neighbour_evidence) in numbered:
            if getattr(neighbour, "match_type", None) in ("structural", "both"):
                lines.append(_format_neighbour_header(number, neighbour))
                lines += _format_evidence(neighbour_evidence, unavailable, positive_tasks=positive_tasks)

        lines += ["", "Property-similar molecules (semantic embedding):"]
        for number, (neighbour, neighbour_evidence) in numbered:
            if getattr(neighbour, "match_type", None) == "semantic":
                lines.append(_format_neighbour_header(number, neighbour))
                lines += _format_evidence(neighbour_evidence, unavailable, positive_tasks=positive_tasks)
    else:
        lines += ["", "Similar molecules:"]
        for number, (neighbour, neighbour_evidence) in numbered:
            lines.append(_format_neighbour_header(number, neighbour))
            lines += _format_evidence(neighbour_evidence, unavailable, positive_tasks=positive_tasks)

    return "\n".join([*lines, "", INSTRUCTIONS])
