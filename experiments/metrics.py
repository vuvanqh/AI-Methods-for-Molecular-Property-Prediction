"""Ranking metrics and relevance judgements shared by the retrieval and embedding evals (no DB, no app settings)."""

from collections import defaultdict

import numpy as np
from rdkit import rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

rdBase.DisableLog("rdApp.*")


def scaffold_qrels(corpus: list[str]) -> dict[str, set[str]]:
    """query -> other corpus molecules with the same scaffold; acyclic and singleton scaffolds are dropped."""
    groups = defaultdict(set)
    for smiles in corpus:
        if scaffold := MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles):
            groups[scaffold].add(smiles)
    return {s: group - {s} for group in groups.values() if len(group) > 1 for s in group}


def rank_metrics(hits: list[str], relevant: set[str], ks: list[int]) -> dict:
    """Binary-relevance IR metrics at each cutoff k."""
    rel = [h in relevant for h in hits]
    first = next((i for i, r in enumerate(rel) if r), None)
    out = {}
    for k in ks:
        top = rel[:k]
        found = sum(top)
        ideal = min(k, len(relevant))
        dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(top) if r)
        out |= {
            f"precision_at_{k}": found / k,
            f"recall_at_{k}": found / len(relevant),
            f"hit_rate_at_{k}": float(found > 0),
            f"mrr_at_{k}": 1 / (first + 1) if first is not None and first < k else 0.0,
            f"ndcg_at_{k}": dcg / sum(1 / np.log2(i + 2) for i in range(ideal)),
            f"map_at_{k}": sum(sum(top[: i + 1]) / (i + 1) for i, r in enumerate(top) if r) / ideal,
        }
    return out
