"""Run from the repo root: uv run python -m pytest experiments"""

import math
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:1/none")  # settings need one; nothing connects

from backend.app.src.rag.prompt import build_prompt
from experiments.eval_generation import (
    citation_precision,
    citation_recall,
    context_documents,
    load_dataset,
    mentions_task,
    positive_task_recall,
)
from experiments.eval_retrieval import mean_tanimoto
from experiments.metrics import rank_metrics, scaffold_qrels

ANALYSIS = {
    "molecule": {"smiles": "CCO", "formula": "C2H6O", "molar_mass": 46.07},
    "properties_xai_data": {
        "predictions": {"NR-AR": True, "NR-AR-LBD": False, "hERG_Karim": True},
        "probabilities": {"NR-AR": 0.7, "NR-AR-LBD": 0.1, "hERG_Karim": 0.9},
    },
    "similar_compounds": [
        {"smiles": "c1ccccc1CCO", "similarity_score": 0.5, "sources": ["https://chembl/CHEMBL25"]},
        {"smiles": "CC(=O)OC", "similarity_score": 0.4, "sources": ["https://chembl/CHEMBL99"]},
    ],
}
SPAN = SimpleNamespace(inputs={"smiles": "CCO"}, outputs=context_documents(ANALYSIS))
TRACE = SimpleNamespace(search_spans=lambda span_type: [SPAN])


def test_prompt_lists_predictions_by_probability_and_similar_compounds():
    prompt = build_prompt(ANALYSIS)
    assert prompt.index("hERG_Karim: positive (p=0.90)") < prompt.index("NR-AR: positive (p=0.70)")
    assert "c1ccccc1CCO (similarity 0.50; https://chembl/CHEMBL25)" in prompt


def test_task_mentions_respect_hyphenated_names():
    assert mentions_task("Predicted NR-AR activity.", "NR-AR")
    assert not mentions_task("Predicted NR-AR-LBD activity.", "NR-AR")
    assert mentions_task("likely a herg blocker", "hERG_Karim")


def test_positive_task_recall():
    assert positive_task_recall(outputs="hERG liability only", trace=TRACE) == 0.5
    assert positive_task_recall(outputs="NR-AR and hERG", trace=TRACE) == 1.0


def test_citation_precision_flags_invented_references():
    assert citation_precision(outputs="Like OCCc1ccccc1 (CHEMBL25).", trace=TRACE) == 1.0  # non-canonical SMILES still matches
    assert citation_precision(outputs="Like c1ccccc1CCO and CHEMBL7.", trace=TRACE) == 0.5  # CHEMBL7 was never retrieved
    assert citation_precision(outputs="No references.", trace=TRACE) == 1.0


def test_citation_recall_counts_smiles_or_id():
    assert citation_recall(outputs="Similar to CHEMBL99.", trace=TRACE) == 0.5
    assert citation_recall(outputs="c1ccccc1CCO and CHEMBL99", trace=TRACE) == 1.0


def test_load_dataset_reads_optional_expectations(tmp_path):
    path = tmp_path / "gen.csv"
    path.write_text("smiles,expected_facts\nCCO,is an alcohol; low toxicity\nCCN,\n")
    rows = load_dataset(path)
    assert rows[0]["expectations"] == {"expected_facts": ["is an alcohol", "low toxicity"]}
    assert "expectations" not in rows[1] and rows[1]["inputs"]["smiles"] == "CCN"


def test_rank_metrics_hand_computed():
    m = rank_metrics(["x", "a", "y", "b"], relevant={"a", "b", "c"}, ks=[2, 4])
    assert m["precision_at_2"] == 0.5 and m["recall_at_2"] == pytest.approx(1 / 3)
    assert m["mrr_at_2"] == 0.5 and m["hit_rate_at_2"] == 1.0
    assert m["precision_at_4"] == 0.5 and m["recall_at_4"] == pytest.approx(2 / 3)
    assert m["map_at_4"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg_at_4"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert rank_metrics(["x"], {"a"}, [1]) == {
        "precision_at_1": 0.0, "recall_at_1": 0.0, "hit_rate_at_1": 0.0,
        "mrr_at_1": 0.0, "ndcg_at_1": 0.0, "map_at_1": 0.0,
    }


def test_scaffold_qrels_groups_by_scaffold_and_drops_singletons():
    qrels = scaffold_qrels(["c1ccccc1C", "c1ccccc1CC", "C1CCCCC1", "CCO"])
    assert qrels == {"c1ccccc1C": {"c1ccccc1CC"}, "c1ccccc1CC": {"c1ccccc1C"}}


def test_mean_tanimoto():
    assert 0 < mean_tanimoto("c1ccccc1CC", ["c1ccccc1CCC"]) < 1
    assert math.isnan(mean_tanimoto("CCO", []))


def test_knn_returns_nearest_others_best_first():
    from experiments.eval_embeddings import knn

    E = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32)
    assert knn(E, 1).ravel().tolist() == [1, 0, 3, 2]
    assert knn(E, 10).shape == (4, 3)  # k capped at n-1, never itself


def test_label_probe_scores_neighbourhood_consistency():
    from experiments.eval_embeddings import label_probe

    E = np.array([[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1], [0.1, 0.9], [0.2, 0.8]], dtype=np.float32)
    labels = pd.DataFrame({"tox": [1, 1, 1, 0, 0, 0], "logp": [3.0, 2.9, 2.8, 0.1, 0.2, 0.3], "empty": [np.nan] * 6})
    probe = label_probe(E, labels, k=2).set_index("label")
    assert probe.loc["tox", "metric"] == "auroc" and probe.loc["tox", "value"] == 1.0
    # clusters separate, but averaging 2 neighbours flips the order inside each cluster
    assert probe.loc["logp", "metric"] == "spearman" and probe.loc["logp", "value"] == pytest.approx(19 / 35)
    assert "empty" not in probe.index


def test_evaluate_with_fingerprint_baseline(tmp_path):
    from experiments.eval_embeddings import MorganEmbeddings, evaluate, load_dataset

    path = tmp_path / "emb.csv"
    path.write_text(
        "smiles,tox\nc1ccccc1C,1\nCc1ccccc1,1\nc1ccccc1CC,1\nc1ccccc1CCC,1\n"
        "C1CCCCC1O,0\nOC1CCCCC1,0\nC1CCCCC1CO,0\nC1CCCCC1CCO,0\nnot_smiles,1\n"
    )
    data = load_dataset(path)
    assert len(data) == 6  # invalid row dropped; toluene and cyclohexanol each written twice
    metrics, probe = evaluate(MorganEmbeddings(), data, ks=[1, 3], probe_k=2, n_pairs=50, n_invariance=5, seed=0)
    assert metrics["dimension"] == 2048 and metrics["invalid_embeddings"] == 0
    assert metrics["retrieval/n_queries"] == 6 and 0 < metrics["retrieval/recall_at_3"] <= 1
    assert metrics["invariance_cosine_min"] == pytest.approx(1.0)  # fingerprints ignore SMILES spelling
    assert metrics["determinism_cosine_mean"] == pytest.approx(1.0)
    assert metrics["probe_auroc/tox"] == 1.0


def test_scaffold_split_keeps_scaffolds_on_one_side():
    from experiments.finetune_embeddings import scaffold_split
    from rdkit.Chem.Scaffolds import MurckoScaffold

    smiles = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC", "c1ccccc1O", "C1CCCCC1C", "C1CCCCC1O", "c1ccncc1C", "C1CCNCC1"]
    train, val, test = scaffold_split(smiles, val=0.25, test=0.25)
    assert sorted(train + val + test) == list(range(8))
    scaffold = lambda i: MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles[i])  # noqa: E731
    assert not {scaffold(i) for i in train} & {scaffold(i) for i in val + test}
    with pytest.raises(ValueError):
        scaffold_split(smiles[:2], val=0.1, test=0.1)  # one scaffold cannot fill three splits


def test_targets_and_masked_loss_ignore_unknown_labels():
    import torch

    from experiments.finetune_embeddings import masked_loss, targets

    labels = pd.DataFrame({"tox": [1, 0, np.nan], "logp": [1.0, 3.0, 5.0]})
    y, binary = targets(labels, train=[0, 1])
    assert binary.tolist() == [True, False]
    assert np.isnan(y[2, 0]) and y[:, 1].tolist() == [-1.0, 1.0, 3.0]  # z-scored on train rows only
    logits = torch.zeros(3, 2)
    expected = (2 * math.log(2) + 1 + 1 + 9) / 5  # 2 known tox labels (BCE of logit 0 = log 2), 3 logp; NaN left out
    assert masked_loss(logits, torch.tensor(y), torch.tensor(binary)).item() == pytest.approx(expected, rel=1e-5)
