"""Evaluate a RAG embedding model on its own (no database): how good is its embedding space for retrieval?

Run from the repo root:
    uv run python -m experiments.eval_embeddings --model unimol
    uv run python -m experiments.eval_embeddings --model morgan     # fingerprint baseline to beat

Metrics, all computed by cosine k-nearest similarity search over the dataset itself:
    retrieval   precision / recall / hit rate / MRR / nDCG / MAP at k, relevance = same Murcko scaffold
    probe_*     neighbourhood quality per label column: the mean label of a molecule's k nearest
                neighbours as its prediction -> AUROC (binary) or Spearman (numeric). High = molecules
                close in embedding space share properties, which is what RAG context needs.
    structure_spearman   rank correlation of embedding cosine with Morgan Tanimoto on random pairs
    invariance_cosine    same molecule written as a different SMILES should embed the same
    determinism_cosine   same input embedded twice (Uni-Mol samples 3D conformers)
    throughput, invalid_embeddings (NaN / zero vectors), dimension
"""

import argparse
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from backend.app.src.rag.config import (
    MORGAN_FINGERPRINT_RADIUS,
    MORGAN_FINGERPRINT_SIZE,
)
from backend.app.src.rag.embeddings.base_embeddings import BaseEmbeddings
from backend.app.src.rag.morgan_fingerprint_helper import generate_morgan_fingerprint

from .metrics import rank_metrics, scaffold_qrels

rdBase.DisableLog("rdApp.*")
DEFAULT_DATA = Path(__file__).parent / "data" / "embedding_eval.csv"


class MorganEmbeddings(BaseEmbeddings):
    """Baseline: the retrieval fingerprint as a dense vector. A learned embedder should beat it."""

    name = "morgan"
    version = f"r{MORGAN_FINGERPRINT_RADIUS}-{MORGAN_FINGERPRINT_SIZE}"

    def load(self):
        pass

    def unload(self):
        pass

    def embedd(self, smiles: str) -> np.ndarray:
        out = np.zeros(MORGAN_FINGERPRINT_SIZE, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(generate_morgan_fingerprint(smiles), out)
        return out


def _unimol() -> BaseEmbeddings:
    from backend.app.src.rag.embeddings.unimol_embeddings import (
        unimol_embeddings,
    )  # heavy import, only when used

    return unimol_embeddings


EMBEDDERS = {"unimol": _unimol, "morgan": MorganEmbeddings}


def load_dataset(path: Path) -> pd.DataFrame:
    """Canonical SMILES as index (invalid and duplicate rows dropped), label columns as values."""
    df = pd.read_csv(path)
    if "smiles" not in df.columns:
        raise ValueError(f"{path} needs a 'smiles' column")
    mols = df["smiles"].map(Chem.MolFromSmiles)
    df = df[mols.notna()].assign(smiles=[Chem.MolToSmiles(m) for m in mols.dropna()])
    return df.drop_duplicates("smiles").set_index("smiles")


def normalize(E: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(norms == 0, 1, norms)


def knn(E: np.ndarray, k: int, chunk: int = 1024) -> np.ndarray:
    """Indices of each row's k most cosine-similar other rows, best first. Shape (n, min(k, n-1))."""
    E = normalize(E)
    k = min(k, len(E) - 1)
    out = []
    for start in range(0, len(E), chunk):
        sims = E[start : start + chunk] @ E.T
        sims[
            np.arange(len(sims)), np.arange(start, start + len(sims))
        ] = -np.inf  # never return itself
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
        out.append(np.take_along_axis(top, order, axis=1))
    return np.vstack(out)


def cosine_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (normalize(A) * normalize(B)).sum(axis=1)


def label_probe(E: np.ndarray, labels: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = []
    for column in labels.columns:
        values = pd.to_numeric(labels[column], errors="coerce")
        known = values.notna().to_numpy()
        if known.sum() <= k:
            continue
        y = values.to_numpy()[known]
        prediction = y[knn(E[known], k)].mean(axis=1)
        binary = set(np.unique(y)) <= {0.0, 1.0}
        if binary and len(np.unique(y)) < 2:
            continue
        rows.append(
            {
                "label": column,
                "n": int(known.sum()),
                "metric": "auroc" if binary else "spearman",
                "value": roc_auc_score(y, prediction)
                if binary
                else spearmanr(y, prediction).statistic,
            }
        )
    return pd.DataFrame(rows, columns=["label", "n", "metric", "value"])


def evaluate(
    embedder: BaseEmbeddings,
    data: pd.DataFrame,
    ks: list[int],
    probe_k: int,
    n_pairs: int,
    n_invariance: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    smiles = list(data.index)
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    E = embedder.embedd_batch(smiles)
    throughput = len(smiles) / (time.perf_counter() - start)
    invalid = ~np.isfinite(E).all(axis=1) | (np.linalg.norm(E, axis=1) == 0)
    metrics = {
        "throughput_mol_per_s": throughput,
        "invalid_embeddings": int(invalid.sum()),
        "dimension": E.shape[1],
    }

    qrels = scaffold_qrels(smiles)
    if qrels:
        neighbours = knn(E, max(ks))
        position = {s: i for i, s in enumerate(smiles)}
        per_query = [
            rank_metrics([smiles[j] for j in neighbours[position[q]]], rel, ks)
            for q, rel in qrels.items()
        ]
        metrics |= {
            f"retrieval/{k}": v for k, v in pd.DataFrame(per_query).mean().items()
        }
        metrics["retrieval/n_queries"] = len(qrels)

    probe = label_probe(E, data, probe_k)
    for row in probe.itertuples():
        metrics[f"probe_{row.metric}/{row.label}"] = row.value
    for name, group in probe.groupby("metric"):
        metrics[f"probe_{name}_mean"] = group["value"].mean()

    pairs = rng.integers(0, len(smiles), size=(n_pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if len(pairs) > 1:
        fps = [generate_morgan_fingerprint(s) for s in smiles]
        tanimoto = [DataStructs.TanimotoSimilarity(fps[a], fps[b]) for a, b in pairs]
        metrics["structure_spearman"] = spearmanr(
            cosine_rows(E[pairs[:, 0]], E[pairs[:, 1]]), tanimoto
        ).statistic

    sample = rng.choice(len(smiles), size=min(n_invariance, len(smiles)), replace=False)
    canonical = [smiles[i] for i in sample]
    randomized = [
        Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(s), 1, randomSeed=seed)[0]
        for s in canonical
    ]
    invariance = cosine_rows(E[sample], embedder.embedd_batch(randomized))
    metrics |= {
        "invariance_cosine_mean": float(invariance.mean()),
        "invariance_cosine_min": float(invariance.min()),
        "determinism_cosine_mean": float(
            cosine_rows(E[sample], embedder.embedd_batch(canonical)).mean()
        ),
    }
    return metrics, probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(EMBEDDERS), default="unimol")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--probe-k", type=int, default=5)
    parser.add_argument("--n-pairs", type=int, default=5000)
    parser.add_argument("--n-invariance", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiment", default="embedding-eval")
    args = parser.parse_args()

    embedder = EMBEDDERS[args.model]()
    data = load_dataset(args.data)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"{embedder.name}/{embedder.version}"):
        mlflow.log_params(
            {
                "embedding_model": embedder.name,
                "embedding_model_version": embedder.version,
                "dataset": str(args.data),
                "n_molecules": len(data),
                "label_columns": list(data.columns),
                "k": sorted(args.k),
                "probe_k": args.probe_k,
                "seed": args.seed,
            }
        )
        metrics, probe = evaluate(
            embedder,
            data,
            sorted(args.k),
            args.probe_k,
            args.n_pairs,
            args.n_invariance,
            args.seed,
        )
        mlflow.log_metrics(metrics)
        mlflow.log_table(probe, "label_probe.json")
    for name, value in metrics.items():
        print(
            f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}"
        )


if __name__ == "__main__":
    main()
