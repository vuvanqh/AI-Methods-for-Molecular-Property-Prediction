"""Compare fingerprint, semantic and fusion retrieval with standard IR metrics; log to MLflow.

Run from the repo root with Postgres up and ingested (DATABASE_URL in .env):
    uv run python -m experiments.eval_retrieval --n-queries 200 --k 1 5 10
    uv run python -m experiments.eval_retrieval --qrels my_qrels.csv   # your own relevance judgements

Metrics per k: precision, recall, hit rate, MRR, nDCG, MAP (binary relevance), plus mean Tanimoto
of the hits, latency and the overlap between strategies.

Ground truth: the database has no relevance labels, so by default a molecule is relevant to a query
when it shares the query's Bemis-Murcko scaffold (found by scanning the whole database; queries are
sampled from molecules that have at least one such neighbour). A --qrels CSV with columns
query_smiles,relevant_smiles replaces this, e.g. compounds active on the same ChEMBL target.
"""

import argparse
import itertools
import random
import time
from collections import defaultdict

import mlflow
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from backend.app.src.core.config import settings
from backend.app.src.db.models import Molecule
from backend.app.src.rag.config import retrievalSettings
from backend.app.src.rag.embeddings.unimol_embeddings import unimol_embeddings
from backend.app.src.rag.molecule_retrieval import create_retriever
from backend.app.src.rag.morgan_fingerprint_helper import generate_morgan_fingerprint
from backend.app.src.rag.retrieval_type import RetrievalType

from .metrics import rank_metrics, scaffold_qrels

rdBase.DisableLog("rdApp.*")


def csv_qrels(path: str) -> dict[str, set[str]]:
    # shortcut: RDKit canonical form only; molecules the ingestion standardizer changed (salts) won't match
    canon = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))  # noqa: E731
    qrels = defaultdict(set)
    for row in pd.read_csv(path).itertuples():
        qrels[canon(row.query_smiles)].add(canon(row.relevant_smiles))
    return dict(qrels)


def mean_tanimoto(query: str, hits: list[str]) -> float:
    if not hits:
        return np.nan
    return float(
        np.mean(
            DataStructs.BulkTanimotoSimilarity(
                generate_morgan_fingerprint(query),
                [generate_morgan_fingerprint(h) for h in hits],
            )
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument(
        "--qrels",
        help="CSV with query_smiles,relevant_smiles (default: same-scaffold relevance)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[t.value for t in RetrievalType],
        choices=[t.value for t in RetrievalType],
    )
    parser.add_argument("--experiment", default="retrieval-eval")
    args = parser.parse_args()
    ks = sorted(args.k)

    mlflow.set_experiment(args.experiment)
    with (
        Session(create_engine(settings.database_url)) as db,
        mlflow.start_run(run_name="retrieval-comparison"),
    ):
        qrels = (
            csv_qrels(args.qrels)
            if args.qrels
            else scaffold_qrels(list(db.scalars(select(Molecule.standardized_smiles))))
        )
        queries = random.Random(args.seed).sample(
            sorted(qrels), min(args.n_queries, len(qrels))
        )
        mlflow.log_params(
            {
                "relevance": args.qrels or "same_murcko_scaffold",
                "n_queries": len(queries),
                "n_queries_available": len(qrels),
                "k": ks,
                "seed": args.seed,
                "fingerprint_weight": retrievalSettings.fingerprint_weight,
                "semantic_weight": retrievalSettings.semantic_weight,
                "embedding_model": f"{unimol_embeddings.name}/{unimol_embeddings.version}",
            }
        )

        mlflow.log_metric(
            "mean_relevant_per_query", float(np.mean([len(qrels[q]) for q in queries]))
        )
        if args.strategies != [RetrievalType.FINGERPRINT.value]:
            unimol_embeddings.load()  # keep the one-off model load out of the latency numbers

        hit_sets = {}
        for strategy in args.strategies:
            retriever = create_retriever(RetrievalType(strategy), db, unimol_embeddings)
            rows = []
            for query in queries:
                start = time.perf_counter()
                hits = [
                    r.molecule.standardized_smiles
                    for r in retriever.retrieve(query, ks[-1])
                ]
                rows.append(
                    {
                        "query": query,
                        "hits": hits,
                        "n_relevant": len(qrels[query]),
                        "latency_ms": (time.perf_counter() - start) * 1000,
                        "mean_tanimoto": mean_tanimoto(query, hits),
                        **rank_metrics(hits, qrels[query], ks),
                    }
                )
            rows = pd.DataFrame(rows)
            hit_sets[strategy] = [set(h) for h in rows["hits"]]
            summary = {
                **rows.drop(columns=["query", "hits", "n_relevant", "latency_ms"])
                .mean()
                .to_dict(),
                "latency_ms_p50": rows["latency_ms"].quantile(0.5),
                "latency_ms_p95": rows["latency_ms"].quantile(0.95),
            }
            with mlflow.start_run(run_name=strategy, nested=True):
                mlflow.log_params(
                    {"strategy": strategy, "k": ks, "n_queries": len(queries)}
                )
                mlflow.log_metrics(summary)
                mlflow.log_table(rows, "per_query.json")
            print(
                f"{strategy}: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items())
            )

        # how different the strategies' answers are: mean Jaccard of the top-k sets per query
        for a, b in itertools.combinations(hit_sets, 2):
            jaccard = [
                len(x & y) / len(x | y) if x | y else 1.0
                for x, y in zip(hit_sets[a], hit_sets[b])
            ]
            mlflow.log_metric(f"overlap_jaccard/{a}_vs_{b}", float(np.mean(jaccard)))


if __name__ == "__main__":
    main()
