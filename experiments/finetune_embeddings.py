"""Fine-tune the RAG embedding model (Uni-Mol backbone) on labelled molecules and log the run to MLflow.

Run from the repo root (GPU strongly recommended):
    uv run python -m experiments.finetune_embeddings --data experiments/data/embedding_train.csv

Data: a `smiles` column plus label columns, 0/1 or numeric, blank = unknown (same format as embedding_eval.csv).

Objective: multi-task property prediction through a small head on the CLS embedding (the vector RAG retrieves
with), which pulls molecules with similar properties together in embedding space. 0/1 columns -> BCE, numeric
-> MSE on z-scores (train statistics); unknown labels are masked out of the loss.

Split: Bemis-Murcko scaffold split (default 80/10/10), so val/test scaffolds are never seen in training.

Logged to MLflow:
    every epoch   train/loss, val/loss, val/auroc|spearman (head predictions), val/probe_* (kNN label probe on
                  the val embeddings, i.e. how useful the embedding itself is for retrieval)
    best epoch    lowest val/loss; its backbone is saved as the checkpoint and logged as an artifact
    test          test/loss + head metrics, and the full embedding evaluation (eval_embeddings.evaluate) as
                  test/pretrained/* and test/finetuned/* on the same held-out molecules

Swap it into the app: set UNIMOL_CHECKPOINT=<printed path> in .env and re-run ingestion. Embeddings get the version
unimolv1-ft-<run>, so retrieval never mixes them with the pretrained ones.
"""

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from unimol_tools.config import MODEL_CONFIG
from unimol_tools.data.conformer import ConformerGen
from unimol_tools.models.unimol import UniMolModel
from unimol_tools.weights import get_weight_dir

from backend.app.src.rag.config import unimolSettings
from backend.app.src.rag.embeddings.unimol_embeddings import UniMolEmbeddings

from .eval_embeddings import evaluate, label_probe, load_dataset

DEFAULT_DATA = Path(__file__).parent / "data" / "embedding_train.csv"
MODELS_DIR = Path(__file__).parent / "models"


def scaffold_split(smiles: list[str], val: float, test: float) -> tuple[list[int], list[int], list[int]]:
    """Whole scaffold groups, largest first, go to train until it is full, then val, then test."""
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[MurckoScaffold.MurckoScaffoldSmiles(smiles=s)].append(i)  # acyclic molecules share ""
    caps = {"train": (1 - val - test) * len(smiles), "val": val * len(smiles)}
    split = {"train": [], "val": [], "test": []}
    for idx in sorted(groups.values(), key=len, reverse=True):
        name = next((n for n, cap in caps.items() if len(split[n]) + len(idx) <= cap), "test")
        split[name] += idx
    if not all(split.values()):
        raise ValueError(f"split too small: { {n: len(v) for n, v in split.items()} } molecules")
    return split["train"], split["val"], split["test"]


def targets(labels: pd.DataFrame, train: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Label matrix (NaN = unknown) with numeric columns z-scored on train; which columns are binary."""
    y = labels.apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    binary = np.array([set(np.unique(c[~np.isnan(c)])) <= {0.0, 1.0} for c in y.T])
    mean = np.where(binary, 0.0, np.nanmean(y[train], axis=0))
    std = np.where(binary, 1.0, np.nanstd(y[train], axis=0))
    return ((y - mean) / np.where(std == 0, 1, std)).astype(np.float32), binary


def masked_loss(logits: torch.Tensor, y: torch.Tensor, binary: torch.Tensor) -> torch.Tensor:
    known = ~torch.isnan(y)
    target = torch.nan_to_num(y)
    per_label = torch.where(
        binary, F.binary_cross_entropy_with_logits(logits, target, reduction="none"), (logits - target) ** 2
    )
    return per_label[known].sum() / known.sum().clamp(min=1)


def head_metrics(pred: np.ndarray, y: np.ndarray, binary: np.ndarray, columns) -> dict:
    out, scores = {}, defaultdict(list)
    for j, column in enumerate(columns):
        known = ~np.isnan(y[:, j])
        if len(np.unique(y[known, j])) < 2:
            continue
        name = "auroc" if binary[j] else "spearman"
        value = roc_auc_score(y[known, j], pred[known, j]) if binary[j] else spearmanr(y[known, j], pred[known, j]).statistic
        out[f"{name}/{column}"] = value
        scores[name].append(value)
    return out | {f"{name}_mean": float(np.mean(v)) for name, v in scores.items()}


def run_epoch(model, feats, y, binary, batch_size, device, optimizer=None, rng=None):
    """One pass over the data, training when an optimizer is given. Returns (loss, head outputs, embeddings)."""
    model.train(optimizer is not None)
    order = rng.permutation(len(feats)) if optimizer is not None else np.arange(len(feats))
    total, outputs, reprs = 0.0, [], []
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch, target = model.batch_collate_fn([(feats[i], y[i]) for i in idx])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(optimizer is not None):
            rep = model(**batch, return_repr=True)
            logits = model.classification_head(rep)
            loss = masked_loss(logits, target.to(device), binary)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # Uni-Mol's own max_norm
            optimizer.step()
        total += loss.item() * len(idx)
        outputs.append(logits.detach().float().cpu().numpy())
        reprs.append(rep.detach().float().cpu().numpy())
    return total / len(order), np.vstack(outputs), np.vstack(reprs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="epochs without val/loss improvement before stopping")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--probe-k", type=int, default=5)
    parser.add_argument("--n-pairs", type=int, default=5000)
    parser.add_argument("--n-invariance", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiment", default="embedding-finetune")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_dataset(args.data)
    if data.columns.empty:
        raise ValueError(f"{args.data} needs at least one label column next to 'smiles'")
    smiles = list(data.index)
    train, val, test = scaffold_split(smiles, args.val, args.test)
    y, binary = targets(data, train)
    binary_t = torch.tensor(binary, device=device)
    remove_hs = unimolSettings.remove_hydrogens
    feats, _ = ConformerGen(data_type="molecule", remove_hs=remove_hs).transform(smiles)
    model = UniMolModel(output_dim=len(data.columns), data_type="molecule", remove_hs=remove_hs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pick = lambda idx: ([feats[i] for i in idx], y[idx])  # noqa: E731

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"finetune/{unimolSettings.model_name}") as run:
        mlflow.log_params(
            vars(args) | {"base_model": unimolSettings.model_name, "labels": list(data.columns),
                          "n_train": len(train), "n_val": len(val), "n_test": len(test), "device": str(device)}
        )
        best_loss, best_epoch, best_state, wait = np.inf, -1, None, 0
        for epoch in range(args.epochs):
            train_loss, _, _ = run_epoch(model, *pick(train), binary_t, args.batch_size, device, optimizer, rng)
            val_loss, val_pred, val_E = run_epoch(model, *pick(val), binary_t, args.batch_size, device)
            probe = label_probe(val_E, data.iloc[val], args.probe_k)
            mlflow.log_metrics(
                {"train/loss": train_loss, "val/loss": val_loss}
                | {f"val/{k}": v for k, v in head_metrics(val_pred, y[val], binary, data.columns).items()}
                | {f"val/probe_{r.metric}/{r.label}": r.value for r in probe.itertuples()},
                step=epoch,
            )
            print(f"epoch {epoch}: train/loss {train_loss:.4f}  val/loss {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss, best_epoch, wait = val_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif (wait := wait + 1) >= args.patience:
                break

        model.load_state_dict(best_state)
        test_loss, test_pred, _ = run_epoch(model, *pick(test), binary_t, args.batch_size, device)
        mlflow.log_metrics(
            {"best_epoch": best_epoch, "best_val_loss": best_loss, "test/loss": test_loss}
            | {f"test/{k}": v for k, v in head_metrics(test_pred, y[test], binary, data.columns).items()}
        )

        # the app only needs the encoder; the property head stays behind
        out = MODELS_DIR / run.info.run_id[:8]
        out.mkdir(parents=True, exist_ok=True)
        backbone = {k: v for k, v in best_state.items() if not k.startswith("classification_head")}
        torch.save({"model_state_dict": backbone}, out / "model.pt")
        shutil.copy(Path(get_weight_dir()) / MODEL_CONFIG["dict"]["molecule_no_h" if remove_hs else "molecule_all_h"], out / "dict.txt")
        mlflow.log_artifacts(str(out), "checkpoint")
        del model, optimizer
        torch.cuda.empty_cache()

        test_data = data.iloc[test]
        for tag, checkpoint in [("pretrained", None), ("finetuned", str(out / "model.pt"))]:
            embedder = UniMolEmbeddings(checkpoint=checkpoint)
            metrics, _ = evaluate(embedder, test_data, sorted(args.k), args.probe_k, args.n_pairs, args.n_invariance, args.seed)
            embedder.unload()
            mlflow.log_metrics({f"test/{tag}/{k}": v for k, v in metrics.items()})
        mlflow.set_tag("embedding_model_version", embedder.version)

    print(f"checkpoint: {out / 'model.pt'}  (version {embedder.version})")
    print(f"to use it: UNIMOL_CHECKPOINT={out / 'model.pt'} in .env, then re-run ingestion")


if __name__ == "__main__":
    main()
