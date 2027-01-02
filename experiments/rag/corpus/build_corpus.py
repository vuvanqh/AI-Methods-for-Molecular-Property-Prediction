"""
Build the retrieval corpus from a local ChEMBL SQLite release.

How to run from the repo root:
    uv run python -m experiments.rag.corpus.build_corpus --db-path <path-to-chembl-sqlite> --out-dir <output-path>

Output:
    chembl<release>_corpus.csv = chembl_id, smiles, inchikey, data_source, 18 endpoint columns

    chembl<release>_corpus.json = release, threshold cpas and counts, configuration for a given corpus build run

Data Sources:
    - ChEMBL SQLite release: https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/
        = every molecule is measured on an endpointtarget, human single protein (assay confidence >= 8), no validity flag, no duplicate
        = at most --per-target molecules per endpoint, half active and half inactive where possible

    - TDC: every train/valid molecule of GNN splits whose parent structure exists in ChEMBL
"""

import pandas as pd
import numpy as np
import experiments.rag.corpus.chembl_db as chembl_db
import json

from contextlib import closing
from experiments.rag.corpus.corpus_config import corpus_config
from pathlib import Path
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from experiments.rag.corpus.molecule_sampling_algorithms import random_sampling

import argparse
import time

from experiments.rag.constants import (
    ACTIVE_COMMENTS,
    ENDPOINT_TARGETS,
    INACTIVE_COMMENTS,
)

"""
molregno = molecule registration number, internal for db querying; int
confidence_score = measures how specifically an assay maps to a single protein target; 0-9, 8 = homologous single protein target, 9 = direct single protein target
chembl = public identifier, separation of concerns; if the organization decides to change molregno in the future, the client can still independently query by chembl_id
"""

"""
we strip the salts as:
 - salt = manufactured form of the molecule
 - its the main part thats responsible for the ADMET properties
 - we investigate their behaviour after it disolves 
 - the same molecule can be transformed into a lot of different salts with almost the same ADMET properties
"""
rdBase.DisableLog("rdApp.*")
largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()


def get_parent_inchikey(smiles: str):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    parent = largest_fragment_chooser.choose(mol)
    return Chem.MolToInchiKey(parent) or None


def activity_assignments(activity_rows: pd.DataFrame, threshold: float):
    """Assign a 0/1 label to an activity row based on its pchembl_value and the threshold, where 0 means inactive and 1 means acttive."""
    cutoff = 10 ** (9 - threshold)
    relations, values = (
        activity_rows["standard_relation"],
        activity_rows["standard_value"],
    )
    isin_nm = (activity_rows["standard_units"] == "nM") & (
        values > 0
    )  # filtering out potency vs inhibition(%), rates, invalid values

    # filtering based on comments in assays
    comments = activity_rows["comment"].str.lower().fillna("")
    inactive_comments = comments.isin(INACTIVE_COMMENTS) | comments.str.contains(
        "not active|inactive"
    )
    exactly_equal = isin_nm & (relations.eq("=") | relations.isna())
    activity_assignments = pd.Series(np.nan, index=activity_rows.index)

    activity_assignments.loc[
        isin_nm & relations.isin([">", ">="]) & (values >= cutoff)
    ] = 0
    activity_assignments.loc[
        isin_nm & relations.isin(["<", "<="]) & (values <= cutoff)
    ] = 1
    activity_assignments.loc[exactly_equal] = (values[exactly_equal] <= cutoff).astype(
        float
    )
    activity_assignments.loc[activity_assignments.isna() & inactive_comments] = 0
    activity_assignments.loc[
        activity_assignments.isna() & comments.isin(ACTIVE_COMMENTS)
    ] = 1

    return activity_assignments


def assign_target_labels(
    activity_df: pd.DataFrame, threshold: float, min_agreement: float
) -> pd.Series:
    """One 0/1 label per (inchikey, target) from its activity rows; paris with no usable evidence are absent"""
    activity_gp = activity_df.groupby(["inchikey", "target_id"])
    activity_medians = activity_gp["pchembl_value"].median()
    valid_potency = activity_medians[activity_medians.notnull()]
    active = (valid_potency >= threshold).astype(int)

    # processing the activity rows that have no pchembl_value
    rest = activity_df.loc[activity_df["pchembl_value"].isnull()]
    rest = rest.assign(activity_label=activity_assignments(rest, threshold)).dropna(
        subset=["activity_label"]
    )

    ratios = rest.groupby(["inchikey", "target_id"])["activity_label"].mean()
    decided = (ratios >= min_agreement) | (ratios <= 1 - min_agreement)
    decided_rows = (ratios[decided] >= min_agreement).astype(int)

    return active.combine_first(decided_rows).astype(int)


def read_tdc_splits(path: Path) -> pd.DataFrame:
    """Read the TDC GNN splits and return a DataFrame with the parent InChIKeys"""
    df = pd.read_csv(path)
    df["inchikey"] = df["smiles"].map(get_parent_inchikey)

    return (
        df.dropna(subset=["inchikey"]).drop_duplicates("inchikey").set_index("inchikey")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a retrieval corpus from a local ChEMBL SQLite release."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=corpus_config.chembl_db_path,
        help="Path to the local ChEMBL SQLite database.",
    )
    parser.add_argument("--out-dir", type=Path, default=corpus_config.output_dir)
    args = parser.parse_args()

    start_time = time.perf_counter()
    step = lambda msg: print(f"[{time.perf_counter() - start_time:6.2f} s] {msg}")  # noqa: E731

    with closing(chembl_db.open_connection(args.db_path)) as conn:
        chembl_release = chembl_db.get_chembl_version(conn)
        targets = sorted({t for ids in ENDPOINT_TARGETS.values() for t in ids})
        step(f"Connected to ChEMBL {chembl_release}, querying {len(targets)} targets")

        activity_df = chembl_db.get_target_activities(conn, targets)
        activity_labels = assign_target_labels(
            activity_df,
            threshold=corpus_config.threshold,
            min_agreement=corpus_config.min_agreement,
        )
        step(
            f"Assigned activity labels for {len(activity_labels)} (inchikey, target) pairs"
        )

        train_valid_tdc_df = pd.concat(
            [
                read_tdc_splits(Path(corpus_config.tdc_data_dir) / "train.csv"),
                read_tdc_splits(Path(corpus_config.tdc_data_dir) / "valid.csv"),
            ]
        )
        train_valid_tdc_df = train_valid_tdc_df[~train_valid_tdc_df.index.duplicated()]

        # Inchi key has [14-char 2d connectivity hash]-[8-char stereochemistry hash]-[1-char protonation hash]; we only select the first part to exclude enantiomers
        test_tdc_inchikeys = {
            inchikey.split("-")[0]
            for inchikey in read_tdc_splits(
                Path(corpus_config.tdc_data_dir) / "test.csv"
            ).index
        }
        endpoints = [e for e in train_valid_tdc_df.columns if e != "smiles"]
        step(
            f"Extracted tdc datasets with {len(train_valid_tdc_df)} train/valid and {len(test_tdc_inchikeys)} test structures"
        )

        # Filter out molecules from ChEMBL that appear in the test set
        picked_molecules, stats_per_target = set(), {}

        for target in targets:
            molecule_target_series = activity_labels.xs(target, level="target_id")
            molecule_target_series = molecule_target_series[
                [
                    inchikey.split("-")[0] not in test_tdc_inchikeys
                    for inchikey in molecule_target_series.index
                ]  # check if molecule's inchikey in test set
            ]

            selected_molecules = random_sampling(
                molecule_target_series,
                cap=corpus_config.mol_per_target,
                seed=corpus_config.seed,
            )
            picked_molecules |= selected_molecules
            stats_per_target[target] = {
                "available": len(molecule_target_series),
                "selected": len(selected_molecules),
                "selected_active": int(
                    molecule_target_series[sorted(selected_molecules)].sum()
                ),
            }

        chembl = (
            activity_df[activity_df["inchikey"].isin(picked_molecules)]
            .drop_duplicates("inchikey")
            .set_index("inchikey")[["chembl_id", "smiles"]]
            .assign(origin="chembl")
        )
        step(f"{len(picked_molecules)} molecules selected over {len(targets)} targets")

        step("Starting the TDC molecules to ChEMBL mapping")

        mapped_tdc_mol = chembl_db.get_chembl_by_inchikey(
            conn, list(train_valid_tdc_df.index)
        ).set_index("inchikey")
        tdc = mapped_tdc_mol.assign(origin="tdc")

        corpus = pd.concat([tdc, chembl[~chembl.index.isin(tdc.index)]])
        corpus = corpus[
            [
                inchikey.split("-")[0] not in test_tdc_inchikeys
                for inchikey in corpus.index
            ]
        ]
        corpus = corpus[~corpus["chembl_id"].duplicated()]

        # activity label table - turn a huge list into a matrix
        chembl_target_matrix = activity_labels.unstack("target_id")
        for endpoint in endpoints:
            from_chembl = pd.Series(np.nan, index=corpus.index)
            for target in ENDPOINT_TARGETS.get(endpoint, ()):
                if target in chembl_target_matrix:
                    from_chembl = from_chembl.combine_first(
                        chembl_target_matrix[target].reindex(corpus.index)
                    )

            corpus[endpoint] = (
                train_valid_tdc_df[endpoint]
                .reindex(corpus.index)
                .combine_first(from_chembl)
            )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        name = chembl_release.lower().replace("_", "")

        corpus.reset_index()[
            ["chembl_id", "smiles", "inchikey", "origin", *endpoints]
        ].to_csv(args.out_dir / f"{name}_corpus.csv", index=False)

        meta = {
            "chembl_release": chembl_release,
            "threshold_pchembl": corpus_config.threshold,
            "per_target": corpus_config.mol_per_target,
            "seed": corpus_config.seed,
            "n_molecules": len(corpus),
            "n_from_tdc": int((corpus["origin"] == "tdc").sum()),
            "n_tdc_train_valid": len(train_valid_tdc_df),
            "n_tdc_unmapped": len(train_valid_tdc_df) - len(mapped_tdc_mol),
            "targets": stats_per_target,
            "labels_per_endpoint": {
                e: {
                    "known": int(corpus[e].notna().sum()),
                    "active": int((corpus[e] == 1).sum()),
                }
                for e in endpoints
            },
        }
        (args.out_dir / f"{name}_corpus.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
