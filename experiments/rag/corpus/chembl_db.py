import sqlite3
import pandas as pd
from pathlib import Path


def open_connection(path: Path, mode: str = "ro") -> sqlite3.Connection:
    """Open a SQLite database in read-only mode."""
    url = path.resolve()

    if not url.exists():
        raise FileNotFoundError(f"Database file not found: {url}")

    conn = sqlite3.connect(f"{url.as_uri()}?mode={mode}", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_chembl_version(conn: sqlite3.Connection) -> str:
    """Get the ChEMBL release version from the db."""
    query = "select name from version where name GLOB 'ChEMBL_[0-9]*'"
    return conn.execute(query).fetchone()[
        0
    ]  # in sqlite3 fetchone returns a tuple ('ChEMBL_37',)


def get_target_activities(conn: sqlite3.Connection, targets: list[str]) -> pd.DataFrame:
    """Get all activities for a given target_id.
    Args:
        conn: SQLite connection to the ChEMBL database.
        targets: List of target IDs to query.

    molecule_dictionary: holds the chembl molecules and includes molregno, chembl_id..., but not the actual structure (smiles, inchikey)
    molecule_hierarchy: mapps parent-child relationships between molecules, so we can get the parent of a salt or co-former
    compound_structures: holds the information on the structure of the molecule, including canonical_smiles and standard_inchi_key
    activities: holds the actual activity data, including pchembl_value, standard_relation, standard_value, standard_units, and activity_comment
    assays: holds information about the assay, including the target_id and confidence_score
    """

    query = """select md.chembl_id, t.chembl_id as target_id,
        cs.canonical_smiles, cs.standard_inchi_key,
        a.pchembl_value, a.standard_relation, a.standard_value, a.standard_units,
        lower(a.activity_comment) as comment
    from activities a
    join assays s on s.assay_id = a.assay_id
    join target_dictionary t on s.tid = t.tid
    join molecule_hierarchy mh on mh.molregno = a.molregno
    join molecule_dictionary md on md.molregno = mh.parent_molregno
    join compound_structures cs on cs.molregno = mh.parent_molregno
    where t.chembl_id in ({targets})
        and s.confidence_score >= 8
        and (a.data_validity_comment is null or a.data_validity_comment = 'Manually validated')
        and a.potential_duplicate = 0
    """.format(targets=",".join("?" * len(targets)))

    activity_df = pd.read_sql(query, conn, params=targets)
    activity_df = activity_df.rename(
        columns={"standard_inchi_key": "inchikey", "canonical_smiles": "smiles"}
    ).dropna(subset=["inchikey", "smiles"])

    return activity_df


def get_chembl_by_inchikey(
    conn: sqlite3.Connection, inchikeys: list[str]
) -> pd.DataFrame:
    """Get chembl_id, canonicalized_smiles, standard_inchikey for each InChIKey in the input list."""

    # Processing in chunks to avoid SQLite's parameter limit (999 by default)

    chunks = []
    for i in range(0, len(inchikeys), 500):
        chunk = inchikeys[i : i + 500]
        query = """select md.chembl_id, cs.standard_inchi_key, cs.canonical_smiles as smiles
            from molecule_hierarchy mh
            join molecule_dictionary md on md.molregno = mh.parent_molregno
            join compound_structures cs on cs.molregno = mh.parent_molregno
            where cs.standard_inchi_key in ({inchikeys})
        """.format(inchikeys=",".join("?" * len(chunk)))
        
        chembl_df = pd.read_sql(query, conn, params=chunk)
        chembl_df = chembl_df.rename(columns={"standard_inchi_key": "inchikey"})

        chunks.append(chembl_df)

    return (
        pd.concat(chunks).drop_duplicates(subset=["inchikey"])
        if chunks
        else pd.DataFrame(columns=["chembl_id", "inchikey", "smiles"])
    )
