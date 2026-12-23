"""Build fresh PQ1em statistics for current electron microscopy protein PDB entries."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

from pq1_calc import PCA_COLUMNS, query_pdbj

logging.basicConfig(
    level=logging.INFO, format="{asctime} {levelname}: {message}", style="{"
)

QUALITY_SQL = """
SELECT b.pdbid AS "PDB code", b.resolution AS "Resolution",
       b.deposition_date AS "Deposition date", m."Q_score" AS "Q-score",
       g.clashscore AS "Clashscore",
       g.percent_rotamer_outliers AS "Rotamer outliers [%]",
       g.percent_ramachandran_outliers AS "Ramachandran outliers [%]",
       b.chain_type AS "Chain types",
       b.citation_journal_pri AS "Journal", c."journal_id_ISSN" AS "ISSN"
FROM brief_summary b
LEFT OUTER JOIN citation c ON c.pdbid = b.pdbid AND c.id = 'primary'
LEFT OUTER JOIN vrpt.pdbx_vrpt_summary_geometry g ON g.pdbid = b.pdbid
LEFT OUTER JOIN vrpt.pdbx_vrpt_summary_em m ON m.pdbid = b.pdbid
WHERE 'ELECTRON MICROSCOPY' = ANY(b.exptl_method) AND b.resolution IS NOT NULL
ORDER BY b.deposition_date
"""

METADATA_COLUMNS = ["Deposition date", "Journal", "ISSN", "Contains nucleic acid"]

EXPORT_COLUMNS = [
    "Resolution",
    "Deposition Date",
    "Q-score",
    "Clashscore",
    "Rotamer Outliers [%]",
    "Ramachandran Outliers [%]",
    "Contains Nucleic Acid",
    "Year",
    "Contains Protein",
    "Journal",
    "ISSN",
    "Q1",
    "Q1 Percentile",
]

EXPORT_COLUMN_NAMES = {
    "Contains nucleic acid": "Contains Nucleic Acid",
    "Deposition date": "Deposition Date",
    "Rotamer outliers [%]": "Rotamer Outliers [%]",
    "Ramachandran outliers [%]": "Ramachandran Outliers [%]",
    "Contains protein": "Contains Protein",
    "Q1 percentile": "Q1 Percentile",
}


def clean_quality_data(raw: pd.DataFrame) -> pd.DataFrame:
    required = {
        "PDB code",
        "Resolution",
        "Deposition date",
        "Q-score",
        "Clashscore",
        "Rotamer outliers [%]",
        "Ramachandran outliers [%]",
        "Chain types",
        "Journal",
        "ISSN",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"PDBj quality response is missing columns: {sorted(missing)}")

    df = raw.drop_duplicates("PDB code", keep="first").copy().set_index("PDB code")
    df["Deposition date"] = pd.to_datetime(
        df["Deposition date"], errors="raise"
    ).dt.date
    df["Year"] = pd.to_datetime(df["Deposition date"]).dt.year
    chain_types = df["Chain types"].fillna("").astype(str)
    df["Contains protein"] = chain_types.str.contains("polypeptide", regex=False)
    df["Contains nucleic acid"] = chain_types.str.contains("nucleotide", regex=False)
    df = df.drop(columns=["Chain types"])
    df["Journal"] = (
        df["Journal"]
        .fillna("TO BE PUBLISHED")
        .astype(str)
        .str.upper()
        .str.replace(".", " ", regex=False)
        .str.replace(",", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return df


def score_pq1em(quality_df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = PCA_COLUMNS + ["Q-score", "Resolution", "Year"]
    imputation_input = quality_df.drop(columns=METADATA_COLUMNS).copy()
    imputation_input[numeric_columns] = imputation_input[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    imputed = pd.DataFrame(
        IterativeImputer(random_state=23, max_iter=10).fit_transform(imputation_input),
        columns=imputation_input.columns,
        index=quality_df.index,
    )
    imputed[METADATA_COLUMNS] = quality_df[METADATA_COLUMNS]
    imputed["Contains protein"] = quality_df["Contains protein"].astype(bool)
    imputed.loc[
        ~imputed["Contains protein"],
        ["Ramachandran outliers [%]", "Rotamer outliers [%]"],
    ] = np.nan
    imputed[PCA_COLUMNS] = imputed[PCA_COLUMNS].clip(lower=0)
    imputed["Q-score"] = imputed["Q-score"].clip(lower=-1, upper=1)

    proteins = imputed.loc[imputed["Contains protein"]].copy()
    eligible = proteins.dropna(subset=PCA_COLUMNS + ["Q-score"]).copy()
    outliers = (
        (eligible["Rotamer outliers [%]"] > 50)
        | (eligible["Ramachandran outliers [%]"] > 45)
        | (eligible["Clashscore"] > 250)
    )
    fit_data = eligible.loc[~outliers, PCA_COLUMNS]
    if fit_data.empty:
        raise ValueError("No protein structures remain to fit PQ1em PCA.")
    scaler = StandardScaler().fit(fit_data)
    pca = PCA(svd_solver="full").fit(scaler.transform(fit_data))
    pc1 = pd.Series(
        pca.transform(scaler.transform(eligible[PCA_COLUMNS]))[:, 0],
        index=eligible.index,
    )
    eligible["Q1"] = (
        pc1.rank(pct=True, ascending=False) + eligible["Q-score"].rank(pct=True)
    ) / 2
    eligible["Q1 percentile"] = eligible["Q1"].rank(pct=True)
    return eligible


def build_export(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    result.index = result.index.str.lower()
    result.index.name = "PDB ID"
    result = result.rename(columns=EXPORT_COLUMN_NAMES)
    return result.loc[:, EXPORT_COLUMNS].sort_index()


def main() -> None:
    logging.info("Data collection started")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--refresh", action="store_true", help="Download a fresh PDBj snapshot."
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    quality_path = output_dir / "raw" / "pdbj_quality_em.csv"
    if args.refresh or not quality_path.exists():
        logging.info("Querying the PDBj database for EM quality data...")
        quality_raw = query_pdbj(QUALITY_SQL, quality_path)
    else:
        quality_raw = pd.read_csv(quality_path)

    scores = score_pq1em(clean_quality_data(quality_raw))
    export = build_export(scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pdb_pq1em.csv"
    export.to_csv(csv_path)
    logging.info("Wrote %d rows to CSV file: %s", len(export), csv_path)


if __name__ == "__main__":
    main()
