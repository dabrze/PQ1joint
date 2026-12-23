"""Build fresh PQ1 statistics for current high-resolution protein PDB entries."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO, format="{asctime} {levelname}: {message}", style="{"
)

PDBJ_URL = "https://pdbj.org/rest/mine2_sql"
PCA_COLUMNS = ["Clashscore", "Ramachandran outliers [%]", "Rotamer outliers [%]"]
QUALITY_SQL = """
SELECT b.pdbid AS "PDB code", r.ls_d_res_high AS "Resolution",
       b.deposition_date AS "Deposition date", r."ls_R_factor_R_work" AS "R",
       r."ls_R_factor_R_free" AS "R free", g.clashscore AS "Clashscore",
       g.percent_rotamer_outliers AS "Rotamer outliers [%]",
       g.percent_ramachandran_outliers AS "Ramachandran outliers [%]",
       m."percent_RSRZ_outliers" AS "RSRZ outliers [%]",
       r2.pdbx_number_atoms_protein AS "Protein residues",
       r2.pdbx_number_atoms_nucleic_acid AS "Nucleic acids residues",
       b.citation_journal_pri AS "Journal", c."journal_id_ISSN" AS "ISSN"
FROM brief_summary b
LEFT OUTER JOIN refine r ON r.pdbid = b.pdbid
LEFT OUTER JOIN refine_hist r2 ON r2.pdbid = b.pdbid
LEFT OUTER JOIN citation c ON c.pdbid = b.pdbid AND c.id = 'primary'
LEFT OUTER JOIN vrpt.pdbx_vrpt_summary_geometry g ON g.pdbid = b.pdbid
LEFT OUTER JOIN vrpt.pdbx_vrpt_summary_diffraction m ON m.pdbid = b.pdbid
WHERE r.ls_d_res_high IS NOT NULL AND r.pdbx_refine_id = 'X-RAY DIFFRACTION'
ORDER BY b.deposition_date
"""

EXPORT_COLUMNS = [
    "Resolution",
    "Deposition Date",
    "R",
    "R Free",
    "Clashscore",
    "Rotamer Outliers [%]",
    "Ramachandran Outliers [%]",
    "RSRZ Outliers [%]",
    "Nucleotides",
    "Contains Nucleic Acid",
    "Year",
    "Contains Protein",
    "Journal",
    "ISSN",
    "Q1",
    "Q1 Percentile",
]

EXPORT_COLUMN_NAMES = {
    "Nucleic acids residues": "Nucleotides",
    "Contains nucleic acid": "Contains Nucleic Acid",
    "Deposition date": "Deposition Date",
    "Rotamer outliers [%]": "Rotamer Outliers [%]",
    "Ramachandran outliers [%]": "Ramachandran Outliers [%]",
    "RSRZ outliers [%]": "RSRZ Outliers [%]",
    "Contains protein": "Contains Protein",
    "Q1 percentile": "Q1 Percentile",
}

EXCEL_NUMBER_FORMATS = {
    "Nucleotides": "0",
    "Deposition Date": "yyyy-mm-dd",
    "Resolution": "0.00",
    "R": "0.0000",
    "R Free": "0.0000",
    "Clashscore": "0.00",
    "Rotamer Outliers [%]": "0.00",
    "Ramachandran Outliers [%]": "0.00",
    "RSRZ Outliers [%]": "0.00",
    "Year": "0",
    "Q1": "0.0000",
    "Q1 Percentile": "0.0000",
}


def query_pdbj(sql: str, destination: Path) -> pd.DataFrame:
    response = requests.get(PDBJ_URL, params={"q": sql, "format": "csv"}, timeout=600)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)
    return pd.read_csv(destination, na_values=["", ".", "?"])


def clean_quality_data(raw: pd.DataFrame) -> pd.DataFrame:
    required = {
        "PDB code",
        "Resolution",
        "Deposition date",
        "R",
        "R free",
        "Clashscore",
        "Rotamer outliers [%]",
        "Ramachandran outliers [%]",
        "RSRZ outliers [%]",
        "Protein residues",
        "Nucleic acids residues",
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
    df["Contains protein"] = df["Protein residues"].fillna(0).ne(0)
    df["Nucleic acids residues"] = pd.to_numeric(
        df["Nucleic acids residues"], errors="coerce"
    )
    df["Contains nucleic acid"] = df["Nucleic acids residues"].fillna(0).gt(0)
    df["R"] = pd.to_numeric(df["R"], errors="coerce")
    df["R Free"] = pd.to_numeric(df["R free"], errors="coerce")
    df["R [%]"] = df["R"] * 100
    df["R free [%]"] = df["R Free"] * 100
    df = df.drop(columns=["Protein residues", "R free"])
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


def score_pq1(quality_df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = PCA_COLUMNS + [
        "RSRZ outliers [%]",
        "R [%]",
        "R free [%]",
        "Resolution",
        "Year",
    ]
    imputation_input = quality_df.drop(
        columns=[
            "Deposition date",
            "Journal",
            "ISSN",
            "R",
            "R Free",
            "Nucleic acids residues",
            "Contains nucleic acid",
        ]
    ).copy()
    imputation_input[numeric_columns] = imputation_input[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    imputed = pd.DataFrame(
        IterativeImputer(random_state=23, max_iter=10).fit_transform(imputation_input),
        columns=imputation_input.columns,
        index=quality_df.index,
    )
    imputed[
        [
            "Deposition date",
            "Journal",
            "ISSN",
            "R",
            "R Free",
            "Nucleic acids residues",
            "Contains nucleic acid",
        ]
    ] = quality_df[
        [
            "Deposition date",
            "Journal",
            "ISSN",
            "R",
            "R Free",
            "Nucleic acids residues",
            "Contains nucleic acid",
        ]
    ]
    imputed["Contains protein"] = quality_df["Contains protein"].astype(bool)
    imputed["Contains nucleic acid"] = quality_df["Contains nucleic acid"].astype(bool)
    imputed.loc[
        ~imputed["Contains protein"],
        ["Ramachandran outliers [%]", "Rotamer outliers [%]"],
    ] = np.nan
    nonnegative = PCA_COLUMNS + ["RSRZ outliers [%]", "R [%]", "R free [%]"]
    imputed[nonnegative] = imputed[nonnegative].clip(lower=0)

    proteins = imputed.loc[imputed["Contains protein"]].copy()
    metrics = PCA_COLUMNS + ["R free [%]", "RSRZ outliers [%]"]
    eligible = proteins.dropna(subset=metrics).copy()
    outliers = (
        (eligible["Rotamer outliers [%]"] > 50)
        | (eligible["Ramachandran outliers [%]"] > 45)
        | (eligible["Clashscore"] > 250)
    )
    fit_data = eligible.loc[~outliers, PCA_COLUMNS]
    if fit_data.empty:
        raise ValueError("No protein structures remain to fit PQ1 PCA.")
    scaler = StandardScaler().fit(fit_data)
    pca = PCA(svd_solver="full").fit(scaler.transform(fit_data))
    pc1 = pd.Series(
        pca.transform(scaler.transform(eligible[PCA_COLUMNS]))[:, 0],
        index=eligible.index,
    )
    eligible["Q1"] = (
        pc1.rank(pct=True, ascending=False)
        + eligible["R free [%]"].rank(pct=True, ascending=False)
        + eligible["RSRZ outliers [%]"].rank(pct=True, ascending=False)
    ) / 3
    eligible["Q1 percentile"] = eligible["Q1"].rank(pct=True)
    return eligible


def build_export(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    result.index = result.index.str.lower()
    result.index.name = "PDB ID"
    result = result.rename(columns=EXPORT_COLUMN_NAMES)
    return result.loc[:, EXPORT_COLUMNS].sort_index()


def format_export_workbook(writer: pd.ExcelWriter, export: pd.DataFrame) -> None:
    worksheet = writer.sheets["high_resolution_protein_pdbs"]
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions

    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")

    for column_index, column_name in enumerate(export.reset_index().columns, start=1):
        cells = next(
            worksheet.iter_cols(
                min_col=column_index,
                max_col=column_index,
                min_row=2,
                max_row=worksheet.max_row,
            )
        )
        for cell in cells:
            if column_name in EXCEL_NUMBER_FORMATS:
                cell.number_format = EXCEL_NUMBER_FORMATS[column_name]
        max_length = max(
            len(str(worksheet.cell(row=row, column=column_index).value or ""))
            for row in range(1, worksheet.max_row + 1)
        )
        worksheet.column_dimensions[get_column_letter(column_index)].width = min(
            max(max_length + 2, 12), 45
        )


def main() -> None:
    logging.info("Data collection started")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--refresh", action="store_true", help="Download a fresh PDBj snapshot."
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    raw_dir = output_dir / "raw"
    quality_path = raw_dir / "pdbj_quality.csv"
    if args.refresh or not quality_path.exists():
        logging.info("Querying the PDBj database for quality data...")
        quality_raw = query_pdbj(QUALITY_SQL, quality_path)
    else:
        quality_raw = pd.read_csv(quality_path)

    scores = score_pq1(clean_quality_data(quality_raw))
    export = build_export(scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pdb_pq1.csv"
    export.to_csv(csv_path)
    logging.info("Wrote %d rows to CSV file: %s", len(export), csv_path)

    # # if you need Excel (takes some time to write), uncomment the following lines:
    # xlsx_path = output_dir / "pdb_pq1.xlsx"
    # with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
    #     export.to_excel(writer, sheet_name="high_resolution_protein_pdbs")
    #     format_export_workbook(writer, export)
    # logging.info("Wrote %d rows to Excel file: %s", len(export), xlsx_path)


if __name__ == "__main__":
    main()
