"""Score X-ray and EM protein PDB entries on one common scale (PQ1joint).

PQ1joint is the percentile, over all entries, of (geometry rank + fit rank) / 2:
- geometry rank: PC1 of clashscore, Ramachandran and rotamer outliers, with the PCA
  fitted on both methods together, ranked over all entries;
- fit rank, within the method: Q-score for EM; sum of the R free and RSRZ ranks for X-ray.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import pq1_calc
import pq1em_calc
from pq1_calc import PCA_COLUMNS, query_pdbj


def load_quality_data(method: str, sql: str, path: Path, refresh: bool) -> pd.DataFrame:
    if refresh or not path.exists():
        logging.info("Querying the PDBj database for %s quality data...", method)
        return query_pdbj(sql, path)
    return pd.read_csv(path)


def fit_geometry_pca(geometry: pd.DataFrame) -> tuple[StandardScaler, PCA]:
    """Fit the geometry PCA with the same outlier exclusion as pq1_calc."""
    outliers = (
        (geometry["Rotamer outliers [%]"] > 50)
        | (geometry["Ramachandran outliers [%]"] > 45)
        | (geometry["Clashscore"] > 250)
    )
    fit_data = geometry.loc[~outliers, PCA_COLUMNS]
    scaler = StandardScaler().fit(fit_data)
    return scaler, PCA(svd_solver="full").fit(scaler.transform(fit_data))


def rank_geometry(scores: dict[str, pd.DataFrame]) -> pd.Series:
    geometry = pd.concat({method: df[PCA_COLUMNS] for method, df in scores.items()})
    scaler, pca = fit_geometry_pca(geometry)
    pc1 = pca.transform(scaler.transform(geometry))[:, 0]
    return pd.Series(pc1, index=geometry.index).rank(pct=True, ascending=False)


def rank_fit(scores: dict[str, pd.DataFrame]) -> pd.Series:
    xray, em = scores["X-ray"], scores["EM"]
    xray_fit = xray["R free [%]"].rank(pct=True, ascending=False) + xray[
        "RSRZ outliers [%]"
    ].rank(pct=True, ascending=False)
    return pd.concat(
        {"X-ray": xray_fit.rank(pct=True), "EM": em["Q-score"].rank(pct=True)}
    )


def build_export(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack both methods, indexed by method and PDB ID, and add PQ1global and PQ1joint."""
    scores = {method: df.rename(index=str.lower) for method, df in scores.items()}
    export = pd.concat(
        {
            "X-ray": pq1_calc.build_export(scores["X-ray"]),
            "EM": pq1em_calc.build_export(scores["EM"]),
        },
        names=["Method"],
    )
    export["PQ1global"] = export["Q1"].rank(pct=True)
    export["Geometry Rank"] = rank_geometry(scores)
    export["Fit Rank"] = rank_fit(scores)
    export["Q1joint"] = (export["Geometry Rank"] + export["Fit Rank"]) / 2
    export["PQ1joint"] = export["Q1joint"].rank(pct=True)
    return export


def main() -> None:
    logging.info("Data collection started")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--refresh", action="store_true", help="Download fresh PDBj snapshots."
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    raw_dir = output_dir / "raw"
    xray_raw = load_quality_data(
        "X-ray", pq1_calc.QUALITY_SQL, raw_dir / "pdbj_quality.csv", args.refresh
    )
    em_raw = load_quality_data(
        "EM", pq1em_calc.QUALITY_SQL, raw_dir / "pdbj_quality_em.csv", args.refresh
    )

    scores = {
        "X-ray": pq1_calc.score_pq1(pq1_calc.clean_quality_data(xray_raw)),
        "EM": pq1em_calc.score_pq1em(pq1em_calc.clean_quality_data(em_raw)),
    }
    export = build_export(scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pdb_pq1joint.csv"
    export.to_csv(csv_path)
    logging.info("Wrote %d rows to CSV file: %s", len(export), csv_path)


if __name__ == "__main__":
    main()
