"""Rank X-ray and EM protein PDB entries together by their method-specific Q1 (PQ1global)."""

import argparse
import logging
from pathlib import Path

import pandas as pd

import pq1_calc
import pq1em_calc

# method -> (module, scoring function, PDBj snapshot)
METHODS = {
    "X-ray": (pq1_calc, pq1_calc.score_pq1, "pdbj_quality.csv"),
    "EM": (pq1em_calc, pq1em_calc.score_pq1em, "pdbj_quality_em.csv"),
}


def score_methods(output_dir: Path, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Score each method on its own with pq1_calc and pq1em_calc."""
    scores = {}
    for method, (module, score, snapshot) in METHODS.items():
        quality_path = output_dir / "raw" / snapshot
        if refresh or not quality_path.exists():
            logging.info("Querying the PDBj database for %s quality data...", method)
            quality_raw = pq1_calc.query_pdbj(module.QUALITY_SQL, quality_path)
        else:
            quality_raw = pd.read_csv(quality_path)
        scores[method] = score(module.clean_quality_data(quality_raw))
        scores[method].index = scores[method].index.str.lower()
    return scores


def build_export(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack both methods, indexed by method and PDB ID, and add PQ1global."""
    export = pd.concat(
        {method: METHODS[method][0].build_export(scores[method]) for method in METHODS},
        names=["Method"],
    )
    export["PQ1global"] = export["Q1"].rank(pct=True)
    return export


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--refresh", action="store_true", help="Download fresh PDBj snapshots."
    )
    args = parser.parse_args()

    export = build_export(score_methods(args.output_dir, args.refresh))
    csv_path = args.output_dir / "pdb_pq1global.csv"
    export.to_csv(csv_path)
    logging.info("Wrote %d rows to CSV file: %s", len(export), csv_path)


if __name__ == "__main__":
    main()
