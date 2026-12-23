# PQ1joint: joint quality scores for X-ray and cryo-EM models

Code and data for *How to jointly assess the quality of crystallographic and cryo-EM models in the PDB* by Brzezinski et al.

## Setup

Python 3.12:

```bash
pip install -r requirements.txt
```

## Scores

| Script              | Score                                                                          | Output              |
| ------------------- | ------------------------------------------------------------------------------ | ------------------- |
| `pq1_calc.py`       | PQ1 of X-ray structures                                                        | `pdb_pq1.csv`       |
| `pq1em_calc.py`     | PQ1 of cryo-EM models                                                          | `pdb_pq1em.csv`     |
| `pq1global_calc.py` | PQ1global: both methods, ranked by their own Q1                                | `pdb_pq1global.csv` |
| `pq1joint_calc.py`  | **PQ1joint**: both methods on one scale (also contains the other three scores) | `pdb_pq1joint.csv`  |

```bash
python pq1joint_calc.py                     # current PDB, written to results/
python pq1joint_calc.py --output-dir data   # snapshot used in the paper (2 November 2026)
```

The first run downloads the validation data from PDBj; `--refresh` downloads it again.

## Paper experiments

```bash
python experiments/analysis.py   # all numbers -> experiments/tables
python experiments/figures.py    # all figures -> experiments/figures
```

Output files are named after the tables and figures of the paper. The lists of matched pairs are in
`experiments/tables/matched_pairs_*.csv`.

## Data

`data/raw` holds the snapshots used in the paper: validation data and SIFTS mapping
([PDBj](https://pdbj.org)), re-refinement results ([PDB-REDO](https://pdb-redo.eu),
[CERES](https://cci.lbl.gov/ceres)) and per-residue RSCC (PDBj, PDB-REDO). If a file other than the validation
data is missing, the `experiments/download_data.py` script can be used to download it.
