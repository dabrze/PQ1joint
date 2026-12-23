"""Download the external datasets of the paper to data/raw: SIFTS, CERES, PDB-REDO and per-residue RSCC.

Files that already exist are kept, so delete a file to download it again. The PDB-REDO summaries take about 2 h.
"""

import html
import logging
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pq1_calc import query_pdbj  # noqa: E402
from pq1global_calc import build_export, score_methods  # noqa: E402

RAW = ROOT / "data" / "raw"
SAMPLE_SIZE, RSCC_SAMPLE_SIZE, SEED = 20000, 1500, 23
CERES_MONTH = "09_2026"
CERES_URL = f"https://cci.lbl.gov/ceres/table_success/{CERES_MONTH}/"
PDB_REDO_URL = "https://pdb-redo.eu/db/{}/data.json"
PDB_REDO_RESIDUES_URL = "https://pdb-redo.eu/db/{0}/{0}_final.json"

# Columns of the CERES table: entry, initial model, re-refined model.
CERES_METRICS = [
    "D Model", "Bond rmsd", "Angle rmsd", "Cbeta deviations", "Chirality", "Dihedral rmsd", "Plane rmsd",
    "Min nonbonded", "Clashscore", "Rotamer outliers [%]", "Ramachandran allowed [%]", "Ramachandran favored [%]",
    "Ramachandran outliers [%]", "Ramachandran Z", "CC box", "CC mask", "EMRinger",
]
CERES_COLUMNS = [
    "Status", "PDB ID", "EMDB ID", "Date processed", "Release date", "Resolution", "D99", "D FSC",
    *[f"Initial {m}" for m in CERES_METRICS], *[f"Re-refined {m}" for m in CERES_METRICS[:14]], "RMSD",
    *[f"Re-refined {m}" for m in CERES_METRICS[14:]],
    "Atoms", "Residues", "Chains", "Nucleotides", "Other", "Waters", "Hydrogens", "Log",
]
# R free recalculated for the deposited model (RFCAL) and final (RFFIN); clashscore, Ramachandran Z and chi-1/chi-2
# rotamer Z of the original (O) and final (F) model; ZCALERR marks entries whose R factors were not reproduced.
PDB_REDO_FIELDS = [
    "RESOLUTION", "RFREE", "RFCAL", "RFFIN", "SIGRFFIN", "ZCALERR",
    "OCLASH", "FCLASH", "OZRAMA", "FZRAMA", "OCHI12", "FCHI12", "NDROTA",
]
RSCC_COLUMNS = ["PDB ID", "Chain", "Residue number", "Insertion code", "Residue", "RSCC"]
AMINO_ACIDS = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
SIFTS_SQL = "SELECT pdbid, chain, sp_primary, sp_beg, sp_end FROM sifts.pdb_chain_uniprot"
RSCC_SQL = """
SELECT i.pdbid AS "PDB ID", i.auth_asym_id AS "Chain", i.auth_seq_id AS "Residue number",
       i."PDB_ins_code" AS "Insertion code", i.label_comp_id AS "Residue", AVG(d."RSRCC") AS "RSCC"
FROM vrpt.pdbx_vrpt_model_instance_density d
JOIN vrpt.pdbx_vrpt_model_instance i ON i.pdbid = d.pdbid AND i.id = d.instance_id
WHERE d.pdbid IN ({ids}) AND i.label_comp_id IN ({residues}) AND d."RSRCC" IS NOT NULL
GROUP BY 1, 2, 3, 4, 5
"""


def fetch_ceres(session, page):
    # Sorted by PDB ID, because the default order changes between requests and pages would overlap.
    params = {"per_page": 500, "page": page, "sort": "pdb_code_mod"}
    response = session.get(CERES_URL, params=params, timeout=300)
    response.raise_for_status()
    rows = [
        [html.unescape(re.sub(r"<.*?>", "", cell)).strip() for cell in re.findall(r"<td[^>]*>.*?</td>", row, re.S)]
        for row in re.findall(r"<tr[^>]*>.*?</tr>", response.text, re.S)
    ]
    last_page = int(re.search(r"Page \d+ of (\d+)", response.text).group(1))
    return [row for row in rows if len(row) == len(CERES_COLUMNS)], last_page


def fetch_pdb_redo(session, pdb_id):
    response = session.get(PDB_REDO_URL.format(pdb_id), timeout=120)  # entries not in the databank give an error
    properties = response.json().get("properties", {}) if response.ok else {}
    return {"PDB ID": pdb_id, "HTTP status": response.status_code, **{f: properties.get(f) for f in PDB_REDO_FIELDS}}


def fetch_rscc_deposited(pdb_ids):
    """RSCC in the wwPDB validation reports, averaged over alternate conformations."""
    quoted = [", ".join(f"'{value}'" for value in values) for values in (pdb_ids, AMINO_ACIDS)]
    part = RAW / "rscc_batch.csv"
    query_pdbj(RSCC_SQL.format(ids=quoted[0], residues=quoted[1]), part)
    rows = pd.read_csv(part, dtype=str, keep_default_na=False)
    part.unlink()
    return rows


def fetch_rscc_rerefined(session, pdb_id):
    response = session.get(PDB_REDO_RESIDUES_URL.format(pdb_id), timeout=120)
    residues = [(r["pdb"], r.get("RSCCS")) for r in (response.json() if response.ok else [])]
    return [(pdb_id, r["strandID"], r["seqNum"], r["insCode"], r["compID"], rscc)
            for r, rscc in residues if r["compID"] in AMINO_ACIDS]


def download_sifts(path):
    query_pdbj(SIFTS_SQL, path)


def download_ceres(path):
    with requests.Session() as session:
        rows, last_page = fetch_ceres(session, 1)
        for page in range(2, last_page + 1):
            time.sleep(2)
            rows += fetch_ceres(session, page)[0]
            logging.info("CERES page %d of %d", page, last_page)
    pd.DataFrame(rows, columns=CERES_COLUMNS).to_csv(path, index=False)


def download_pdb_redo(path):
    """Summaries of a random sample of the scored crystal structures; continues an interrupted download."""
    sample = build_export(score_methods(ROOT / "data")).loc["X-ray"].index.to_series().sample(
        SAMPLE_SIZE, random_state=SEED
    )
    partial = path.with_suffix(".partial.csv")
    records = pd.read_csv(partial, dtype={"PDB ID": str}).to_dict("records") if partial.exists() else []
    with requests.Session() as session:
        for count, pdb_id in enumerate(sample.iloc[len(records):], start=len(records) + 1):
            records.append(fetch_pdb_redo(session, pdb_id))
            time.sleep(0.2)
            if count % 100 == 0 or count == SAMPLE_SIZE:
                pd.DataFrame(records).to_csv(partial, index=False)
                logging.info("PDB-REDO %d of %d", count, SAMPLE_SIZE)
    partial.replace(path)


def rscc_sample():
    redo = pd.read_csv(RAW / "pdb_redo_sample.csv", dtype=str).head(RSCC_SAMPLE_SIZE)
    return sorted(redo.loc[(redo["HTTP status"] == "200") & (redo["ZCALERR"].str.lower() != "true"), "PDB ID"])


def download_rscc_deposited(path):
    ids = rscc_sample()
    batches = [fetch_rscc_deposited(ids[start:start + 200]) for start in range(0, len(ids), 200)]
    pd.concat(batches).to_csv(path, index=False)


def download_rscc_rerefined(path):
    rows = []
    with requests.Session() as session:
        for pdb_id in rscc_sample():
            rows += fetch_rscc_rerefined(session, pdb_id)
            time.sleep(0.2)
    pd.DataFrame(rows, columns=RSCC_COLUMNS).to_csv(path, index=False)


if __name__ == "__main__":
    for file_name, download in {
        "sifts_pdb_chain_uniprot.csv": download_sifts,
        f"ceres_{CERES_MONTH}.csv": download_ceres,
        "pdb_redo_sample.csv": download_pdb_redo,
        "wwpdb_rscc.csv.gz": download_rscc_deposited,
        "pdb_redo_rscc.csv.gz": download_rscc_rerefined,
    }.items():
        if (RAW / file_name).exists():
            logging.info("%s exists, skipped", file_name)
        else:
            logging.info("Downloading %s", file_name)
            download(RAW / file_name)
