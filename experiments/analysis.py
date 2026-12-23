"""Compute all numbers of the paper from the snapshots in data/raw and save them to experiments/tables.

Files are named after the figure or table they belong to; text_numbers.json holds numbers quoted in the text.
"""

import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pq1_calc import PCA_COLUMNS  # noqa: E402
from pq1global_calc import METHODS, score_methods  # noqa: E402
from pq1joint_calc import build_export, fit_geometry_pca  # noqa: E402

RAW = ROOT / "data" / "raw"
TABLES = ROOT / "experiments" / "tables"

SCORES = ["PQ1", "PQ1global", "PQ1joint"]  # PQ1 is PQ1_X for crystal structures and PQ1_EM for cryo-EM models
FIT_METRICS = {"X-ray": ["R free [%]", "RSRZ outliers [%]"], "EM": ["Q-score"]}
RAMA, ROTAMER = "Ramachandran outliers [%]", "Rotamer outliers [%]"
FINE_BINS = np.arange(1.0, 4.51, 0.25)  # centres
COARSE_BINS = {"< 2 Å": 0, "2–2.5 Å": 2, "2.5–3 Å": 2.5, "3–4 Å": 3, "≥ 4 Å": 4}  # lower edges
RESIDUE_KEY = ["PDB ID", "Chain", "Residue number", "Insertion code", "Residue"]
SEED, N_BOOT = 23, 200
Z95 = 1.96

EXPERT_COMPARISONS = [  # protein, crystal structure, cryo-EM model, verdict of Wlodawer et al. (2026)
    ("E. coli 70S ribosome", "4ybb", "7k00", "cryo-EM better"),
    ("DPS", "3ak8", "9zc2", "cryo-EM better"),
    ("DPS", "3ak9", "9zc2", "cryo-EM better"),
    ("Ferritin/apoferritin", "2v2p", "7rrp", "cryo-EM better"),
    ("Ferritin/apoferritin", "2v2p", "6z6u", "cryo-EM better"),
    ("Streptavidin", "6fry", "7efc", "X-ray better"),
    ("Malate synthase G", "7yqn", "7yqm", "comparable"),
]


def save(rows, name, **kwargs):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False, **kwargs)


def fine_bin(resolution):
    edges = np.append(FINE_BINS - 0.125, FINE_BINS[-1] + 0.125)
    return pd.cut(resolution, edges, right=False, labels=FINE_BINS)


def coarse_bin(resolution):
    return pd.cut(resolution, [*COARSE_BINS.values(), np.inf], right=False, labels=list(COARSE_BINS))


def bootstrap_ci(values, rng):
    values = np.asarray(values)
    draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.percentile(draws, [2.5, 97.5])


def spearman_ci(rho, n, controls=0):
    half = Z95 / np.sqrt(n - 3 - controls)
    return {"rho": rho, "lo": np.tanh(np.arctanh(rho) - half), "hi": np.tanh(np.arctanh(rho) + half), "n": n}


def spearman(a, b):
    both = a.notna() & b.notna()
    return spearman_ci(a[both].corr(b[both], method="spearman"), int(both.sum()))


def partial_spearman(df, x, y, control):
    ranks = df[[x, y, control]].dropna().rank()
    rest = [ranks[c] - np.polyval(np.polyfit(ranks[control], ranks[c], 1), ranks[control]) for c in (x, y)]
    return spearman_ci(np.corrcoef(*rest)[0, 1], len(ranks), controls=1)


# ------------------------------------------------------------------------------------------- 2.1 data
def load_entries():
    entries = build_export(score_methods(ROOT / "data")).reset_index()
    return entries.rename(columns={
        "Q1 Percentile": "PQ1", "Ramachandran Outliers [%]": RAMA, "Rotamer Outliers [%]": ROTAMER,
    })


def data_summary(entries):
    summary = {}
    for method, (module, _, snapshot) in METHODS.items():
        scored = entries[entries["Method"] == method]
        inputs = module.clean_quality_data(pd.read_csv(RAW / snapshot))
        inputs.index = inputs.index.str.lower()
        missing = inputs.loc[scored["PDB ID"], PCA_COLUMNS + FIT_METRICS[method]].isna()
        summary[method] = {
            "entries": len(scored),
            "median resolution": scored["Resolution"].median(),
            "imputed values": missing.sum().to_dict(),
            "entries with imputed values": missing.any(axis=1).sum(),
        }
    return summary


# ---------------------------------------------------------------------------------- 3.1 model geometry
def geometry(entries, rng):
    rows = []
    for metric in PCA_COLUMNS:
        for (method, resolution), group in entries.groupby(
            ["Method", fine_bin(entries["Resolution"])], observed=True
        )[metric]:
            rows.append({"Metric": metric, "Method": method, "resolution": resolution,
                         "mean": group.mean(), "se": group.sem(), "n": len(group)})
    save(rows, "fig1_geometry_by_resolution")

    def pc1(df):
        _, pca = fit_geometry_pca(df)
        loadings = pca.components_[0] * np.sign(pca.components_[0].sum())
        return loadings, pca.explained_variance_ratio_[0]

    def angle(a, b):
        return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

    equal = np.ones(3)
    groups = {"X-ray": entries[entries["Method"] == "X-ray"], "EM": entries[entries["Method"] == "EM"],
              "Joint": entries}
    fits, boots, rows = {}, {}, []
    for name, df in groups.items():
        fits[name] = pc1(df)
        boots[name] = [pc1(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(N_BOOT)]
        quantities = {f"Loading: {metric}": lambda fit, i=i: fit[0][i] for i, metric in enumerate(PCA_COLUMNS)}
        quantities["PC1 variance explained"] = lambda fit: fit[1]
        quantities["Angle to equal weights [deg]"] = lambda fit: angle(fit[0], equal)
        for quantity, value in quantities.items():
            lo, hi = np.percentile([value(boot) for boot in boots[name]], [2.5, 97.5])
            rows.append({"Group": name, "Entries": len(df), "Quantity": quantity,
                         "estimate": value(fits[name]), "lo": lo, "hi": hi})
    save(rows, "tableS1_geometry_pca")

    rows = []
    for (method, resolution), group in entries.groupby(
        ["Method", fine_bin(entries["Resolution"])], observed=True
    ):
        if len(group) >= 100:
            rows.append({"Method": method, "resolution": resolution, "n": len(group),
                         "PC1 variance explained": pc1(group)[1]})
    save(rows, "fig2_pca_by_resolution")

    by_bin = {key: pc1(group)[0] for key, group in entries.groupby(
        [coarse_bin(entries["Resolution"]), "Method"], observed=True
    )}
    correlations = entries.groupby("Method")[PCA_COLUMNS].corr(method="spearman")
    return {
        "PC1 angle, X-ray vs EM [deg]": [
            angle(fits["X-ray"][0], fits["EM"][0]),
            *np.percentile([angle(x[0], e[0]) for x, e in zip(boots["X-ray"], boots["EM"])], [2.5, 97.5]),
        ],
        "PC1 angle, X-ray vs EM, by resolution [deg]": {
            label: angle(by_bin[label, "X-ray"], by_bin[label, "EM"]) for label in COARSE_BINS
        },
        "Spearman correlation of geometry metrics": {
            method: {f"{a} / {b}": correlations.loc[(method, a), b]
                     for a, b in [("Clashscore", RAMA), ("Clashscore", ROTAMER), (RAMA, ROTAMER)]}
            for method in METHODS
        },
    }


# ------------------------------------------------------------------------------------ 3.2 joint ranking
def joint_ranking(entries):
    edges = np.linspace(0, 1, 41)
    rows = []
    for score in ["Q1", "PQ1global", "PQ1joint"]:
        for method in METHODS:
            density, _ = np.histogram(entries.loc[entries["Method"] == method, score], bins=edges, density=True)
            rows += [{"Score": score, "Method": method, "lo": lo, "density": d} for lo, d in zip(edges, density)]
    save(rows, "fig3_score_distributions")

    annual = entries.groupby(["Year", "Method"])[SCORES].agg(["mean", "sem", "count"])
    annual = annual.stack(level=0, future_stack=True).rename_axis(["Year", "Method", "Score"]).reset_index()
    save(annual, "fig4_scores_by_year")

    em = entries[entries["Method"] == "EM"]
    return {score: {"share of EM models in the lowest 10%": (em[score] <= 0.1).mean(),
                    "share of EM models in the highest 10%": (em[score] > 0.9).mean()}
            for score in ["PQ1global", "PQ1joint"]}


# ------------------------------------------------------------------------------------ 3.3 re-refinement
def read_rscc(name):
    """Per-residue RSCC; entries without data are placeholder rows, which are dropped."""
    text = ["PDB ID", "Chain", "Insertion code", "Residue"]
    rscc = pd.read_csv(RAW / name, dtype=dict.fromkeys(text, str), keep_default_na=False,
                       na_values={"Residue number": [""], "RSCC": [""]}).dropna(subset=["Residue number", "RSCC"])
    rscc["Insertion code"] = rscc["Insertion code"].replace({"?": "", ".": ""})
    return rscc.drop_duplicates(RESIDUE_KEY)


def estimate_outliers(df, outliers, z_before, z_after):
    """Outlier percentages after PDB-REDO, estimated from the change of a Z score (Section S1)."""
    known = df.dropna(subset=[outliers, z_before])
    fit = smf.ols("np.log1p(p) ~ z", pd.DataFrame({"p": known[outliers], "z": known[z_before]})).fit()
    estimate = (1 + df[outliers]) * np.exp(fit.params["z"] * (df[z_after] - df[z_before])) - 1
    return estimate.clip(lower=0), {"slope": fit.params["z"], "R2": fit.rsquared,
                                    "rho": spearman(known[outliers], known[z_before])["rho"]}


def load_rerefined(entries):
    """Entries re-refined by PDB-REDO (random sample) and CERES, with metrics '<name>, before' and '<name>, after'."""
    by_method = {method: df.set_index("PDB ID") for method, df in entries.groupby("Method")}

    redo = pd.read_csv(RAW / "pdb_redo_sample.csv", dtype={"PDB ID": str}).set_index("PDB ID")
    in_databank = redo["HTTP status"] == 200
    reproduced = redo["ZCALERR"].astype(str).str.lower() != "true"  # deposited R free reproduced by PDB-REDO
    xray = by_method["X-ray"].join(redo[in_databank & reproduced], how="inner").rename(columns={
        "RFCAL": "Fit, before", "RFFIN": "Fit, after",
        "OCLASH": "Clashscore, before", "FCLASH": "Clashscore, after",
        "OZRAMA": "Ramachandran Z, before", "FZRAMA": "Ramachandran Z, after",
        "OCHI12": "Rotamer Z, before", "FCHI12": "Rotamer Z, after",
    })
    xray["Fit improvement"] = 100 * (xray["Fit, before"] - xray["Fit, after"])  # R free, percentage points
    slopes = {}
    for outliers, z in [(ROTAMER, "Rotamer Z"), (RAMA, "Ramachandran Z")]:
        xray[f"{outliers}, before"] = xray[outliers]
        xray[f"{outliers}, after"], slopes[outliers] = estimate_outliers(xray, outliers, f"{z}, before", f"{z}, after")

    residues = read_rscc("wwpdb_rscc.csv.gz").merge(
        read_rscc("pdb_redo_rscc.csv.gz"), on=RESIDUE_KEY, suffixes=(", before", ", after")
    )
    xray = xray.join(residues.groupby("PDB ID")[["RSCC, before", "RSCC, after"]].mean())
    xray["RSCC improvement"] = xray["RSCC, after"] - xray["RSCC, before"]

    ceres = pd.read_csv(RAW / "ceres_09_2026.csv", na_values=["None", "-"], dtype={"PDB ID": str})
    ceres["PDB ID"] = ceres["PDB ID"].str.lower()
    ceres = ceres.drop_duplicates("PDB ID").set_index("PDB ID")
    em = by_method["EM"]
    em = em[em.index.isin(ceres.index)].copy()
    for metric, column in {"Fit": "CC mask", "Clashscore": "Clashscore", "Ramachandran Z": "Ramachandran Z",
                           RAMA: RAMA, ROTAMER: ROTAMER}.items():
        for stage, prefix in [("before", "Initial"), ("after", "Re-refined")]:
            em[f"{metric}, {stage}"] = pd.to_numeric(ceres[f"{prefix} {column}"], errors="coerce")
    em["Fit improvement"] = em["Fit, after"] - em["Fit, before"]  # CC_mask

    for df in (xray, em):
        df["Clashscore change"] = df["Clashscore, after"] - df["Clashscore, before"]
    has_clashscore = xray["Clashscore change"].notna()
    recent = xray["Year"] >= 2024
    return {"X-ray": xray, "EM": em}, {
        "PDB-REDO entries requested": len(redo),
        "PDB-REDO entries used": len(xray),
        "CERES entries used": len(em),
        "share with PDB-REDO clashscore": {
            "all": has_clashscore.mean(), "from 2024": has_clashscore[recent].mean(),
            "before 2024": has_clashscore[~recent].mean(),
        },
        "outliers vs Z score (Section S1)": slopes,
    }


def rerefinement(entries):
    rerefined, numbers = load_rerefined(entries)
    xray, em = rerefined["X-ray"], rerefined["EM"]

    rows = []
    for metric in ["Clashscore", RAMA, ROTAMER]:
        for method, df in rerefined.items():
            both = df.dropna(subset=[f"{metric}, before", f"{metric}, after"])
            for stage, label in [("before", "deposited"), ("after", "re-refined")]:
                for resolution, group in both.groupby(fine_bin(both["Resolution"]), observed=True):
                    values = group[f"{metric}, {stage}"]
                    rows.append({"Metric": metric, "Method": method, "Stage": label, "resolution": resolution,
                                 "mean": values.mean(), "se": values.sem(), "n": len(values)})
    save(rows, "fig5_geometry_before_after")

    rows = []
    for panel, method, score, outcome in [
        ("a", "X-ray", "PQ1", "Fit improvement"), ("b", "X-ray", "PQ1", "RSCC improvement"),
        ("c", "EM", "PQ1", "Fit improvement"), ("d", "X-ray", "PQ1joint", "Clashscore change"),
        ("d", "EM", "PQ1joint", "Clashscore change"),
    ]:
        df = rerefined[method].dropna(subset=[outcome])
        for decile, values in df.groupby(np.minimum((df[score] * 10).astype(int), 9))[outcome]:
            q25, q50, q75 = values.quantile([0.25, 0.5, 0.75])
            rows.append({"panel": panel, "Method": method, "decile": decile, "q25": q25, "q50": q50, "q75": q75})
    save(rows, "figS1_rerefinement_by_decile")

    outcomes = {"X-ray: R free": (xray, "Fit"), "X-ray: RSCC": (xray, "RSCC"), "EM: CC_mask": (em, "Fit")}
    rows = []
    for outcome, (df, metric) in outcomes.items():
        before, after, improvement = f"{metric}, before", f"{metric}, after", f"{metric} improvement"
        for name, correlation in {
            "score vs before": spearman(df["PQ1"], df[before]),
            "before vs improvement": spearman(df[before], df[improvement]),
            "score vs improvement": spearman(df["PQ1"], df[improvement]),
            "score vs improvement, before held fixed": partial_spearman(df, "PQ1", improvement, before),
            "score vs after": spearman(df["PQ1"], df[after]),
        }.items():
            rows.append({"Outcome": outcome, "Correlation": name, **correlation})
    save(rows, "tableS2_rerefinement_correlations")
    numbers["Spearman correlation, score vs improvement"] = {
        outcome: {score: spearman(df[score], df[f"{metric} improvement"])["rho"] for score in SCORES}
        for outcome, (df, metric) in outcomes.items()
    }

    rscc = xray.dropna(subset=["RSCC improvement", "Fit improvement"])
    save(rscc[["Fit improvement", "RSCC improvement"]], "figS2_rscc_vs_rfree")
    rows = []
    for label, group in [("All", rscc), *rscc.groupby(coarse_bin(rscc["Resolution"]), observed=True)]:
        if len(group) >= 20:
            rows.append({
                "Resolution": label, "Entries": len(group),
                "Median RSCC, deposited": group["RSCC, before"].median(),
                "Median RSCC, re-refined": group["RSCC, after"].median(),
                "Median RSCC improvement": group["RSCC improvement"].median(),
                "Lower RSCC after [%]": 100 * (group["RSCC improvement"] < 0).mean(),
                "Better R free after [%]": 100 * (group["Fit improvement"] > 0).mean(),
                **spearman(group["RSCC improvement"], group["Fit improvement"]),
            })
    save(pd.DataFrame(rows).drop(columns="n"), "tableS3_rscc_vs_rfree")

    rows = []
    for method, metrics in {
        "X-ray": ["Fit", "Clashscore", "Ramachandran Z", "RSCC", "Rotamer Z", ROTAMER, RAMA],
        "EM": ["Fit", "Clashscore", ROTAMER, RAMA, "Ramachandran Z"],
    }.items():
        for metric in metrics:
            both = rerefined[method][[f"{metric}, before", f"{metric}, after"]].dropna()
            before, after = both.iloc[:, 0], both.iloc[:, 1]
            estimated = method == "X-ray" and metric in (ROTAMER, RAMA)
            rows.append({
                "Method": method, "Metric": {"X-ray": "R free", "EM": "CC_mask"}[method] if metric == "Fit" else metric,
                "Entries": len(both), "Deposited": before.mean(), "Deposited ±": Z95 * before.sem(),
                "Re-refined": after.mean(), "Re-refined ±": Z95 * after.sem(),
                "Higher after [%]": np.nan if estimated else 100 * (after > before).mean(),
            })
    save(rows, "tableS4_before_after", encoding="utf-8-sig")
    return numbers


# ------------------------------------------------------------------- 3.4 matched pairs, representatives
def single_protein_entries(entries):
    """Entries without nucleic acid whose chains all map to one UniProt accession, with the range they cover."""
    sifts = pd.read_csv(RAW / "sifts_pdb_chain_uniprot.csv", dtype={"pdbid": str})
    mapping = sifts.groupby("pdbid").agg(accessions=("sp_primary", "nunique"), uniprot=("sp_primary", "first"),
                                         start=("sp_beg", "min"), end=("sp_end", "max"))
    # 3jb4 is scored under both methods; it must not be compared with itself.
    hybrid = entries["PDB ID"].duplicated(keep=False)
    return entries[~entries["Contains Nucleic Acid"] & ~hybrid].join(
        mapping[mapping["accessions"] == 1], on="PDB ID", how="inner"
    )


def matched_pairs(single, rng):
    pairs = single[single["Method"] == "X-ray"].merge(
        single[single["Method"] == "EM"], on="uniprot", suffixes=(" X-ray", " EM")
    )
    overlap = pairs[["end X-ray", "end EM"]].min(axis=1) - pairs[["start X-ray", "start EM"]].max(axis=1) + 1
    shorter = np.minimum(pairs["end X-ray"] - pairs["start X-ray"], pairs["end EM"] - pairs["start EM"]) + 1
    pairs["Overlap"] = overlap / shorter
    pairs["dres"] = pairs["Resolution EM"] - pairs["Resolution X-ray"]
    pairs["dyear"] = pairs["Year EM"] - pairs["Year X-ray"]
    pairs = pairs[pairs["Overlap"] >= 0.7]
    order = pairs[["dres", "dyear"]].abs().assign(uniprot=pairs["uniprot"]).sort_values(["uniprot", "dres", "dyear"])
    pairs = pairs.loc[order.index]  # closest in resolution, then in year, first

    close, same_era = pairs["dres"].abs() <= 0.3, pairs["dyear"].abs() <= 2
    pair_sets = {
        "All matched pairs": pairs.drop_duplicates("uniprot"),
        "Resolution-matched": pairs[close].drop_duplicates("uniprot"),
        "Resolution- and era-matched": pairs[close & same_era].drop_duplicates("uniprot"),
    }
    for (name, matched), file_name in zip(pair_sets.items(), ["all", "resolution", "resolution_era"]):
        columns = {"UniProt accession": matched["uniprot"]}
        for method, label in [("X-ray", "X-ray"), ("EM", "cryo-EM")]:
            columns |= {
                f"PDB ID, {label}": matched[f"PDB ID {method}"],
                f"UniProt range, {label}": matched[f"start {method}"].astype(int).astype(str) + "-"
                + matched[f"end {method}"].astype(int).astype(str),
                f"Resolution [Å], {label}": matched[f"Resolution {method}"],
                f"Deposition year, {label}": matched[f"Year {method}"].astype(int),
                **{f"{score}, {label}": matched[f"{score} {method}"].round(4) for score in SCORES},
            }
        columns["Overlap [% of shorter range]"] = (100 * matched["Overlap"]).round(1)
        save(columns, f"matched_pairs_{file_name}", encoding="utf-8-sig")  # BOM, so that Excel reads Å

    def difference(matched, measure):
        return matched[f"{measure} EM"] - matched[f"{measure} X-ray"]

    rows = []
    for name, matched in pair_sets.items():
        # All confidence intervals of the paper come from one random stream. None keeps the place of a score that
        # was dropped from the paper, so that the intervals after it stay as published.
        for measure in ["PQ1", "PQ1global", None, "PQ1joint", *PCA_COLUMNS]:
            diff = difference(matched, measure or "PQ1")
            lo, hi = bootstrap_ci(diff, rng)
            if measure:
                rows.append({"Pair set": name, "Measure": measure, "mean": diff.mean(), "lo": lo, "hi": hi,
                             "EM higher [%]": 100 * (diff > 0).mean()})
    rng = np.random.default_rng(SEED)
    for name, matched in pair_sets.items():
        for measure, rank in [("Geometry contribution", "Geometry Rank"), ("Fit contribution", "Fit Rank")]:
            half = difference(matched, rank) / 2
            lo, hi = bootstrap_ci(half, rng)
            rows.append({"Pair set": name, "Measure": measure, "mean": half.mean(), "lo": lo, "hi": hi,
                         "EM higher [%]": 100 * (half > 0).mean()})
    save(rows, "fig6_tableS5_pair_differences")
    save([{
        "Pair set": name, "Pairs": len(matched),
        "Median resolution, X-ray": matched["Resolution X-ray"].median(),
        "Median resolution, EM": matched["Resolution EM"].median(),
        "Median resolution difference": matched["dres"].median(),
        "Median year difference": matched["dyear"].median(),
    } for name, matched in pair_sets.items()], "tableS5_pair_sets")

    matched = pair_sets["All matched pairs"]
    signs = {score: np.sign(difference(matched, score)) for score in SCORES}
    return {
        "single-protein entries": single["Method"].value_counts().to_dict(),
        "candidate pairs": len(pairs),
        "share of matched pairs with better X-ray resolution": (matched["dres"] > 0).mean(),
        "share of matched pairs with the same preferred member": {
            f"{a} / {b}": (signs[a] == signs[b]).mean()
            for a, b in [("PQ1", "PQ1global"), ("PQ1", "PQ1joint"), ("PQ1global", "PQ1joint")]
        },
    }


def expert_comparisons(entries):
    scores = entries.set_index(["Method", "PDB ID"])
    rows = []
    for protein, xray_id, em_id, verdict in EXPERT_COMPARISONS:
        xray, em = scores.loc[("X-ray", xray_id)], scores.loc[("EM", em_id)]
        row = {"Protein": protein, "X-ray": xray_id, "Resolution, X-ray": xray["Resolution"],
               "EM": em_id, "Resolution, EM": em["Resolution"], "Verdict": verdict}
        for score in ["PQ1", "PQ1joint"]:
            diff = em[score] - xray[score]
            agrees = abs(diff) <= 0.05 if verdict == "comparable" else (diff > 0) == (verdict == "cryo-EM better")
            row |= {f"{score}, X-ray": xray[score], f"{score}, EM": em[score], f"{score} agrees": agrees}
        rows.append(row)
    save(rows, "table2_expert_comparisons")


def representatives(single):
    single = single.assign(span=single["end"] - single["start"] + 1)
    single = single[single["span"] >= 0.7 * single.groupby("uniprot")["span"].transform("max")]
    single = single[single.groupby("uniprot")["Method"].transform("nunique") == 2]

    def best(df, by, ascending=False):
        return df.sort_values(["uniprot", *by], ascending=[True, *np.atleast_1d(ascending)]) \
            .drop_duplicates("uniprot").set_index("uniprot")

    by_resolution = best(single, ["Resolution", "Year", "PDB ID"], [True, False, True])
    by_score = {score: best(single, [score]) for score in SCORES}
    by_joint = by_score["PQ1joint"]
    top = {method: best(df, ["PQ1joint"]) for method, df in single.groupby("Method")}
    finest = single.groupby(["uniprot", "Method"])["Resolution"].min().unstack()

    chosen = pd.DataFrame({"resolution": by_resolution["Method"] == "EM", "joint": by_joint["Method"] == "EM"})
    gap = pd.cut(finest["EM"] - finest["X-ray"], [-np.inf, -0.3, 0.3, 1.0, np.inf], labels=[
        "Cryo-EM better by more than 0.3 Å", "Within 0.3 Å", "X-ray better by 0.3-1.0 Å",
        "X-ray better by more than 1.0 Å"])
    save([{"Best resolutions": label, "Proteins": len(group),
           "Cryo-EM chosen by resolution [%]": 100 * group["resolution"].mean(),
           "Cryo-EM chosen by PQ1joint [%]": 100 * group["joint"].mean()}
          for label, group in [*chosen.groupby(gap, observed=False), ("All proteins", chosen)]],
         "table3_representative_models", encoding="utf-8-sig")

    margin = top["EM"]["PQ1joint"] - top["X-ray"]["PQ1joint"]
    to_em = chosen["joint"] & ~chosen["resolution"]
    near_best = single[single["Resolution"] <= single["uniprot"].map(finest.min(axis=1)) + 0.5 + 1e-9]
    ferritin = "P02794"  # human ferritin heavy chain
    return {
        "proteins": len(chosen),
        "method changed by PQ1joint": (chosen["joint"] != chosen["resolution"]).sum(),
        "changed from X-ray to EM": to_em.sum(),
        "changed from X-ray to EM: with worse resolution":
            (by_joint["Resolution"] > by_resolution["Resolution"])[to_em].sum(),
        "changed from X-ray to EM: median resolution loss":
            (by_joint["Resolution"] - by_resolution["Resolution"])[to_em].median(),
        "share with best X-ray and EM within 0.05": (margin.abs() < 0.05).mean(),
        "share of EM among models within 0.5 Å of the best resolution":
            (best(near_best, ["PQ1joint"])["Method"] == "EM").mean(),
        "share with the same method as PQ1joint": {
            score: (by_score[score]["Method"] == by_joint["Method"]).mean() for score in ["PQ1", "PQ1global"]
        },
        "human ferritin heavy chain": {
            "X-ray": top["X-ray"].loc[ferritin, "PDB ID"], "EM": top["EM"].loc[ferritin, "PDB ID"],
            "PQ1joint difference": margin[ferritin],
        },
    }


def main():
    warnings.filterwarnings("ignore", module="sklearn")
    TABLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    logging.info("Scoring all entries")
    entries = load_entries()
    single = single_protein_entries(entries)
    numbers = {}
    for name, experiment in {
        "2.1 Data": lambda: data_summary(entries),
        "3.1 Geometry": lambda: geometry(entries, rng),
        "3.2 Joint ranking": lambda: joint_ranking(entries),
        "3.3 Re-refinement": lambda: rerefinement(entries),
        "3.4 Expert comparisons": lambda: expert_comparisons(entries),
        "3.4 Matched pairs": lambda: matched_pairs(single, rng),
        "3.4 Representative models": lambda: representatives(single),
    }.items():
        logging.info(name)
        numbers[name] = experiment()
    text = json.dumps({k: v for k, v in numbers.items() if v}, indent=2, ensure_ascii=False, default=lambda x: x.item())
    (TABLES / "text_numbers.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
