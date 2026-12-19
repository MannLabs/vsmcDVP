"""VSMC phenotype mapping of ACTA2+ tissue neighborhoods with a random forest.

All settings and all functions of the pipeline are in this file. The notebooks
call these functions and do not re-implement any step.

    01_inputs_and_reference.ipynb     inputs -> gene level -> log2 fold changes -> scaling
    02_model_and_culture_check.ipynb  random forest, leave-replicate-out check, label permutation
    03_tissue_probabilities.ipynb     phenotype probabilities, baseline, goodness of fit
    04_protein_number_sensitivity.ipynb   mapping repeated with fewer proteins
    07_knockdowns.ipynb               model applied to the knockdown proteomes

The input matrices are used exactly as provided: no additional filtering,
normalization or imputation.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("VSMC_DATA_DIR", ROOT / "data"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

TISSUE_FILE = "DVP_PG_matrix_filtered_imputed_log.xlsx"
TISSUE_META_FILE = "DVP_metadata.xlsx"
ATLAS_FILE = "VSMC_atlas_global_secretome_merged_filtered_imputed.xlsx"

TREATMENTS = ["TGFb", "PDGFbb", "Osteogenic", "IL1b", "Cholesterol"]   # labels in the atlas
PHENOTYPE = {"TGFb": "matrix-producing contractile", "PDGFbb": "proliferative", "Osteogenic": "osteogenic",
             "IL1b": "inflammatory", "Cholesterol": "foam cell-like"}
SUBREGIONS = ["media", "transition", "fibrous cap", "necrotic core"]

N_TREES = 500               # trees per forest; all other forest parameters are scikit-learn defaults
SEEDS = tuple(range(10))    # ten forests, probabilities averaged
N_JOBS = -1                 # parallel trees; does not change any result

N_PERM_LABELS = 200         # label-permutation null of the culture check
SEED_PERM_LABELS = 0
SEEDS_PERM_LABELS = (0,)    # one forest per fold inside the null (run time)

N_SHUFFLE_BASELINE = 20     # shuffles of the protein labels for the tissue baseline
SEED_BASELINE = 0

N_PERM_FIT = 1000           # permutations per neighborhood for the goodness of fit
SEED_FIT = 0
ALPHA_FIT = 0.05

P_COLS = [f"P_{t}" for t in TREATMENTS]
SD_COLS = [f"SD_{t}" for t in TREATMENTS]

COLORS = {"TGFb": "#D67573", "PDGFbb": "#55A199", "Osteogenic": "#5AAAE4",
          "IL1b": "#F3AB70", "Cholesterol": "#8785BA"}
COLORS_DARK = {"TGFb": "#7E2422", "PDGFbb": "#1C5F59", "Osteogenic": "#1B6FA8",
               "IL1b": "#B85D1A", "Cholesterol": "#3E3C72"}


# ---------------------------------------------------------------------------
# Files passed between the notebooks
# ---------------------------------------------------------------------------
def save_matrix(df: pd.DataFrame, name: str) -> Path:
    """Write a numeric table to results/<name>.npz without rounding."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.npz"
    np.savez_compressed(path, values=df.values.astype(float),
                        index=np.asarray(df.index, dtype=str), columns=np.asarray(df.columns, dtype=str))
    return path


def load_matrix(name: str) -> pd.DataFrame:
    """Read a table written by save_matrix."""
    z = np.load(RESULTS_DIR / f"{name}.npz", allow_pickle=False)
    return pd.DataFrame(z["values"], index=z["index"], columns=z["columns"])


# ---------------------------------------------------------------------------
# Step 1: inputs at gene level
# ---------------------------------------------------------------------------
def first_gene(genes: pd.Series) -> pd.Series:
    """Gene name of a protein group = first entry of `Genes` (split at ';')."""
    g = genes.astype("string").str.split(";").str[0].str.strip()
    return g.where(g.notna() & (g != ""), other=pd.NA)


def load_tissue() -> SimpleNamespace:
    """Tissue matrix (imputed, log2) at gene level: genes x neighborhoods.

    Several protein groups with the same gene: the one with the higher median
    intensity is kept (ties: first row in the file).
    """
    df = pd.read_excel(DATA_DIR / TISSUE_FILE)
    samples = [c for c in df.columns if str(c).startswith("EK")]
    info = pd.DataFrame({"gene": first_gene(df["Genes"]).values,
                         "median": df[samples].median(axis=1).values,
                         "row": np.arange(len(df))})
    n_rows = len(info)
    info = info.dropna(subset=["gene"])
    n_named = len(info)
    keep = info.sort_values(["median", "row"], ascending=[False, True]).drop_duplicates("gene").sort_values("row")
    X = df.iloc[keep["row"].values][samples].set_axis(keep["gene"].values, axis=0).astype(float)
    meta = pd.read_excel(DATA_DIR / TISSUE_META_FILE).set_index("Sample_ID").loc[samples]
    counts = {"protein_groups": n_rows, "with_gene_name": n_named, "genes": len(keep)}
    return SimpleNamespace(X=X, meta=meta, counts=counts)


def load_atlas() -> SimpleNamespace:
    """In vitro atlas (imputed, log2) at gene level: genes x 50 samples.

    Sample names are `<treatment>_<...>_t<replicate>` (treated) or `..._c<replicate>`
    (vehicle). A gene present more than once (cellular and secretome): the row with
    the largest absolute mean log2 fold change in any treatment is kept.
    """
    df = pd.read_excel(DATA_DIR / ATLAS_FILE)
    pattern = re.compile(r"^([^_]+)_[^_]+_([ct])(\d+)$")
    rows = []
    for c in df.columns:
        m = pattern.match(str(c))
        if m and m.group(1) in TREATMENTS:
            rows.append({"sample": c, "treatment": m.group(1), "arm": m.group(2), "rep": int(m.group(3))})
    design = pd.DataFrame(rows).set_index("sample")
    assert len(design) == 50, f"expected 50 atlas samples, found {len(design)}"
    fc = pd.DataFrame({
        t: df[design.index[(design.treatment == t) & (design.arm == "t")]].mean(axis=1)
           - df[design.index[(design.treatment == t) & (design.arm == "c")]].mean(axis=1)
        for t in TREATMENTS})
    level_col = [c for c in df.columns if str(c).startswith("Level")][0]
    info = pd.DataFrame({"gene": first_gene(df["Genes"]).values,
                         "max_abs_fc": fc.abs().max(axis=1).values,
                         "level": df[level_col].values,
                         "row": np.arange(len(df))})
    n_rows = len(info)
    info = info.dropna(subset=["gene"])
    n_named = len(info)
    keep = info.sort_values(["max_abs_fc", "row"], ascending=[False, True]).drop_duplicates("gene").sort_values("row")
    X = df.iloc[keep["row"].values][design.index].set_axis(keep["gene"].values, axis=0).astype(float)
    level = pd.Series(keep["level"].values, index=keep["gene"].values, name="level")   # c = cellular, s = secretome
    counts = {"rows": n_rows, "with_gene_name": n_named, "genes": len(keep)}
    return SimpleNamespace(X=X, design=design, counts=counts, level=level)


def reference_profiles(atlas, genes):
    """log2 fold-change profiles: every treated replicate minus every vehicle
    replicate of the same treatment (5 x 5 = 25 per treatment, 125 in total).

    Returns (X: profiles x genes, info: treatment, treated_rep, vehicle_rep).
    """
    d = atlas.design
    A = atlas.X.loc[list(genes)]
    data, info = [], []
    for t in TREATMENTS:
        for i in range(1, 6):
            for j in range(1, 6):
                treated = d.index[(d.treatment == t) & (d.arm == "t") & (d.rep == i)][0]
                vehicle = d.index[(d.treatment == t) & (d.arm == "c") & (d.rep == j)][0]
                data.append((A[treated] - A[vehicle]).values)
                info.append({"profile": f"{t}_t{i}-c{j}", "treatment": t, "treated_rep": i, "vehicle_rep": j})
    info = pd.DataFrame(info).set_index("profile")
    return pd.DataFrame(np.vstack(data), index=info.index, columns=list(genes)), info


def zscore_fit(X):
    """Mean and SD (n - 1) of every protein across the rows of X; an SD of 0 is set to 1."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    return mu, sd.where((sd > 0) & sd.notna(), 1.0)


def zscore(X, mu=None, sd=None):
    """Z-score every protein (column). Without mu / sd they are taken from X itself."""
    if mu is None:
        mu, sd = zscore_fit(X)
    return (X - mu[X.columns]) / sd[X.columns]


# ---------------------------------------------------------------------------
# Step 2: random forest and culture check
# ---------------------------------------------------------------------------
def fit_forests(Z_train, y_train, seeds=SEEDS):
    """One random forest per seed: 500 trees, scikit-learn defaults otherwise."""
    X, y = np.asarray(Z_train, float), np.asarray(y_train)
    return [RandomForestClassifier(n_estimators=N_TREES, random_state=s, n_jobs=N_JOBS).fit(X, y) for s in seeds]


def predict(forests, Z_test):
    """Class probabilities in per cent: mean and SD (n - 1) across the forests.

    Returns (mean, sd, per_forest) with columns in TREATMENTS order.
    """
    X = np.asarray(Z_test, float)
    per = np.zeros((len(forests), X.shape[0], len(TREATMENTS)))
    for a, forest in enumerate(forests):
        p = forest.predict_proba(X)
        for b, cls in enumerate(forest.classes_):
            per[a, :, TREATMENTS.index(cls)] = p[:, b]
    per *= 100.0
    index = getattr(Z_test, "index", None)
    mean = pd.DataFrame(per.mean(axis=0), index=index, columns=P_COLS)
    sd = pd.DataFrame(per.std(axis=0, ddof=1) if len(forests) > 1 else np.zeros(per.shape[1:]),
                      index=index, columns=SD_COLS)
    return mean, sd, per


def cross_validate(X_ref, info, labels=None, seeds=SEEDS):
    """Leave-replicate-out check on the unscaled reference profiles.

    Fold k removes treated replicate k and vehicle replicate k of every treatment.
    The forests are trained on the 80 profiles that contain neither; scaling is
    refitted on these 80 and applied to the five held-out profiles t_k - c_k.
    `labels` (one per profile) replaces the true treatments in the permutation null.
    """
    y = info["treatment"].values if labels is None else np.asarray(labels)
    out = []
    for k in range(1, 6):
        test = ((info.treated_rep == k) & (info.vehicle_rep == k)).values
        train = ((info.treated_rep != k) & (info.vehicle_rep != k)).values
        mu, sd = zscore_fit(X_ref[train])
        forests = fit_forests(zscore(X_ref[train], mu, sd), y[train], seeds)
        mean, _, _ = predict(forests, zscore(X_ref[test], mu, sd))
        mean.insert(0, "label", y[test])
        mean.insert(0, "fold", k)
        out.append(mean)
    res = pd.concat(out)
    res["predicted"] = [TREATMENTS[i] for i in res[P_COLS].values.argmax(axis=1)]
    res["P_label"] = [res[f"P_{l}"].iloc[i] for i, l in enumerate(res["label"])]
    return res


def balanced_accuracy(res) -> float:
    return float(balanced_accuracy_score(res["label"], res["predicted"]))


def label_permutation_null(X_ref, info, n_perm=N_PERM_LABELS, seed=SEED_PERM_LABELS,
                           seeds=SEEDS_PERM_LABELS, progress=None):
    """Balanced accuracy of the culture check after shuffling the treatment labels
    across the 25 treated cultures (every profile inherits the label of its treated
    culture)."""
    rng = np.random.default_rng(seed)
    keys = [(t, r) for t in TREATMENTS for r in range(1, 6)]
    base = np.array([t for t, _ in keys])
    null = []
    for b in range(n_perm):
        shuffled = dict(zip(keys, rng.permutation(base)))
        labels = [shuffled[(t, r)] for t, r in zip(info.treatment, info.treated_rep)]
        null.append(balanced_accuracy(cross_validate(X_ref, info, labels, seeds)))
        if progress:
            progress(b + 1, n_perm)
    return np.array(null)


def forest_summary(forests, n_features) -> dict:
    """Size of the fitted trees and number of proteins they use."""
    depth = [t.get_depth() for f in forests for t in f.estimators_]
    leaves = [t.get_n_leaves() for f in forests for t in f.estimators_]
    used = set()
    for f in forests:
        for t in f.estimators_:
            feat = t.tree_.feature
            used.update(feat[feat >= 0].tolist())
    return {"forests": len(forests), "trees_per_forest": len(forests[0].estimators_),
            "median_tree_depth": float(np.median(depth)), "median_leaves_per_tree": float(np.median(leaves)),
            "proteins_tried_per_split": int(forests[0].estimators_[0].max_features_),
            "proteins_used_by_any_tree": len(used), "proteins_available": int(n_features)}


# ---------------------------------------------------------------------------
# Step 3: tissue baseline and goodness of fit
# ---------------------------------------------------------------------------
def shuffled_baseline(forests, Z_tissue, n_shuffle=N_SHUFFLE_BASELINE, seed=SEED_BASELINE) -> pd.DataFrame:
    """Probabilities the forests return when the protein labels of the tissue
    matrix are shuffled (one row per shuffle: mean over neighborhoods)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(Z_tissue, float)
    rows = []
    for _ in range(n_shuffle):
        mean, _, _ = predict(forests, X[:, rng.permutation(X.shape[1])])
        rows.append(mean.mean(axis=0))
    return pd.DataFrame(rows).reset_index(drop=True)


def centroids(Z_ref, y_ref) -> pd.DataFrame:
    """Mean scaled reference profile of each treatment (treatments x proteins)."""
    return Z_ref.groupby(np.asarray(y_ref)).mean().loc[TREATMENTS]


def _nnls_r2(C, y) -> float:
    """R2 of y (proteins,) fitted as a non-negative combination of the centroid
    columns of C plus a free intercept."""
    y = np.asarray(y, float)
    A = np.column_stack([C, np.ones(len(y)), -np.ones(len(y))])
    _, rnorm = optimize.nnls(A, y)
    return 1.0 - rnorm ** 2 / ((y - y.mean()) ** 2).sum()


def _nnls_null_r2(C, y, n_perm, rng) -> np.ndarray:
    """R2 after shuffling the protein labels of y. The fit is done in the column
    space of [centroids, 1] (QR), which gives the same result as the full fit."""
    y = np.asarray(y, float)
    Q, R = np.linalg.qr(np.column_stack([C, np.ones(len(y))]))
    A_red = np.column_stack([R, -R[:, -1]])
    ss_tot, yy = ((y - y.mean()) ** 2).sum(), (y ** 2).sum()
    out = np.empty(n_perm)
    for b in range(n_perm):
        proj = Q.T @ rng.permutation(y)
        _, rnorm = optimize.nnls(A_red, proj)
        out[b] = 1.0 - (rnorm ** 2 + yy - proj @ proj) / ss_tot
    return out


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(ranked, 1.0)
    return out


def goodness_of_fit(Z_ref, y_ref, Z_test, n_perm=N_PERM_FIT, seed=SEED_FIT) -> pd.DataFrame:
    """Share of the variance of each scaled tissue profile that is explained by a
    non-negative combination of the five culture centroids (R2), with a null from
    shuffled protein labels and Benjamini-Hochberg adjustment across neighborhoods."""
    C = centroids(Z_ref, y_ref).values.T
    rng = np.random.default_rng(seed)
    rows = []
    for name, y in zip(Z_test.index, np.asarray(Z_test, float)):
        r2 = _nnls_r2(C, y)
        null = _nnls_null_r2(C, y, n_perm, rng)
        rows.append({"neighborhood": name, "R2": r2, "R2_shuffled_median": float(np.median(null)),
                     "p": (np.sum(null >= r2) + 1) / (n_perm + 1)})
    out = pd.DataFrame(rows).set_index("neighborhood")
    out["p_BH"] = bh(out["p"].values)
    out["not_explained"] = out["p_BH"] >= ALPHA_FIT
    return out


def goodness_of_fit_cultures(X_ref, info) -> pd.DataFrame:
    """The same R2 for every held-out culture profile t_k - c_k, with centroids and
    scaling from the 80 profiles that contain neither replicate k."""
    y = info["treatment"].values
    rows = []
    for k in range(1, 6):
        test = ((info.treated_rep == k) & (info.vehicle_rep == k)).values
        train = ((info.treated_rep != k) & (info.vehicle_rep != k)).values
        mu, sd = zscore_fit(X_ref[train])
        C = centroids(zscore(X_ref[train], mu, sd), y[train]).values.T
        Zte = zscore(X_ref[test], mu, sd)
        for name, prof, t in zip(Zte.index, Zte.values, y[test]):
            rows.append({"profile": name, "treatment": t, "replicate": k, "R2": _nnls_r2(C, prof)})
    return pd.DataFrame(rows).set_index("profile")


# ---------------------------------------------------------------------------
# Knockdown proteomes (notebook 07)
# ---------------------------------------------------------------------------
KD_FILES = {
    "VSMC16": {"c": "VSMC16_cellular_TNC_TNFAIP2.pg_matrix.tsv",
               "s": "VSMC16_secretome_TNC_TNFAIP2.pg_matrix.tsv"},
    "VSMC17": {"c": "VSMC17_cellular_AEBP1.pg_matrix.tsv",
               "s": "VSMC17_secretome_AEBP1.pg_matrix.tsv"},
    "VSMC18": {"c": "VSMC18_cellular_PLK1.pg_matrix.tsv"},
}
KD_MIN_VALID = {"VSMC16": 2, "VSMC17": 3, "VSMC18": 2}     # valid values required in every condition
KD_SIRNAS = ["ctrl", "siTNC", "siTNFAIP2", "siAEBP1", "siPLK1"]   # wells with other siRNAs are not used
KD_TARGET = {"siTNC": "TNC", "siTNFAIP2": "TNFAIP2", "siAEBP1": "AEBP1", "siPLK1": "PLK1"}
KD_TREATMENT_TO_ATLAS = {"TGFb": "TGFb", "PDGFBB": "PDGFbb", "IL1B": "IL1b", "osteogenic": "Osteogenic"}
KD_TREATMENT_MARKERS = {"IL1B": ["IL6", "ICAM1"], "TGFb": ["CNN1", "SERPINE1", "COL1A1"],
                        "PDGFBB": ["MKI67", "PLK1"], "osteogenic": ["MGP"]}
KD_DOWNSHIFT = 1.8          # imputation: mean of the sample minus 1.8 SD
KD_WIDTH = 0.3              # imputation: width 0.3 SD
SEED_IMPUTE = 0


def kd_design(dataset) -> pd.DataFrame:
    """Design of one knockdown dataset: one row per run, index = run number in the file."""
    d = pd.read_csv(DATA_DIR / "knockdown" / "knockdown_design.tsv", sep="\t")
    d = d[(d.dataset == dataset) & d.siRNA.isin(KD_SIRNAS)].copy()
    d["condition"] = d.experiment + " | " + d.treatment + " | " + d.siRNA
    return d.set_index("run_number_in_file").sort_index()


def kd_load(dataset, compartment) -> pd.DataFrame:
    """DIA-NN protein-group matrix -> log2 (0 = missing); columns renamed to the
    run number at the end of the raw-file name."""
    df = pd.read_csv(DATA_DIR / "knockdown" / KD_FILES[dataset][compartment], sep="\t")
    runs = {}
    for c in df.columns:
        m = re.search(r"_(\d+)\.raw$", str(c))
        if m:
            runs[int(m.group(1))] = c
    design = kd_design(dataset)
    missing = [r for r in design.index if r not in runs]
    if missing:
        raise ValueError(f"{dataset}/{compartment}: runs {missing} of the design are not in the file")
    vals = df[[runs[r] for r in design.index]].set_axis(list(design.index), axis=1).astype(float)
    vals = np.log2(vals.where(vals > 0))
    return pd.concat([df[["Protein.Group", "Genes"]], vals], axis=1)


def kd_filter(log, design, min_valid) -> pd.DataFrame:
    """Keep protein groups with at least min_valid values in every condition."""
    ok = np.ones(len(log), bool)
    for _, runs in design.groupby("condition").groups.items():
        ok &= (log[list(runs)].notna().sum(axis=1) >= min_valid).values
    return log[ok].reset_index(drop=True)


def kd_impute(log, design, seed=SEED_IMPUTE) -> pd.DataFrame:
    """Per sample: missing values are drawn from a normal distribution with
    mean = sample mean - 1.8 SD and SD = 0.3 SD of the observed log2 values."""
    rng = np.random.default_rng(seed)
    out = log.copy()
    for run in design.index:
        col = out[run]
        miss = col.isna()
        mu, sd = col.mean(), col.std(ddof=1)
        out.loc[miss, run] = rng.normal(mu - KD_DOWNSHIFT * sd, KD_WIDTH * sd, int(miss.sum()))
    return out


def kd_gene_level(log, imputed, design):
    """One row per gene (first gene name). Several protein groups with the same gene:
    most valid values, then highest median, then first row."""
    runs = list(design.index)
    info = pd.DataFrame({"gene": first_gene(log["Genes"]).values,
                         "n_valid": log[runs].notna().sum(axis=1).values,
                         "median": imputed[runs].median(axis=1).values,
                         "row": np.arange(len(log))}).dropna(subset=["gene"])
    keep = (info.sort_values(["n_valid", "median", "row"], ascending=[False, False, True])
                .drop_duplicates("gene").sort_values("row"))
    g = keep["gene"].values
    return (log.iloc[keep["row"].values][runs].set_axis(g, axis=0),
            imputed.iloc[keep["row"].values][runs].set_axis(g, axis=0))


def kd_prepare(dataset, atlas_level: pd.Series) -> SimpleNamespace:
    """log2 -> filter -> impute -> gene level -> combine cellular proteome and secretome.

    A gene takes the compartment that was kept for it in the atlas. If that
    compartment does not contain the gene in the knockdown data, the gene is not
    available (no substitution).
    """
    design = kd_design(dataset)
    comp, counts = {}, {}
    for c in KD_FILES[dataset]:
        log = kd_load(dataset, c)
        filt = kd_filter(log, design, KD_MIN_VALID[dataset])
        imp = kd_impute(filt, design)
        raw_g, imp_g = kd_gene_level(filt, imp, design)
        comp[c] = SimpleNamespace(log_all=log, raw=raw_g, imp=imp_g)
        counts[c] = {"protein_groups": len(log), "after_filter": len(filt), "genes": len(raw_g),
                     "imputed_fraction": float(filt[list(design.index)].isna().mean().mean())}
    source = {}
    for g in sorted(set().union(*[set(v.raw.index) for v in comp.values()])):
        want = atlas_level.get(g, None)
        if want in comp and g in comp[want].raw.index:
            source[g] = want
    source = pd.Series(source, name="compartment")
    raw = pd.concat([comp[c].raw.loc[source.index[source == c]] for c in comp]).loc[source.index]
    imp = pd.concat([comp[c].imp.loc[source.index[source == c]] for c in comp]).loc[source.index]
    return SimpleNamespace(dataset=dataset, design=design, comp=comp, counts=counts, raw=raw, imp=imp, source=source)


def kd_profiles(kd, experiment):
    """log2 fold-change profiles: every treated well minus every control-siRNA
    vehicle well of the same experiment. Returns (profiles x genes, info)."""
    d = kd.design[kd.design.experiment == experiment]
    ref = d.index[(d.treatment == "vehicle") & (d.siRNA == "ctrl")]
    treated = d[d.treatment != "vehicle"]
    data, info = [], []
    for run, row in treated.iterrows():
        for r in ref:
            data.append((kd.imp[run] - kd.imp[r]).values)
            info.append({"profile": f"{kd.dataset}_{run}-{r}", "dataset": kd.dataset, "experiment": experiment,
                         "treatment": row.treatment, "siRNA": row.siRNA, "replicate": row.replicate,
                         "run": run, "vehicle_run": r})
    info = pd.DataFrame(info).set_index("profile")
    return pd.DataFrame(np.vstack(data), index=info.index, columns=kd.imp.index), info


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def set_style():
    """Figure style: Arial, 7 pt labels, 6 pt small text, 0.5 pt frame on all sides."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6,
        "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "savefig.dpi": 400, "figure.dpi": 150, "pdf.fonttype": 42})
