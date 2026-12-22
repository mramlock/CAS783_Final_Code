"""Shared data loading, splitting and metric code for the CAS 783 project.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42

# Which predictors to use. Set before running, e.g.  FEATURE_SET=demographic python3 experiment.py
#   extended    (default, primary analysis): demographics + health/lifestyle variables
#   demographic (earlier exploratory run):   age, income-to-poverty ratio, sex, race/ethnicity
FEATURE_SET = os.environ.get("FEATURE_SET", "extended")
if FEATURE_SET not in ("extended", "demographic"):
    raise ValueError("FEATURE_SET must be 'extended' or 'demographic'")
RESULTS = ROOT / ("results" if FEATURE_SET == "extended" else "results_demographic")

PHQ = [f"DPQ{i:03d}" for i in range(10, 100, 10)]

# The predictor list was fixed on 2026-12-13 BEFORE any model was trained on it.
# Each entry: file, column, kind ("num" or "cat"), codes that mean refused/don't know.
# Deliberately excluded (too close to the outcome, see README.md):
#   DPQ010-DPQ100 (the questionnaire itself), SLQ050 (told a doctor about trouble sleeping:
#   duplicates PHQ item 3), HUQ090 (saw a mental health professional), any antidepressant use.
DEMOGRAPHIC = [
    ("DEMO_J", "RIDAGEYR", "num", ()),   # age in years (80 = 80+)
    ("DEMO_J", "INDFMPIR", "num", ()),   # family income / poverty line (capped at 5)
    ("DEMO_J", "RIAGENDR", "cat", ()),   # sex (protected attribute)
    ("DEMO_J", "RIDRETH3", "cat", ()),   # race/ethnicity (protected attribute)
]
HEALTH = [
    ("DEMO_J", "DMDEDUC2", "cat", (7, 9)),     # education (adults 20+)
    ("DEMO_J", "DMDMARTL", "cat", (77, 99)),   # marital status
    ("DEMO_J", "DMDHHSIZ", "num", ()),         # people in household
    ("DEMO_J", "DMDBORN4", "cat", (77, 99)),   # born in the US or elsewhere
    ("SLQ_J", "SLD012", "num", ()),            # usual sleep hours on workdays
    ("HUQ_J", "HUQ010", "num", (7, 9)),        # self-rated general health, 1 excellent .. 5 poor
    ("DIQ_J", "DIQ010", "cat", (7, 9)),        # ever told: diabetes
    ("BPQ_J", "BPQ020", "cat", (7, 9)),        # ever told: high blood pressure
    ("MCQ_J", "MCQ010", "cat", (7, 9)),        # ever told: asthma
    ("MCQ_J", "MCQ220", "cat", (7, 9)),        # ever told: cancer
    ("ALQ_J", "ALQ121", "cat", (77, 99)),      # how often drank alcohol, past 12 months
    ("SMQ_J", "SMQ020", "cat", (7, 9)),        # smoked at least 100 cigarettes in life
    ("SMQ_J", "SMQ040", "cat", (7, 9)),        # smokes now (every day / some days / not at all)
    ("PAQ_J", "PAQ650", "cat", (7, 9)),        # vigorous recreational activity
    ("PAQ_J", "PAQ665", "cat", (7, 9)),        # moderate recreational activity
    ("BMX_J", "BMXBMI", "num", ()),            # body mass index (measured)
]
SPEC = DEMOGRAPHIC + (HEALTH if FEATURE_SET == "extended" else [])
FEATURES_NUM = [c for _, c, kind, _ in SPEC if kind == "num"]
FEATURES_CAT = [c for _, c, kind, _ in SPEC if kind == "cat"]
FEATURES = FEATURES_NUM + FEATURES_CAT

SEX_LABELS = {1: "Male", 2: "Female"}
RACE_LABELS = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multiracial",
}


def _find(name):
    """Find DEMO_J.xpt / DEMO_J.XPT regardless of letter case (Linux is case-sensitive)."""
    for candidate in ROOT.iterdir():
        if candidate.name.lower() == name.lower():
            return candidate
    raise FileNotFoundError(f"{name} not found next to {__file__}")


def load_data(verbose=True):
    """Load, merge and label NHANES 2017-2018."""
    demo = pd.read_sas(_find("DEMO_J.xpt"))
    dpq = pd.read_sas(_find("DPQ_J.xpt"))

    demo_cols = [c for f, c, _, _ in SPEC if f == "DEMO_J"]
    df = demo[["SEQN"] + demo_cols].merge(dpq[["SEQN"] + PHQ], on="SEQN", how="inner")
    df = df.loc[df["RIDAGEYR"] >= 18].copy()

    # SAS zeros can be decoded as ~5.4e-79: fix them BEFORE filtering.
    df[PHQ] = df[PHQ].mask(df[PHQ].abs() < 1e-10, 0.0)
    df[PHQ] = df[PHQ].where(df[PHQ].isin([0, 1, 2, 3]))  # 7/9 = refused / don't know
    df = df.dropna(subset=PHQ).copy()

    df["phq9_score"] = df[PHQ].sum(axis=1)
    df["screen_positive"] = (df["phq9_score"] >= 10).astype(int)

    # Health files are LEFT-joined: the cohort stays exactly the same; a person missing
    # from a file (or not asked a question) gets a missing value, handled by imputation.
    for name in sorted({f for f, _, _, _ in SPEC if f != "DEMO_J"}):
        cols = [c for f, c, _, _ in SPEC if f == name]
        extra = pd.read_sas(_find(f"{name}.xpt"))[["SEQN"] + cols]
        df = df.merge(extra, on="SEQN", how="left")

    for _, column, _, invalid in SPEC:
        df[column] = df[column].mask(df[column].abs() < 1e-10, 0.0)   # same SAS zero issue
        if invalid:
            df[column] = df[column].where(~df[column].isin(invalid))

    if verbose:
        print("Demographics rows:", len(demo))
        print("Depression questionnaire rows:", len(dpq))
        print("Participants after cleaning:", len(df))
        print("Outcome counts:", df["screen_positive"].value_counts().sort_index().to_dict())
        print("Feature set:", FEATURE_SET, f"({len(FEATURES)} predictors)")
        missing = df[FEATURES].isna().mean()
        if missing.any():
            print("Share missing (imputed):", {k: round(v, 3) for k, v in missing.items() if v > 0})
    return df


def split_data(df):
    """Stratified 60/20/20 split, identical to the baseline script (random_state=42)."""
    X = df[FEATURES].copy()
    y = df["screen_positive"]

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED, stratify=y_dev)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocess():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), FEATURES_NUM),
        ("categorical", Pipeline([
            # "missing / not asked" becomes its own category (e.g. SMQ040 for never-smokers)
            ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), FEATURES_CAT),
    ])


# ---------------------------------------------------------------- metrics

def group_tprs(y_true, y_pred, groups, labels):
    """True positive rate per group, with the number of actual positives in each group."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups).astype(int)
    out = {}
    for code in sorted(np.unique(groups)):
        mask = (groups == code) & (y_true == 1)
        n_pos = int(mask.sum())
        name = labels.get(int(code), str(code))
        out[name] = {
            "n": int((groups == code).sum()),
            "positives": n_pos,
            "tpr": float(y_pred[mask].mean()) if n_pos > 0 else None,
        }
    return out


def group_aucs(y_true, prob, groups, labels):
    """ROC AUC per group, with its positive/negative counts. A group with no positives or
    no negatives has no AUC (None). Shows whether a group is ranked worse, which no
    threshold can fix, or only needs a different cut-off."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    groups = np.asarray(groups).astype(int)
    out = {}
    for code in sorted(np.unique(groups)):
        mask = groups == code
        n_pos = int((y_true[mask] == 1).sum())
        n_neg = int((y_true[mask] == 0).sum())
        name = labels.get(int(code), str(code))
        out[name] = {
            "n": int(mask.sum()),
            "positives": n_pos,
            "negatives": n_neg,
            "auc": float(roc_auc_score(y_true[mask], prob[mask])) if n_pos and n_neg else None,
        }
    return out


def eod(tpr_table):
    """Equal Opportunity Difference: max minus min TPR over groups with >= 1 positive."""
    values = [g["tpr"] for g in tpr_table.values() if g["tpr"] is not None]
    return float(max(values) - min(values)) if len(values) >= 2 else None


def metrics(y_true, y_pred, prob, sex, race, group_auc=True):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    sex_t = group_tprs(y_true, y_pred, sex, SEX_LABELS)
    race_t = group_tprs(y_true, y_pred, race, RACE_LABELS)
    out = {
        "n": int(len(y_true)),
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "fnr": float(fn / (tp + fn)) if tp + fn else None,
        "predicted_positive": int(tp + fp),
        "eod_sex": eod(sex_t),
        "eod_race": eod(race_t),
        "tpr_by_sex": sex_t,
        "tpr_by_race": race_t,
    }
    if group_auc:  # skipped inside the bootstrap, which does not use it
        out["auc_by_sex"] = group_aucs(y_true, prob, sex, SEX_LABELS)
        out["auc_by_race"] = group_aucs(y_true, prob, race, RACE_LABELS)
    return out


def bootstrap_ci(y_true, y_pred, prob, sex, race, n_boot=1000, seed=SEED):
    """95% percentile bootstrap intervals for the headline metrics (resampling participants)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, prob = map(np.asarray, (y_true, y_pred, prob))
    sex, race = np.asarray(sex), np.asarray(race)
    keys = ["accuracy", "recall", "specificity", "f1", "balanced_accuracy", "eod_sex", "eod_race"]
    draws = {k: [] for k in keys}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = metrics(y_true[idx], y_pred[idx], prob[idx], sex[idx], race[idx], group_auc=False)
        for k in keys:
            if m[k] is not None:
                draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items() if v}
