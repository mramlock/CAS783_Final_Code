"""Step 2: disciplined comparison of the baseline and established mitigation methods.

"""
import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from common import (FEATURES, PHQ, RESULTS, SEED, bootstrap_ci, load_data, make_preprocess, metrics,
                    split_data)

CONFIGS = ["A_baseline", "B_class_weight", "C_reweighing", "D_threshold", "E_group_threshold"]
LABELS = {
    "A_baseline": "A. Baseline (t=0.5)",
    "B_class_weight": "B. Class weighting",
    "C_reweighing": "C. Reweighing (sex x race)",
    "D_threshold": "D. Threshold (CV-tuned)",
    "E_group_threshold": "E. Group thresholds (race)",
}
MIN_GROUP_POSITIVES = 5  # below this, a group keeps the global threshold (too few to tune)


def new_pipeline(class_weight=None):
    return Pipeline([
        ("preprocess", make_preprocess()),
        ("classifier", LogisticRegression(solver="liblinear", max_iter=2000,
                                          random_state=SEED, class_weight=class_weight)),
    ])


def reweighing_weights(X, y):
    """Kamiran & Calders (2012) weights w(g,y) = P(g)P(y)/P(g,y), g = sex x race,
    multiplied by inverse class frequency so both classes carry equal total weight."""
    g = X["RIAGENDR"].astype(int).astype(str) + "_" + X["RIDRETH3"].astype(int).astype(str)
    y = np.asarray(y)
    w = np.ones(len(y))
    for gv in g.unique():
        for yv in (0, 1):
            mask = (g.values == gv) & (y == yv)
            if mask.sum() == 0:
                continue
            w[mask] = (g.values == gv).mean() * (y == yv).mean() / mask.mean()
    for yv in (0, 1):
        w[y == yv] *= len(y) / (2 * (y == yv).sum())
    return w


def best_threshold(y, prob):
    """Threshold maximising balanced accuracy (= Youden's J) on the given probabilities."""
    y = np.asarray(y)
    candidates = np.unique(np.round(prob, 4))
    best_t, best_score = 0.5, -1.0
    for t in candidates:
        pred = prob >= t
        tpr = pred[y == 1].mean()
        tnr = (~pred[y == 0]).mean()
        if (tpr + tnr) / 2 > best_score:
            best_t, best_score = float(t), (tpr + tnr) / 2
    return best_t


def group_thresholds(y, prob, race, global_t):
    """Per-race thresholds so every group's TPR reaches the pooled TPR obtained at global_t."""
    y, race = np.asarray(y), np.asarray(race).astype(int)
    target = (prob[y == 1] >= global_t).mean()
    out = {}
    for code in np.unique(race):
        pos = np.sort(prob[(race == code) & (y == 1)])[::-1]
        if len(pos) < MIN_GROUP_POSITIVES:
            out[int(code)] = global_t
            continue
        k = max(1, math.ceil(target * len(pos)))
        out[int(code)] = float(pos[k - 1])
    return out


class Model:
    """Fits one configuration on a training set; thresholds come from inner CV on that set."""

    def __init__(self, name):
        self.name = name
        self.threshold = 0.5
        self.group_t = None

    def fit(self, X, y):
        cw = "balanced" if self.name == "B_class_weight" else None
        self.pipe = new_pipeline(cw)
        if self.name == "C_reweighing":
            self.pipe.fit(X, y, classifier__sample_weight=reweighing_weights(X, y))
        else:
            self.pipe.fit(X, y)
        if self.name in ("D_threshold", "E_group_threshold"):
            oof = np.zeros(len(y))
            inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
            for tr, va in inner.split(X, y):
                p = new_pipeline().fit(X.iloc[tr], y.iloc[tr])
                oof[va] = p.predict_proba(X.iloc[va])[:, 1]
            self.threshold = best_threshold(y, oof)
            if self.name == "E_group_threshold":
                self.group_t = group_thresholds(y, oof, X["RIDRETH3"], self.threshold)
        return self

    def proba(self, X):
        return self.pipe.predict_proba(X)[:, 1]

    def predict(self, X):
        prob = self.proba(X)
        if self.group_t is None:
            return (prob >= self.threshold).astype(int)
        t = X["RIDRETH3"].astype(int).map(self.group_t).fillna(self.threshold).to_numpy()
        return (prob >= t).astype(int)


def evaluate(model, X, y):
    prob = model.proba(X)
    pred = model.predict(X)
    sex, race = X["RIAGENDR"].astype(int), X["RIDRETH3"].astype(int)
    m = metrics(y, pred, prob, sex, race)
    m["ci95"] = bootstrap_ci(y, pred, prob, sex, race)
    return m


def cross_validate(name, X, y):
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    prob, pred = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    folds = []
    for tr, va in outer.split(X, y):
        model = Model(name).fit(X.iloc[tr], y.iloc[tr])
        prob[va], pred[va] = model.proba(X.iloc[va]), model.predict(X.iloc[va])
        fm = metrics(y.iloc[va], pred[va], prob[va], X["RIAGENDR"].iloc[va], X["RIDRETH3"].iloc[va])
        folds.append({k: fm[k] for k in ("balanced_accuracy", "recall", "eod_sex", "eod_race")})
    pooled = metrics(y, pred, prob, X["RIAGENDR"].astype(int), X["RIDRETH3"].astype(int))
    pooled["fold_sd"] = {k: float(np.std([f[k] for f in folds if f[k] is not None]))
                         for k in folds[0]}
    return pooled


def short(m):
    return (f"acc={m['accuracy']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
            f"rec={m['recall']:.3f} spec={m['specificity']:.3f} prec={m['precision']:.3f} "
            f"F1={m['f1']:.3f} AUC={m['roc_auc']:.3f} FN={m['fn']} "
            f"EOD_sex={m['eod_sex']:.3f} EOD_race={m['eod_race']:.3f}")


def main():
    RESULTS.mkdir(exist_ok=True)
    reqs = json.loads((RESULTS.parent / "requirements.json").read_text())
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # ---- 1. selection by cross-validation on the training set only
    print("\n=== 5-fold CV on training set (n=%d) ===" % len(y_train))
    cv = {}
    for name in CONFIGS:
        cv[name] = cross_validate(name, X_train, y_train)
        print(f"{name:18s} {short(cv[name])}")

    # Amendment (see requirements.json): a model must beat chance before fairness can count;
    # otherwise the all-negative baseline passes EOD = 0 vacuously.
    rule_v1 = [n for n in CONFIGS if cv[n]["eod_sex"] <= reqs["R3_equal_opportunity_sex"]["threshold"]
               and cv[n]["eod_race"] <= reqs["R4_equal_opportunity_race"]["threshold"]]
    print("Original rule would select:", max(rule_v1 or CONFIGS, key=lambda n: cv[n]["balanced_accuracy"]),
          "(eligible:", rule_v1, ")")
    non_degenerate = [n for n in CONFIGS if cv[n]["balanced_accuracy"] > 0.5]
    eligible = [n for n in non_degenerate if cv[n]["eod_sex"] <= reqs["R3_equal_opportunity_sex"]["threshold"]
                and cv[n]["eod_race"] <= reqs["R4_equal_opportunity_race"]["threshold"]]
    pool = eligible or non_degenerate
    selected = max(pool, key=lambda n: cv[n]["balanced_accuracy"])
    selection = {"selected": selected, "eligible_by_cv_fairness": eligible,
                 "original_rule_eligible": rule_v1,
                 "cv_balanced_accuracy": {n: cv[n]["balanced_accuracy"] for n in CONFIGS},
                 "rule": reqs["selection_rule"], "amendment": reqs["selection_rule_amendment"]["what"]}
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))
    print("\nSelected (locked before validation/test):", selected, "| CV-eligible:", eligible)

    # ---- 2. fit every configuration on the full training set
    models = {name: Model(name).fit(X_train, y_train) for name in CONFIGS}
    for name in ("D_threshold", "E_group_threshold"):
        print(f"{name} threshold={models[name].threshold:.4f} group thresholds={models[name].group_t}")

    # ---- 3. validation: one confirmation pass
    print("\n=== Validation set (n=%d), single pass ===" % len(y_val))
    val = {name: evaluate(models[name], X_val, y_val) for name in CONFIGS}
    for name in CONFIGS:
        print(f"{name:18s} {short(val[name])}")

    # ---- 4. test: touched once, at the end
    print("\n=== Final held-out test set (n=%d), evaluated once ===" % len(y_test))
    test = {name: evaluate(models[name], X_test, y_test) for name in CONFIGS}
    for name in CONFIGS:
        flag = "  <- selected" if name == selected else ""
        print(f"{name:18s} {short(test[name])}{flag}")

    thresholds = {n: {"threshold": models[n].threshold, "group_thresholds": models[n].group_t}
                  for n in CONFIGS}
    out = {"labels": LABELS, "selected": selected, "cv_train": cv, "validation": val,
           "test": test, "thresholds": thresholds,
           "counts": {"participants": int(len(df)), "positives": int(df["screen_positive"].sum()),
                      "train": int(len(y_train)), "validation": int(len(y_val)),
                      "test": int(len(y_test)),
                      "positives_train": int(y_train.sum()), "positives_validation": int(y_val.sum()),
                      "positives_test": int(y_test.sum())}}
    (RESULTS / "experiment_results.json").write_text(json.dumps(out, indent=2))
    write_jpipe_evidence(out, df)
    print("\nSaved results/experiment_results.json and results/evidence_<config>.json")
    print("Results ignore NHANES survey weights/strata/clusters: not population estimates.")


def write_jpipe_evidence(out, df):
    """One flat evidence file per configuration: the facts the jPipe step library observes."""
    leak = [c for c in PHQ + ["phq9_score", "screen_positive"] if c in FEATURES]
    for name in CONFIGS:
        m = out["test"][name]
        evidence = {
            "configuration": name,
            "split": "test",
            "data": {**out["counts"], "leaked_features": leak,
                     "test_positive_rate": out["counts"]["positives_test"] / out["counts"]["test"],
                     "train_positive_rate": out["counts"]["positives_train"] / out["counts"]["train"]},
            "metrics": {k: m[k] for k in ("n", "accuracy", "recall", "specificity", "precision", "f1",
                                          "balanced_accuracy", "roc_auc", "fn", "fnr",
                                          "eod_sex", "eod_race")},
            "balanced_accuracy_ci_low": m["ci95"]["balanced_accuracy"][0],
            "tpr_by_sex": m["tpr_by_sex"],
            "tpr_by_race": m["tpr_by_race"],
            "auc_by_sex": m["auc_by_sex"],
            "auc_by_race": m["auc_by_race"],
        }
        (RESULTS / f"evidence_{name}.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
