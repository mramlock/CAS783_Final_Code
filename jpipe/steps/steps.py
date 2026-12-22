# Step library for jpipe-runner 4 (tested with 4.6.0), started from the skeleton:

import json
from pathlib import Path

from jpipe_runner import Fail, JsonValue, Outcome, Pass, evidence, strategy

REQUIREMENTS = json.loads(
    (Path(__file__).resolve().parents[2] / "requirements.json").read_text(encoding="utf-8"))
R1 = REQUIREMENTS["R1_better_than_chance"]["threshold"]
R2_RECALL = REQUIREMENTS["R2_screening_operating_point"]["recall_min"]
R2_SPEC = REQUIREMENTS["R2_screening_operating_point"]["specificity_min"]
R3 = REQUIREMENTS["R3_equal_opportunity_sex"]["threshold"]
R4 = REQUIREMENTS["R4_equal_opportunity_race"]["threshold"]

# The protocol's documented cohort (proposal / baseline run): a reproducibility check.
EXPECTED_PARTICIPANTS = 5068
EXPECTED_POSITIVES = 459
EVIDENCE = "evidence.json"


def _groups(table: dict) -> str:
    return ", ".join(
        f"{name}: TPR={'n/a' if g['tpr'] is None else format(g['tpr'], '.2f')} (positives={g['positives']})"
        for name, g in table.items())


###        ###
## clinical ##
###        ###

@strategy("clinical:s", consumes=["metrics"])
def r2_recall_0_88_and_specificity_0_85(metrics: dict) -> Outcome:
    """[strategy] R2: recall >= 0.88 and specificity >= 0.85"""
    recall, spec = metrics["recall"], metrics["specificity"]
    if recall >= R2_RECALL and spec >= R2_SPEC:
        return Pass()
    return Fail(f"recall {recall:.3f} (needs >= {R2_RECALL}) and specificity {spec:.3f} "
                f"(needs >= {R2_SPEC}): below the PHQ-9 >= 10 operating point")


###          ###
## data_ready ##
###          ###

@evidence("data_ready:e1",
          observes={"participants": JsonValue(EVIDENCE, "/data/participants"),
                    "positives": JsonValue(EVIDENCE, "/data/positives")},
          produces=["cohort"])
def adult_phq_9_cohort_complete_answers_label_score_10(participants: int,
                                                       positives: int) -> Outcome:
    """[evidence] Adult PHQ-9 cohort: complete answers, label = score >= 10"""
    if participants == EXPECTED_PARTICIPANTS and positives == EXPECTED_POSITIVES:
        return Pass(cohort={"participants": participants, "positives": positives})
    return Fail(f"cohort has {participants} participants / {positives} positives, expected "
                f"{EXPECTED_PARTICIPANTS} / {EXPECTED_POSITIVES} (check the SAS near-zero fix)")


@evidence("data_ready:e2",
          observes={"data": JsonValue(EVIDENCE, "/data")},
          produces=["split"])
def stratified_60_20_20_split_without_phq_items_as_features(data: dict) -> Outcome:
    """[evidence] Stratified 60/20/20 split without PHQ items as features"""
    total = data["train"] + data["validation"] + data["test"]
    if data["leaked_features"]:
        return Fail(f"target leakage: {data['leaked_features']} used as features")
    if total != data["participants"]:
        return Fail(f"split sizes add up to {total}, not {data['participants']}")
    if abs(data["train"] / total - 0.6) > 0.01 or abs(data["test"] / total - 0.2) > 0.01:
        return Fail(f"split is {data['train']}/{data['validation']}/{data['test']}, not 60/20/20")
    if abs(data["train_positive_rate"] - data["test_positive_rate"]) > 0.01:
        return Fail("positive rate differs between train and test: split is not stratified")
    return Pass(split=data)


@strategy("data_ready:s", consumes=["cohort", "split"])
def labels_cohort_and_splits_match_the_protocol(cohort: dict, split: dict) -> Outcome:
    """[strategy] Labels, cohort and splits match the protocol"""
    if cohort["participants"] == split["participants"]:
        return Pass()
    return Fail("the split was not made from the checked cohort")


###         ###
## fair_race ##
###         ###

@evidence("fair_race:e2",
          observes={"table": JsonValue(EVIDENCE, "/tpr_by_race")},
          produces=["race_groups"])
def positive_cases_counted_in_every_race_ethnicity_group(table: dict) -> Outcome:
    """[evidence] Positive cases counted in every race/ethnicity group"""
    empty = [name for name, g in table.items() if g["positives"] == 0]
    if empty:
        return Fail(f"no positive cases in {empty}: TPR undefined, EOD cannot be computed")
    return Pass(race_groups=table)


@strategy("fair_race:s", consumes=["metrics", "race_groups"])
def r4_eod_by_race_ethnicity_0_1(metrics: dict, race_groups: dict) -> Outcome:
    """[strategy] R4: EOD by race/ethnicity <= 0.1"""
    if metrics["recall"] == 0:
        # EOD = 0 here only because every group has TPR = 0: refuse a vacuous pass.
        return Fail("no positive predictions at all: EOD = 0 is vacuous, not fair")
    if metrics["eod_race"] <= R4:
        return Pass()
    return Fail(f"EOD by race/ethnicity is {metrics['eod_race']:.3f} > {R4}. {_groups(race_groups)}")


###        ###
## fair_sex ##
###        ###

@evidence("fair_sex:e2",
          observes={"table": JsonValue(EVIDENCE, "/tpr_by_sex")},
          produces=["sex_groups"])
def positive_cases_counted_in_every_sex_group(table: dict) -> Outcome:
    """[evidence] Positive cases counted in every sex group"""
    empty = [name for name, g in table.items() if g["positives"] == 0]
    if empty:
        return Fail(f"no positive cases in {empty}: TPR undefined, EOD cannot be computed")
    return Pass(sex_groups=table)


@strategy("fair_sex:s", consumes=["metrics", "sex_groups"])
def r3_eod_by_sex_0_1(metrics: dict, sex_groups: dict) -> Outcome:
    """[strategy] R3: EOD by sex <= 0.1"""
    if metrics["recall"] == 0:
        # EOD = 0 here only because every group has TPR = 0: refuse a vacuous pass.
        return Fail("no positive predictions at all: EOD = 0 is vacuous, not fair")
    if metrics["eod_sex"] <= R3:
        return Pass()
    return Fail(f"EOD by sex is {metrics['eod_sex']:.3f} > {R3}. {_groups(sex_groups)}")


###          ###
## performant ##
###          ###

@strategy("performant:s", consumes=["metrics"])
def r1_balanced_accuracy_95_ci_lower_bound_0_5(metrics: dict) -> Outcome:
    """[strategy] R1: balanced accuracy 95% CI lower bound > 0.5"""
    ba_ci_low = metrics["balanced_accuracy_ci_low"]
    if ba_ci_low > R1:
        return Pass()
    return Fail(f"balanced accuracy 95% CI lower bound is {ba_ci_low:.3f}, not above {R1}: "
                "no better than chance")


###         ###
## screening ##
###         ###

@evidence(
    "performant:e1",
    "clinical:e1",
    "fair_sex:e1",
    "fair_race:e1",
    observes={"split": JsonValue(EVIDENCE, "/split"),
              "metrics": JsonValue(EVIDENCE, "/metrics"),
              "ba_ci_low": JsonValue(EVIDENCE, "/balanced_accuracy_ci_low")},
    produces=["metrics"],
)
def held_out_test_predictions_of_the_selected_model(split: str, metrics: dict,
                                                    ba_ci_low: float) -> Outcome:
    """[evidence] Held-out test predictions of the selected model"""
    if split != "test":
        return Fail(f"metrics come from the {split} split, not the held-out test set")
    if metrics["n"] <= 0:
        return Fail("no test predictions")
    return Pass(metrics={**metrics, "balanced_accuracy_ci_low": ba_ci_low})


@strategy("screening:assembleStrategy")
def data_performance_clinical_and_fairness_requirements_all_hold() -> Outcome:
    """[strategy] Data, performance, clinical and fairness requirements all hold
    """
    return Pass()
