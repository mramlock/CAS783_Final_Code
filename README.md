# Evaluating and Justifying Fairness in Mental Health Prediction Models Using jPipe

CAS 783 course project, Ahmed Maher, McMaster University.

A logistic regression model predicts a positive depression screen (PHQ-9 score of 10 or more) from NHANES 2017-2018 data. Five configurations are compared on performance and on fairness by sex and race/ethnicity. jPipe then checks each one against four requirements set in `requirements.json`.

The model predicts a screening result, not a clinical diagnosis.

## Files

| File | What it does |
|---|---|
| `common.py` | Data loading and cleaning, the 60/20/20 split and the metrics, shared by the other scripts |
| `experiment.py` | Trains and evaluates the five configurations (A to E) and writes `results/` |
| `requirements.json` | The four requirements (R1 to R4) with their sources, and the model selection rule |
| `run_jpipe.py` | Runs the jPipe justification on a configuration's test results and saves the diagram and report |
| `make_fig_group_tpr_all5.py` | Plots the true positive rate of each group for all five configurations |
| `jpipe/screening.jd`, `jpipe/justifications/*.jd` | The justification model |
| `jpipe/screening.json`, `.png`, `.svg` | The compiled justification and its diagram |
| `jpipe/steps/steps.py` | The executable checks behind the justification |
| `jpipe/steps/evidence.json` | The test results of the last configuration checked (overwritten by `run_jpipe.py`) |
| `results/` | The saved results, jPipe reports and jPipe diagrams |
| `*_J.xpt`, `*_J.XPT` | The 11 NHANES 2017-2018 data files, from the CDC |

## Configurations

| Name | Method |
|---|---|
| `A_baseline` | Logistic regression with a 0.5 threshold |
| `B_class_weight` | Balanced class weights |
| `C_reweighing` | Reweighing by sex and race/ethnicity |
| `D_threshold` | One threshold tuned by cross-validation |
| `E_group_threshold` | Separate thresholds by race/ethnicity |

## Run the experiment

The saved results were produced with Python 3.14, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5 and matplotlib 3.11.2. scikit-learn must be below 1.12, because version 1.12 removes the `liblinear` solver used here. Versions close to that limit show a warning about this, which can be ignored. Run these commands from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas "scikit-learn<1.12" matplotlib

python3 experiment.py
python3 make_fig_group_tpr_all5.py
```

`experiment.py` overwrites the saved files in `results/`. `make_fig_group_tpr_all5.py` saves `fig_group_tpr_all5.png` there.

## Run jPipe

This needs jpipe-runner 4.6, which requires Python 3.11 or later, and Graphviz for the diagrams:

```bash
brew tap jpipe-mcscert/mcscert
brew install jpipe jpipe-runner graphviz

python3 run_jpipe.py                # the selected configuration (E_group_threshold)
python3 run_jpipe.py A_baseline     # one configuration by name
python3 run_jpipe.py all            # all five
```

After editing a `.jd` file, compile the justification again:

```bash
cd jpipe
jpipe process -m screening -i screening.jd -f json -o screening.json
jpipe process -m screening -i screening.jd -f png  -o screening.png
```

## Expected results

There are 5,068 participants, 459 of them with a positive screen. The split is 3,040 training, 1,014 validation and 1,014 test.

Results were produced on a M5 Pro MacBook Pro (Apple silicon, macOS) with Python 3.14, numpy 2.5.5, pandas 3.1.2 and scikit-learn 1.10.0.

Results on the test set:

| Configuration | Accuracy | Balanced accuracy | Recall | Specificity | Sex EOD | Race EOD |
|---|---|---|---|---|---|---|
| A. Baseline | 0.905 | 0.503 | 0.011 | 0.995 | 0.016 | 0.125 |
| B. Class weighting | 0.677 | 0.651 | 0.620 | 0.682 | 0.078 | 0.800 |
| C. Reweighing | 0.688 | 0.633 | 0.565 | 0.701 | 0.047 | 0.675 |
| D. Threshold adjustment | 0.641 | 0.666 | 0.696 | 0.636 | 0.056 | 0.800 |
| E. Group-specific thresholds (selected) | 0.604 | 0.650 | 0.707 | 0.593 | 0.059 | 0.800 |

EOD is the equal opportunity difference: the largest gap in true positive rate between groups.

The jPipe verdict is `fail` for every configuration, because none meets all four requirements. For configuration E, 11 elements pass, 2 fail (R2 and R4) and 4 are skipped. Results can vary slightly with different Python or package versions. In my runs, only configurations D and E changed, by less than 0.01 in accuracy, balanced accuracy and specificity, and no requirement changed between pass and fail.

## Limitations

- Some groups have very few positive screens in the test set, so the race EOD is unstable.
- The analysis does not use the NHANES survey weights, so the results are not population estimates.
- Questions that nearly restate the outcome were left out of the predictors: the PHQ-9 items, having told a doctor about trouble sleeping (`SLQ050`), having seen a mental health professional (`HUQ090`) and antidepressant use.
- Passing a jPipe check shows that the stated requirement holds on this test set. It does not show that the model is fair in general or clinically valid.

## AI assistance

Claude (Anthropic) was used as an assistant during this project. It helped implement the code, including the data preparation, the five model configurations, the jPipe justification files and checks, and the figure scripts. The research idea, the problem setup and the overall approach were my own. I reviewed, ran and verified the code and results myself, and all reported numbers match my own runs of the submitted code.
