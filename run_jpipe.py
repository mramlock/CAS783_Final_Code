"""Step 3: run the jPipe justification on one configuration's held-out test evidence.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / ("results" if os.environ.get("FEATURE_SET", "extended") == "extended" else "results_demographic")
JPIPE = ROOT / "jpipe"


def run(config):
    source = RESULTS / f"evidence_{config}.json"
    if not source.exists():
        sys.exit(f"{source} not found: run experiment.py first")
    shutil.copyfile(source, JPIPE / "steps" / "evidence.json")
    diagram = RESULTS / f"jpipe_{config}.png"
    report = RESULTS / f"jpipe_{config}.json"
    command = ["jpipe-runner", "--library", "steps/steps.py",
               "--diagram", str(diagram), "--report", str(report), "screening.json"]
    print(f"\n######## {config} ########")
    print("$ (cd jpipe &&", " ".join(command[:-1]), "screening.json)")
    result = subprocess.run(command, cwd=JPIPE, text=True, capture_output=True)
    print(result.stdout, result.stderr, sep="")
    return result.returncode


def main():
    if shutil.which("jpipe-runner") is None:
        sys.exit("jpipe-runner not found on PATH (see the install note at the top of this file)")
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    exp = json.loads((RESULTS / "experiment_results.json").read_text())
    configs = list(exp["labels"]) if arg == "all" else [arg or exp["selected"]]
    for config in configs:
        run(config)


if __name__ == "__main__":
    main()
