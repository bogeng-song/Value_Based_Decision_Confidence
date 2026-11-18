#!/usr/bin/env python
"""
Step 3 -- confidence stage: fit the seven confidence models to every analysed participant.

Needs participants.csv (step 1) and decision_fits.csv (step 2). About five minutes
per participant, most of it simulating the 10,000 samples per trial once.

    python scripts/fit_confidence_stage.py --experiment exp1
    python scripts/fit_confidence_stage.py --experiment exp1 --models RASE PE Top2Diff

Writes results/experimentN/confidence_fits.csv after every participant; a rerun
skips participants already in it (use --refit to start over).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valconf import config, confidence, data, results, screening  # noqa: E402


def run(exp, subjects=None, models=confidence.MODELS, refit=False):
    part = results.read(exp, "participants").set_index("subject")
    s_fit = results.read(exp, "decision").set_index("subject")["s"]
    todo = screening.analysed(part.reset_index())
    if subjects:
        todo = [s for s in todo if s in subjects]
    missing = [s for s in todo if s not in s_fit.index]
    if missing:
        raise SystemExit(f"no decision-stage fit for {missing}: run fit_decision_stage.py first")

    done = pd.DataFrame(columns=results.CONF_COLUMNS)
    if not refit and results.path(exp, "confidence").exists():
        done = results.read(exp, "confidence")
    todo = [s for s in todo if s not in set(done.subject)]
    print(f"{config.EXPERIMENTS[exp]['label']}: {len(todo)} participant(s) to fit")

    for i, sub in enumerate(todo, 1):
        t0 = time.time()
        alpha, s = part.loc[sub, "alpha"], s_fit[sub]
        print(f"[{i}/{len(todo)}] {sub}  (alpha = {alpha:.5f}, s = {s:.3f})")
        fits = confidence.fit_subject(data.load_subject(exp, sub), alpha, s, models=models)
        done = pd.concat([done, pd.DataFrame(results.confidence_rows(sub, fits))],
                         ignore_index=True)
        results.write(done.sort_values(["subject", "model"]), exp, "confidence")
        best = min(fits, key=lambda m: fits[m]["bic"])
        print(f"    best model {best}   ({(time.time() - t0) / 60:.1f} min)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", nargs="+", default=list(config.EXPERIMENTS),
                   choices=list(config.EXPERIMENTS))
    p.add_argument("--subjects", nargs="+", help="fit only these participants")
    p.add_argument("--models", nargs="+", default=list(confidence.MODELS),
                   choices=list(confidence.MODELS))
    p.add_argument("--refit", action="store_true", help="ignore existing fits")
    a = p.parse_args()
    for exp in a.experiment:
        run(exp, a.subjects, a.models, a.refit)


if __name__ == "__main__":
    main()
