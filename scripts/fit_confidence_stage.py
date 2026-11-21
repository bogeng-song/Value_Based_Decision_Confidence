#!/usr/bin/env python
"""
Step 3 -- confidence stage: fit the seven confidence models to every analysed participant.

Needs participants.csv (step 1) and decision_fits.csv (step 2). About five minutes
per participant, most of it simulating the 10,000 samples per trial once.

    python scripts/fit_confidence_stage.py --experiment exp1
    python scripts/fit_confidence_stage.py --experiment exp1 --models RASE PE Top2Diff

Writes results/experimentN/confidence_fits.csv after every participant. By default,
a rerun fits only the missing participant-model pairs. With --refit, successful
fits replace the selected rows and all other rows are preserved.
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
    participants = screening.analysed(part.reset_index())
    if subjects:
        participants = [sub for sub in participants if sub in subjects]

    done = pd.DataFrame(columns=results.CONF_COLUMNS)
    if results.path(exp, "confidence").exists():
        done = results.read(exp, "confidence")
    completed = set(zip(done["subject"], done["model"]))
    models = tuple(dict.fromkeys(models))
    todo = {}
    for sub in participants:
        pending = [model for model in models if refit or (sub, model) not in completed]
        if pending:
            todo[sub] = pending
    print(f"{config.EXPERIMENTS[exp]['label']}: {len(todo)} participant(s) to fit")
    if not todo:
        return

    s_fit = results.read(exp, "decision").set_index("subject")["s"]
    missing = [sub for sub in todo if sub not in s_fit.index]
    if missing:
        raise SystemExit(f"no decision-stage fit for {missing}: run fit_decision_stage.py first")

    for i, (sub, pending) in enumerate(todo.items(), 1):
        t0 = time.time()
        alpha, s = part.loc[sub, "alpha"], s_fit[sub]
        print(f"[{i}/{len(todo)}] {sub}  (alpha = {alpha:.5f}, s = {s:.3f})")
        fits = confidence.fit_subject(data.load_subject(exp, sub), alpha, s, models=pending)
        new_rows = pd.DataFrame(results.confidence_rows(sub, fits))
        if new_rows.empty:
            continue

        replaced = done["subject"].eq(sub) & done["model"].isin(new_rows["model"])
        done = pd.concat([done.loc[~replaced], new_rows], ignore_index=True)
        results.write(done.sort_values(["subject", "model"]), exp, "confidence")
        best = min(fits, key=lambda m: fits[m]["bic"])
        print(f"    best model fitted: {best}   ({(time.time() - t0) / 60:.1f} min)")


def main():
    p = argparse.ArgumentParser(
        description="Fit confidence models for analysed participants.",
        epilog="By default, fit only missing participant-model pairs in each experiment. "
               "Save results after each participant.")
    p.add_argument("--experiment", nargs="+", default=list(config.EXPERIMENTS),
                   choices=list(config.EXPERIMENTS), help="experiments to fit (default: both)")
    p.add_argument("--subjects", nargs="+", help="fit only these participants")
    p.add_argument("--models", nargs="+", default=list(confidence.MODELS),
                   choices=list(confidence.MODELS), help="models to fit (default: all seven)")
    p.add_argument("--refit", action="store_true",
                   help="recompute only the selected pairs and replace their saved rows "
                        "after successful fits, preserving all other rows")
    a = p.parse_args()
    for exp in dict.fromkeys(a.experiment):
        run(exp, a.subjects, a.models, a.refit)


if __name__ == "__main__":
    main()
