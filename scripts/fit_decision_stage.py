#!/usr/bin/env python
"""
Step 2 -- decision stage: fit the extra decision noise s for every participant.

Needs results/experimentN/participants.csv (step 1) for alpha and the participant
set. Each fit takes about one to three minutes (PyBADS, 3 restarts x 200 evaluations,
50,000 Monte Carlo samples per trial).

    python scripts/fit_decision_stage.py --experiment exp1
    python scripts/fit_decision_stage.py --experiment exp1 --subjects sub02 sub03

Writes results/experimentN/decision_fits.csv after every participant; a rerun
skips participants already in it (use --refit to start over).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valconf import config, data, decision, results, screening  # noqa: E402


def run(exp, subjects=None, refit=False):
    part = results.read(exp, "participants")
    alpha = part.set_index("subject")["alpha"]
    todo = screening.eligible(part, "decision")
    if subjects:
        todo = [s for s in todo if s in subjects]

    done = pd.DataFrame()
    if not refit and results.path(exp, "decision").exists():
        done = results.read(exp, "decision")
    rows = done.to_dict("records")
    todo = [s for s in todo if s not in set(done.get("subject", []))]
    print(f"{config.EXPERIMENTS[exp]['label']}: {len(todo)} participant(s) to fit")

    for i, sub in enumerate(todo, 1):
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {sub}  (alpha = {alpha[sub]:.5f})")
        fit = decision.fit(data.load_subject(exp, sub), alpha[sub])
        rows.append({"subject": sub, "s": fit["s"], "neg_logL": fit["neg_logL"],
                     "bic": fit["bic"], "n_trials": fit["n_trials"]})
        results.write(pd.DataFrame(rows).sort_values("subject"), exp, "decision")
        print(f"    s = {fit['s']:.3f}   ({(time.time() - t0) / 60:.1f} min)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", nargs="+", default=list(config.EXPERIMENTS),
                   choices=list(config.EXPERIMENTS))
    p.add_argument("--subjects", nargs="+", help="fit only these participants")
    p.add_argument("--refit", action="store_true", help="ignore existing fits")
    a = p.parse_args()
    for exp in a.experiment:
        run(exp, a.subjects, a.refit)


if __name__ == "__main__":
    main()
