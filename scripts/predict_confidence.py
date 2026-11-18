#!/usr/bin/env python
"""
Step 4 -- each model's predicted mean confidence on every trial (used by Figure 5).

Needs participants.csv, decision_fits.csv and confidence_fits.csv. A few minutes per
participant (20,000 samples per trial for the evidence-based models, 1,000 for the
probability-based models, whose posterior is computed on a 300-point grid).

    python scripts/predict_confidence.py --experiment exp1

Writes results/experimentN/predictions.csv.gz: one row per analysed trial,
columns subject, trial (as in data/.../choices.csv) and one column per model.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valconf import config, confidence, data, predict, results, screening  # noqa: E402


def run(exp):
    part = results.read(exp, "participants").set_index("subject")
    s_fit = results.read(exp, "decision").set_index("subject")["s"]
    fits = results.confidence_fits(exp)
    frames = []
    subs = [s for s in screening.analysed(part.reset_index()) if s in fits]
    for i, sub in enumerate(subs, 1):
        t0 = time.time()
        prep = data.load_subject(exp, sub)
        pred = predict.predict_subject(prep, part.loc[sub, "alpha"], s_fit[sub], fits[sub])
        frames.append(pd.DataFrame({"subject": sub, "trial": prep["trials"]["trial"].to_numpy(),
                                    **{m: pred[m] for m in confidence.MODELS}}))
        print(f"[{i}/{len(subs)}] {sub}  ({time.time() - t0:.0f} s)")
    p = results.write(pd.concat(frames, ignore_index=True).round(6), exp, "predictions")
    print(f"saved {p}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", nargs="+", default=list(config.EXPERIMENTS),
                   choices=list(config.EXPERIMENTS))
    for exp in p.parse_args().experiment:
        run(exp)


if __name__ == "__main__":
    main()
