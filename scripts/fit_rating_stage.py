#!/usr/bin/env python
"""
Step 1 -- rating stage and participant exclusion.

For every participant: fit the rating-noise scale alpha (sigma = alpha * mu * (100 - mu)),
compute the exclusion metrics, and apply the rules in valconf/config.py.

    python scripts/fit_rating_stage.py                 # both experiments
    python scripts/fit_rating_stage.py --experiment exp1

Writes results/experimentN/participants.csv. Takes a few seconds.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valconf import config, data, rating, results, screening  # noqa: E402


def run(exp):
    rows = []
    for sub in data.subjects(exp):
        prep = data.load_subject(exp, sub)
        fit = rating.fit_alpha(prep["item_stats"])
        rows.append({"subject": sub, **screening.metrics(prep),
                     "alpha": fit["alpha"], "alpha_r2": fit["r2"]})
    table = screening.apply_rules(screening.to_frame(rows))
    p = results.write(table, exp, "participants")

    print(f"{config.EXPERIMENTS[exp]['label']}: {len(table)} participants, "
          f"{int(table.analysed.sum())} analysed -> {p}")
    for stage in ("rating", "decision", "confidence"):
        out = table[table.excluded_at == stage]
        if len(out):
            print(f"  excluded before the {stage} stage: {len(out)}")
            for r in out.itertuples():
                print(f"    {r.subject}: {r.reason}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", nargs="+", default=list(config.EXPERIMENTS),
                   choices=list(config.EXPERIMENTS))
    for exp in p.parse_args().experiment:
        run(exp)


if __name__ == "__main__":
    main()
