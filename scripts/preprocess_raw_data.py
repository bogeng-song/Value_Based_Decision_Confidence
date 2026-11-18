#!/usr/bin/env python
"""
Turn the raw jsPsych session files into the de-identified tables in ``data/``.

This script documents how ``data/experiment*/ratings.csv`` and ``choices.csv``
were made. The raw files themselves are not shared: they hold identifying
information (participant names, session timestamps) that the analysis never
uses. Everything the analysis reads is in the two tables.

For each experiment, the raw files are sorted by filename (one file per
participant) and labelled sub01, sub02, ... in that order. From each file:

ratings.csv  -- the rating phase (jsPsych rows with phase == "stage1_rating"):
                every food rated once per round, three rounds.
                Rows whose response is not a number are dropped.

choices.csv  -- the main task. Each trial is one "stage2_choice" row paired, in
                order, with the next "stage2_confidence" row. Trials with a
                missing item, choice or confidence, or an unrecognised chosen
                position, are dropped (none in the shared data). Response times
                are kept as recorded (ms); the 200-5000 ms window is applied by
                the analysis, not here.

Usage (paths are to the folders of raw CSV files):

    python scripts/preprocess_raw_data.py --exp1 RAW/experiment1_data --exp2 RAW/experiment2_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# Screen positions, in the column order used in choices.csv.
LAYOUTS = {
    "experiment1": {"columns": ["item_left", "item_middle", "item_right"],
                    "positions": ["left", "middle", "right"]},
    "experiment2": {"columns": ["item_top", "item_bottom_left", "item_bottom_right"],
                    "positions": ["top", "bottom_left", "bottom_right"]},
}


def ratings_of(df, subject):
    r = df[df["phase"] == "stage1_rating"].copy()
    r["rating"] = pd.to_numeric(r["response"], errors="coerce")
    r = r.dropna(subset=["rating", "image_index"])
    r["order"] = r.groupby("round").cumcount() + 1
    if (r["rating"] % 1 == 0).all():                 # slider positions are whole numbers
        r["rating"] = r["rating"].astype(int)
    return pd.DataFrame({
        "subject": subject,
        "round": r["round"].astype(int).to_numpy(),
        "order": r["order"].astype(int).to_numpy(),
        "item": r["image_index"].astype(int).to_numpy(),
        "rating": r["rating"].to_numpy(),
    })


def choices_of(df, subject, layout):
    cols, positions = layout["columns"], layout["positions"]
    ch = df[df["phase"] == "stage2_choice"].reset_index(drop=True)
    cf = df[df["phase"] == "stage2_confidence"].reset_index(drop=True)
    if len(ch) != len(cf):
        raise ValueError(f"{subject}: {len(ch)} choice rows but {len(cf)} confidence rows")
    t = pd.DataFrame({
        "trial": ch["trial_num"],
        **{c: ch[c] for c in cols},
        "chosen_position": ch["chosen_position"],
        "chosen_item": ch["chosen_item"],
        "confidence": cf["confidence"].to_numpy(),
        "rt_choice": ch["rt"].to_numpy(),
        "rt_confidence": cf["rt"].to_numpy(),
    })
    for c in ["trial", *cols, "chosen_item", "confidence", "rt_choice", "rt_confidence"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t.dropna(subset=["chosen_item", "confidence", *cols])
    t = t[t["chosen_position"].isin(positions)]
    for c in ["trial", *cols, "chosen_item", "confidence"]:
        t[c] = t[c].astype(int)
    t.insert(0, "subject", subject)
    return t.reset_index(drop=True)


def convert(raw_dir, name):
    files = sorted(p for p in Path(raw_dir).iterdir() if p.suffix == ".csv")
    ratings, choices = [], []
    for i, path in enumerate(files):
        subject = f"sub{i + 1:02d}"
        df = pd.read_csv(path, low_memory=False)
        ratings.append(ratings_of(df, subject))
        choices.append(choices_of(df, subject, LAYOUTS[name]))
    out = REPO / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(ratings).to_csv(out / "ratings.csv", index=False)
    pd.concat(choices).to_csv(out / "choices.csv", index=False)
    print(f"{name}: {len(files)} participants -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exp1", required=True, help="folder of Experiment 1 raw CSVs")
    p.add_argument("--exp2", required=True, help="folder of Experiment 2 raw CSVs")
    a = p.parse_args()
    convert(a.exp1, "experiment1")
    convert(a.exp2, "experiment2")


if __name__ == "__main__":
    main()
