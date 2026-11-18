#!/usr/bin/env python
"""
Put the 64 food images into both task folders, named as the tasks expect.

The images are from the Food-pics Extended database (Blechert et al., 2019) and are
not redistributed here. Download the database, then run

    python experiment/prepare_stimuli.py --foodpics PATH/TO/FOODPICS_IMAGES

where PATH/TO/FOODPICS_IMAGES holds the database's images named 0001.jpg, 0002.jpg, ...
Each task item i (1-64) in experiment/stimuli.csv is copied to
experiment/experimentN/Stimulus/<i>.jpg, and Stimulus/stimulus_mapping.csv (read
by the task for the food descriptions it logs) is written next to them.
The figure notebook for Figure 1 reads the same folders.
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--foodpics", required=True, type=Path,
                   help="folder with the Food-pics Extended images (0001.jpg, ...)")
    a = p.parse_args()

    stim = pd.read_csv(HERE / "stimuli.csv")
    missing = [f"{n:04d}.jpg" for n in stim.foodpics_image_no
               if not (a.foodpics / f"{n:04d}.jpg").exists()]
    if missing:
        raise SystemExit(f"not found in {a.foodpics}: {missing[:5]} ...")
    for task in ("experiment1", "experiment2"):
        out = HERE / task / "Stimulus"
        out.mkdir(exist_ok=True)
        for r in stim.itertuples():
            shutil.copy2(a.foodpics / f"{r.foodpics_image_no:04d}.jpg", out / f"{r.item}.jpg")
        stim.rename(columns={"item": "new_index", "foodpics_image_no": "original_index",
                             "description": "item_description"}).to_csv(
            out / "stimulus_mapping.csv", index=False)
        print(f"{len(stim)} images -> {out}")


if __name__ == "__main__":
    main()
