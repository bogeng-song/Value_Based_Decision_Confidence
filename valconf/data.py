"""
Load one participant's data into the arrays the models use.

The data of each experiment are two tables (see ``data/README.md``):

    data/experimentN/ratings.csv   rating phase: every food rated three times
    data/experimentN/choices.csv   main task: three foods, a choice, a confidence rating

Screen positions are mapped onto three position indices, so the model code is the
same for both screen layouts:

    index    Experiment 1 (row)    Experiment 2 (triangle)
    0        left                  bottom_left
    1        middle                top
    2        right                 bottom_right

The models themselves have no position terms; the indices only identify which
food was chosen.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config

LAYOUTS = {
    "lmr": {
        "item_columns": ["item_left", "item_middle", "item_right"],
        "position_map": {"left": 0, "middle": 1, "right": 2},
    },
    "triangle": {
        "item_columns": ["item_bottom_left", "item_top", "item_bottom_right"],
        "position_map": {"bottom_left": 0, "top": 1, "bottom_right": 2},
    },
}


@lru_cache(maxsize=None)
def _tables(exp):
    folder = config.data_dir(exp)
    ratings = pd.read_csv(folder / "ratings.csv")
    choices = pd.read_csv(folder / "choices.csv")
    return ratings, choices


def ratings(exp):
    """The rating-phase table of one experiment (all participants)."""
    return _tables(exp)[0].copy()


def choices(exp):
    """The main-task table of one experiment (all participants, before the RT filter)."""
    return _tables(exp)[1].copy()


def subjects(exp):
    """Every participant in the data, sorted: ['sub01', 'sub02', ...]."""
    return sorted(_tables(exp)[0]["subject"].unique())


def item_stats(rating_rows):
    """Mean, SD (sample SD; 0 for an item rated once) and count of each food's ratings."""
    st = (rating_rows.groupby("item")["rating"]
          .agg(mean_rating="mean", sd_rating="std", n_ratings="count")
          .reset_index()
          .rename(columns={"item": "image_index"}))
    st["sd_rating"] = st["sd_rating"].fillna(0.0)
    return st


def exclude_by_rt(trials, rt_min=config.RT_MIN_MS, rt_max=config.RT_MAX_MS):
    """Drop trials whose choice RT lies outside [rt_min, rt_max] ms (or is missing)."""
    rt = trials["decision_rt"]
    keep = rt.notna() & (rt >= rt_min) & (rt <= rt_max)
    report = {
        "n_before": int(len(trials)),
        "n_after": int(keep.sum()),
        "n_removed": int(len(trials) - keep.sum()),
        "n_too_fast": int((rt.notna() & (rt < rt_min)).sum()),
        "n_too_slow": int((rt.notna() & (rt > rt_max)).sum()),
        "n_missing_rt": int(rt.isna().sum()),
    }
    return trials[keep].reset_index(drop=True), report


def build_arrays(stats, trials):
    """
    trial_items      (n_trials, 3) int    food number at each position
    trial_chosen_pos (n_trials,)   int    0/1/2
    trial_conf       (n_trials,)   int    confidence 0..3 (the 1-4 rating minus 1)
    mean_lookup      (65,)         float  mean_lookup[food] = its mean rating
                                          (index 0, unused, holds the grand mean)
    """
    item_mean = dict(zip(stats["image_index"].to_numpy(), stats["mean_rating"].to_numpy()))
    mean_lookup = np.full(int(stats["image_index"].max()) + 1,
                          stats["mean_rating"].mean(), dtype=float)
    for idx, m in item_mean.items():
        mean_lookup[int(idx)] = m
    return (trials[["item_0", "item_1", "item_2"]].to_numpy().astype(int),
            trials["chosen_pos_int"].to_numpy().astype(int),
            trials["confidence_int"].to_numpy().astype(int),
            mean_lookup)


def load_subject(exp, subject, rt_min=config.RT_MIN_MS, rt_max=config.RT_MAX_MS):
    """
    Everything the models need for one participant, after the RT filter.

    Returns a dict with
        item_stats   DataFrame: image_index, mean_rating, sd_rating, n_ratings
        trials       DataFrame: trial, item_0..2, chosen_position, chosen_item,
                     confidence (1-4), decision_rt, confidence_rt (ms),
                     chosen_pos_int, confidence_int
        trial_items, trial_chosen_pos, trial_conf, mean_lookup   (see build_arrays)
        rt_report    counts of trials removed by the RT filter
    """
    layout = LAYOUTS[config.experiment(exp)["layout"]]
    r_all, c_all = _tables(exp)
    r = r_all[r_all["subject"] == subject]
    c = c_all[c_all["subject"] == subject]
    if r.empty:
        raise KeyError(f"{exp}: no participant {subject!r}")

    stats = item_stats(r)
    cols = layout["item_columns"]
    trials = pd.DataFrame({
        "trial": c["trial"].to_numpy(),
        "item_0": c[cols[0]].to_numpy(),
        "item_1": c[cols[1]].to_numpy(),
        "item_2": c[cols[2]].to_numpy(),
        "chosen_position": c["chosen_position"].to_numpy(),
        "chosen_item": c["chosen_item"].to_numpy(),
        "confidence": c["confidence"].to_numpy(),
        "decision_rt": c["rt_choice"].to_numpy(float),
        "confidence_rt": c["rt_confidence"].to_numpy(float),
    })
    trials["chosen_pos_int"] = trials["chosen_position"].map(layout["position_map"]).astype(int)
    trials["confidence_int"] = trials["confidence"].astype(int) - 1

    trials, rt_report = exclude_by_rt(trials, rt_min, rt_max)
    trial_items, trial_chosen_pos, trial_conf, mean_lookup = build_arrays(stats, trials)
    return {
        "subject": subject,
        "item_stats": stats,
        "trials": trials,
        "trial_items": trial_items,
        "trial_chosen_pos": trial_chosen_pos,
        "trial_conf": trial_conf,
        "mean_lookup": mean_lookup,
        "rt_report": rt_report,
    }


def trial_table(prepared, subject=None):
    """
    One row per trial, with the values on screen sorted from highest to lowest.

        conf           confidence, 1-4
        acc            1 if the highest-rated food was chosen
        top_value      mean rating of the highest-rated food on screen
        middle_value, lowest_value
        chosen_value   mean rating of the chosen food
        chosen_rank    0 = highest-rated food chosen, 1 = middle, 2 = lowest
        top2diff       top_value - middle_value
        decision_rt, confidence_rt (ms)
    """
    ti, tcp = prepared["trial_items"], prepared["trial_chosen_pos"]
    vals = prepared["mean_lookup"][ti]
    srt = np.sort(vals, axis=1)[:, ::-1]
    n = len(ti)
    rank_of_pos = np.argsort(np.argsort(vals, axis=1)[:, ::-1], axis=1)
    df = pd.DataFrame({
        "conf": prepared["trial_conf"] + 1,
        "acc": (tcp == vals.argmax(axis=1)).astype(int),
        "top_value": srt[:, 0],
        "middle_value": srt[:, 1],
        "lowest_value": srt[:, 2],
        "chosen_value": vals[np.arange(n), tcp],
        "chosen_rank": rank_of_pos[np.arange(n), tcp],
        "chosen_pos": tcp,
    })
    df["top2diff"] = df["top_value"] - df["middle_value"]
    df["decision_rt"] = prepared["trials"]["decision_rt"].to_numpy()
    df["confidence_rt"] = prepared["trials"]["confidence_rt"].to_numpy()
    df["trial"] = prepared["trials"]["trial"].to_numpy()
    if subject is not None:
        df.insert(0, "sub_id", subject)
    return df
