"""
Participant exclusion.

A few numbers are computed per participant (``metrics``), and the rules in
``config.EXCLUSION`` are applied stage by stage (``apply_rules``). Rules
accumulate: whoever is excluded before a stage is not fitted at that stage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# (stage, threshold key in config.EXCLUSION, metric, direction, description)
RULES = [
    (1, "min_rating_sd", "rating_sd", "<", "rating SD"),
    (1, "min_item_mad", "item_mad", "<", "rating MAD"),
    (2, "min_accuracy", "accuracy", "<", "choice accuracy"),
    (3, "max_conf_mode_fraction", "conf_mode_fraction", ">", "confidence use"),
]
STAGES = {1: "rating", 2: "decision", 3: "confidence"}


def metrics(prepared):
    """
    rating_sd           SD of the participant's 64 mean food ratings
    item_mad            median absolute deviation of the same 64 means
    accuracy            share of trials on which the highest-rated food was chosen
    conf_mode_fraction  share of trials given the most-used confidence rating
    n_trials            trials left after the RT filter
    rt_excluded_frac    share of trials removed by the RT filter
    """
    mu = prepared["item_stats"]["mean_rating"].to_numpy(float)
    vals = prepared["mean_lookup"][prepared["trial_items"]]
    counts = np.bincount(prepared["trial_conf"], minlength=4)
    rt = prepared["rt_report"]
    return {
        "rating_sd": float(mu.std(ddof=1)),
        "item_mad": float(np.median(np.abs(mu - np.median(mu)))),
        "accuracy": float((prepared["trial_chosen_pos"] == vals.argmax(axis=1)).mean()),
        "conf_mode_fraction": float(counts.max() / counts.sum()),
        "n_trials": int(rt["n_after"]),
        "rt_excluded_frac": float(rt["n_removed"] / max(rt["n_before"], 1)),
    }


def apply_rules(table, thresholds=None):
    """
    Add the exclusion decision to a table of metrics (one row per participant).

    Adds ``excluded_at`` (the stage whose rule first fires: "rating", "decision",
    "confidence", or "" if none), ``reason`` and ``analysed`` (True = in every
    analysis of the paper).
    """
    thresholds = config.EXCLUSION if thresholds is None else thresholds
    out = table.copy()
    first, reasons = [], []
    for _, row in out.iterrows():
        stage, why = None, []
        for s, key, metric, op, label in RULES:
            thr = thresholds.get(key)
            if thr is None:
                continue
            value = row[metric]
            if (value < thr) if op == "<" else (value > thr):
                why.append(f"{label} ({metric} = {value:.3f} {op} {thr:g})")
                stage = stage or s
        first.append(STAGES.get(stage, ""))
        reasons.append("; ".join(why))
    out["excluded_at"] = first
    out["reason"] = reasons
    out["analysed"] = out["excluded_at"] == ""
    return out


def eligible(participants, stage):
    """
    Participants who reach a stage: "rating", "decision" or "confidence".

    participants : the table written by scripts/fit_rating_stage.py
                   (results/experimentN/participants.csv)
    """
    order = ["rating", "decision", "confidence"]
    if stage not in order:
        raise ValueError(f"stage must be one of {order}")
    before = set(order[:order.index(stage) + 1])
    keep = ~participants["excluded_at"].fillna("").isin(before)
    return sorted(participants.loc[keep, "subject"])


def analysed(participants):
    """The participants in every analysis (all rules passed)."""
    return sorted(participants.loc[participants["analysed"].astype(bool), "subject"])


def to_frame(rows):
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
