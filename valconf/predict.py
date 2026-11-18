"""
Model predictions for the figures: each model's expected confidence on every trial.

For every trial, value samples are drawn from the fitted rating- and decision-stage
noise, each model's confidence variable is cut at its fitted criteria, and the
ratings (1-4) are averaged over the samples. Evidence-based models share one set of
draws, probability-based models share one posterior per batch.
"""

from __future__ import annotations

import numpy as np

from . import config
from .confidence import (MODELS, PROBABILITY_MODELS, apply_criteria, confidence_variable,
                         posterior, probability_variables)
from .rating import value_sd


def mean_confidence(trial_items, mean_lookup, alpha, s, fits, models=MODELS,
                    n_sim=20_000, n_sim_bayes=1_000, n_grid=300, seed=0, batch_size=30):
    """
    fits : {model: {"criteria": (c1, c2, c3), "w": ... (RASE)}}
    Returns {model: (n_trials,) predicted mean confidence on the 1-4 scale}.
    """
    models = list(models)
    ev = [m for m in models if m not in PROBABILITY_MODELS]
    pr = [m for m in models if m in PROBABILITY_MODELS]
    mus = mean_lookup[trial_items]
    sds = value_sd(mus, alpha, s)
    n_trials = len(trial_items)
    out = {m: np.zeros(n_trials) for m in models}

    def finish(m, c, sl):
        c1, c2, c3 = fits[m]["criteria"]
        out[m][sl] = (apply_criteria(c, c1, c2, c3) + 1).mean(axis=1)

    if ev:
        rng = np.random.default_rng(seed)
        for start in range(0, n_trials, batch_size):
            end = min(start + batch_size, n_trials)
            acts = mus[start:end, :, None] + sds[start:end, :, None] * rng.standard_normal(
                (end - start, 3, n_sim))
            chosen = np.argmax(acts, axis=1)
            for m in ev:
                finish(m, confidence_variable(m, acts, chosen, alpha, s, n_grid,
                                              w=fits[m].get("w")), slice(start, end))
    if pr:
        rng = np.random.default_rng(seed)
        for start in range(0, n_trials, batch_size):
            end = min(start + batch_size, n_trials)
            acts = mus[start:end, :, None] + sds[start:end, :, None] * rng.standard_normal(
                (end - start, 3, n_sim_bayes))
            cv = probability_variables(posterior(acts, alpha, s, n_grid))
            for m in pr:
                finish(m, cv[m], slice(start, end))
    return out


def predict_subject(prepared, alpha, s, fits, **kw):
    """``mean_confidence`` on one participant's trials, with ``config.PREDICTION`` defaults."""
    st = {**config.PREDICTION, **kw}
    return mean_confidence(prepared["trial_items"], prepared["mean_lookup"], alpha, s, fits,
                           n_sim=st["n_sim"], n_sim_bayes=st["n_sim_bayes"],
                           n_grid=st["n_grid"], seed=st["seed"])
