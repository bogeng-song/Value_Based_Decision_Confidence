"""
Model and parameter recovery for the confidence stage.

For every analysed participant and every model, a synthetic participant is made
from that model, using the participant's own trials, rating-stage alpha,
decision-stage s and fitted confidence parameters (criteria, and w for RASE). All
seven models are then fitted to the synthetic data exactly as to the real data,
and scored by BIC.

    model recovery      P(model with the lowest BIC | generating model)
    parameter recovery  recovered against generating parameters (same model)
"""

from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd

from . import config
from .confidence import (MODELS, N_PARAMS, apply_criteria, bic, build_caches,
                         confidence_variable, fit_criteria, fit_rase)
from .rating import value_sd

# The seed of each synthetic dataset is a checksum of the model's name. RASE was
# fitted under the working name "PC", which is kept here so that the synthetic
# datasets behind results/*/recovery_*.csv are regenerated exactly.
_SEED_NAME = {"RASE": "PC"}


def dataset_seed(model, subject, seed=config.SEED):
    """Seed of one synthetic dataset (stable across Python sessions)."""
    return zlib.crc32(f"{_SEED_NAME.get(model, model)}|{subject}|{seed}".encode()) % (2 ** 31)


def simulate_subject(trial_items, mean_lookup, alpha, s, model, criteria, w=None,
                     n_grid=300, seed=0, batch_size=200):
    """
    One synthetic participant on real trials: ONE value sample per food and trial,
    the largest is chosen, and the model's confidence variable is cut at the
    criteria. Returns (chosen position 0-2, confidence 0-3) per trial.
    """
    rng = np.random.default_rng(seed)
    c1, c2, c3 = criteria
    mus = mean_lookup[trial_items]
    sds = value_sd(mus, alpha, s)
    n = len(trial_items)
    choice, conf = np.empty(n, dtype=int), np.empty(n, dtype=int)
    for a in range(0, n, batch_size):
        b = min(a + batch_size, n)
        acts = mus[a:b, :, None] + sds[a:b, :, None] * rng.standard_normal((b - a, 3, 1))
        ch = acts.argmax(axis=1)
        cv = confidence_variable(model, acts, ch, alpha, s, n_grid, w=w)
        choice[a:b] = ch[:, 0]
        conf[a:b] = apply_criteria(cv, c1, c2, c3)[:, 0]
    return choice, conf


def recover_one(prepared, alpha, s, fits, true_model, subject, n_sim=10_000, n_grid=300,
                prob_floor=5e-3, n_restarts=2, max_fun_evals=200, seed=config.SEED):
    """
    Generate one synthetic dataset from ``true_model`` and fit all seven models.
    Returns (fit rows, parameter rows) as lists of dicts.
    """
    true = fits[true_model]
    ch, cf = simulate_subject(prepared["trial_items"], prepared["mean_lookup"], alpha, s,
                              true_model, true["criteria"], w=true.get("w"), n_grid=n_grid,
                              seed=dataset_seed(true_model, subject, seed))
    caches = build_caches(prepared["trial_items"], ch, cf, prepared["mean_lookup"], alpha, s,
                          n_sim=n_sim, n_grid=n_grid, models=MODELS, seed=seed)
    got = {}
    for m in MODELS:
        if m == "RASE":
            r = fit_rase(caches[m], prob_floor, n_restarts=n_restarts,
                         max_fun_evals=max_fun_evals, seed=seed)
            got[m] = (r["criteria"], r["neg_logL"], r["w"])
        else:
            crit, nll, _ = fit_criteria(caches[m], prob_floor, n_restarts, max_fun_evals, seed)
            got[m] = (crit, nll, None)
    bics = {m: bic(v[1], N_PARAMS[m], len(cf)) for m, v in got.items()}
    winner = min(bics, key=bics.get)

    fit_rows = [{"true_model": true_model, "subject": subject, "fitted_model": m,
                 "neg_logL": got[m][1], "bic": bics[m], "won": m == winner,
                 "n_trials": len(cf)} for m in MODELS]
    crit_hat, _, w_hat = got[true_model]
    par_rows = [{"true_model": true_model, "subject": subject, "parameter": f"c{j + 1}",
                 "true": float(true["criteria"][j]), "recovered": float(crit_hat[j])}
                for j in range(3)]
    if true_model == "RASE":
        par_rows.append({"true_model": true_model, "subject": subject, "parameter": "w",
                         "true": float(true["w"]), "recovered": float(w_hat)})
    return fit_rows, par_rows


# ------------------------------------------------------------------ summaries

def confusion_matrix(fits, models=MODELS):
    """Rows: generating model; columns: winning model; each row sums to 1."""
    won = fits[fits["won"].astype(bool)]
    tab = pd.crosstab(won["true_model"], won["fitted_model"], normalize="index")
    return tab.reindex(index=list(models), columns=list(models)).fillna(0.0)


def parameter_summary(params):
    """r, bias and RMSE of recovered against generating parameters."""
    rows = []
    for (m, p), g in params.groupby(["true_model", "parameter"]):
        t, r = g["true"].to_numpy(float), g["recovered"].to_numpy(float)
        rows.append({"model": m, "parameter": p, "n": len(g),
                     "r": float(np.corrcoef(t, r)[0, 1]) if len(g) > 2 else np.nan,
                     "bias": float(np.mean(r - t)),
                     "rmse": float(np.sqrt(np.mean((r - t) ** 2)))})
    return pd.DataFrame(rows)


def timer():
    t0 = time.time()
    return lambda: time.time() - t0
