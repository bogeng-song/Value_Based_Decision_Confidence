"""
Decision stage: how the values from the rating stage produce the choices.

On each trial the participant draws one value sample for each of the three foods,

    x_i ~ N(mu_i, (sigma(mu_i) + s)^2),

and chooses the food with the largest sample. mu_i is the food's mean rating,
sigma(mu) = alpha * mu * (100 - mu) is the rating-stage noise with alpha held
fixed, and s >= 0 (rating points, shared by the three foods) is the model's one
free parameter: extra noise present when the foods are compared.

The likelihood of the observed choices is estimated by Monte Carlo (fresh draws
on every evaluation) and minimised with PyBADS, which handles a noisy objective.
"""

from __future__ import annotations

import time

import numpy as np

from . import config
from .rating import value_sd

N_PARAMS = 1


def choice_probabilities(acts):
    """(batch, 3, n_sim) samples -> (batch, 3) share of samples in which each food is largest."""
    best = np.argmax(acts, axis=1)
    return np.stack([np.mean(best == k, axis=1) for k in range(3)], axis=1)


def neg_log_likelihood(s, trial_items, trial_chosen_pos, mean_lookup, alpha,
                       n_sim=50_000, batch_size=60, rng=None):
    """Negative log-likelihood of the observed choices (probabilities floored at 1e-10)."""
    s = float(np.atleast_1d(s)[0])
    if not np.isfinite(s) or s < 0:
        return 1e10
    rng = rng or np.random
    mus = mean_lookup[trial_items]
    sds = value_sd(mus, alpha) + s
    nll = 0.0
    for start in range(0, len(trial_items), batch_size):
        end = min(start + batch_size, len(trial_items))
        acts = mus[start:end, :, None] + sds[start:end, :, None] * rng.standard_normal(
            (end - start, 3, n_sim))
        probs = np.maximum(choice_probabilities(acts), 1e-10)
        nll -= np.sum(np.log(probs[np.arange(end - start), trial_chosen_pos[start:end]]))
    return float(nll)


def fit(prepared, alpha, n_sim=None, n_restarts=None, max_fun_evals=None,
        noise_final_samples=None, bounds=None, seed=config.SEED, verbose=True):
    """
    Fit s for one participant. Returns {"s", "neg_logL", "bic", "n_trials", "restarts"}.

    The settings default to ``config.DECISION``.
    """
    from pybads import BADS

    cfg = config.DECISION
    n_sim = n_sim or cfg["n_sim"]
    n_restarts = n_restarts or cfg["n_restarts"]
    max_fun_evals = max_fun_evals or cfg["max_fun_evals"]
    noise_final_samples = noise_final_samples or cfg["noise_final_samples"]
    b = {**cfg["bounds"], **(bounds or {})}

    ti, tcp, ml = prepared["trial_items"], prepared["trial_chosen_pos"], prepared["mean_lookup"]
    lb, ub = np.array([b["lb"]]), np.array([b["ub"]])
    plb, pub = np.array([b["plb"]]), np.array([b["pub"]])
    rng = np.random.default_rng(seed)

    def target(x):
        return neg_log_likelihood(x, ti, tcp, ml, alpha, n_sim=n_sim)

    options = {"uncertainty_handling": True, "noise_final_samples": noise_final_samples,
               "max_fun_evals": max_fun_evals, "display": "off", "random_seed": int(seed)}

    best, restarts = None, []
    for restart in range(n_restarts):
        x0 = np.clip(np.array([rng.uniform(b["x0_low"], b["x0_high"])]), plb + 1e-6, pub - 1e-6)
        t0 = time.time()
        try:
            opt = BADS(target, x0, lb, ub, plb, pub, options=options).optimize()
        except Exception as exc:                                   # noqa: BLE001
            print(f"    restart {restart + 1}: PyBADS failed -- {exc}")
            continue
        s_hat, f_min = float(np.asarray(opt["x"]).ravel()[0]), float(opt["fval"])
        restarts.append((s_hat, f_min))
        if verbose:
            print(f"    restart {restart + 1}: s = {s_hat:7.3f}   -logL = {f_min:.2f}"
                  f"   ({time.time() - t0:.0f} s)")
        if best is None or f_min < best[1]:
            best = (s_hat, f_min)
    if best is None:
        raise RuntimeError("every PyBADS restart failed")

    n_trials = len(ti)
    return {"s": best[0], "neg_logL": best[1],
            "bic": 2 * best[1] + N_PARAMS * np.log(n_trials),
            "n_trials": n_trials, "restarts": restarts}


def simulate_choice_probs(s, alpha, trial_items, mean_lookup, n_sim=50_000, seed=0,
                          batch_size=60):
    """Model-predicted probability of choosing each position on every trial: (n_trials, 3)."""
    rng = np.random.default_rng(seed)
    mus = mean_lookup[trial_items]
    sds = value_sd(mus, alpha) + float(s)
    out = np.zeros((len(trial_items), 3))
    for start in range(0, len(trial_items), batch_size):
        end = min(start + batch_size, len(trial_items))
        acts = mus[start:end, :, None] + sds[start:end, :, None] * rng.standard_normal(
            (end - start, 3, n_sim))
        out[start:end] = choice_probabilities(acts)
    return out
