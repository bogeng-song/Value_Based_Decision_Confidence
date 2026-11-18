"""
Rating stage: how variable a participant's value for a food is.

Each food was rated three times on a 0-100 scale. The SD of a food's three
ratings is modelled as a parabola of its mean rating mu,

    sigma(mu) = alpha * mu * (100 - mu),

so a food near either end of the scale varies less than one in the middle. The
scale alpha is fitted per participant by least squares through the origin (each
food's SD against mu * (100 - mu)). The same sigma, with alpha held fixed, is the
noise of the value samples in the decision and confidence stages, where the
decision model adds a constant s:

    SD of the value sample of a food with mean rating mu = sigma(mu) + s.
"""

from __future__ import annotations

import numpy as np

SD_FLOOR = 0.001    # keeps the SD positive at mu = 0 and mu = 100


def parabola(mu):
    """mu * (100 - mu), clipped at 0 outside the scale."""
    return np.maximum(mu * (100.0 - mu), 0.0)


def value_sd(mu, alpha, s=0.0):
    """
    SD of the value sample of a food with mean rating mu (any array shape):
    alpha * mu * (100 - mu), floored at SD_FLOOR, plus the extra decision noise s.
    """
    base = np.maximum(alpha * parabola(mu), SD_FLOOR)
    return base + s if s else base


def fit_alpha(item_stats):
    """
    Least-squares alpha for one participant, and the R^2 of the parabola.

    item_stats : DataFrame with mean_rating and sd_rating, one row per food
    Returns {"alpha", "r2", "n_items"}.
    """
    mu = item_stats["mean_rating"].to_numpy(float)
    sd = item_stats["sd_rating"].to_numpy(float)
    f = parabola(mu)
    denom = float(np.sum(f ** 2))
    alpha = 0.01 if denom < 1e-12 else max(float(np.sum(sd * f) / denom), 1e-6)
    pred = alpha * f
    ss_tot = float(np.sum((sd - sd.mean()) ** 2))
    r2 = float(1.0 - np.sum((sd - pred) ** 2) / ss_tot) if ss_tot > 0 else 0.0
    return {"alpha": alpha, "r2": r2, "n_items": int(len(mu))}
