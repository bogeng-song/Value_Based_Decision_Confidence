"""
Reading and writing the result tables in ``results/experimentN/``.

    participants.csv        every participant: exclusion metrics, decision, rating-stage fit
    decision_fits.csv       decision stage: extra decision noise s, per participant
    confidence_fits.csv     confidence stage: one row per participant and model
    predictions.csv.gz      each model's predicted mean confidence on every trial
    recovery_fits.csv       model recovery: every model fitted to every synthetic dataset
    recovery_params.csv     parameter recovery: generating vs recovered parameters

The fitting scripts write these files; the figure notebooks read them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .confidence import MODELS

FILES = {
    "participants": "participants.csv",
    "decision": "decision_fits.csv",
    "confidence": "confidence_fits.csv",
    "predictions": "predictions.csv.gz",
    "recovery_fits": "recovery_fits.csv",
    "recovery_params": "recovery_params.csv",
}


def path(exp, name):
    return config.results_dir(exp) / FILES[name]


def read(exp, name):
    """One result table as a DataFrame."""
    p = path(exp, name)
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist -- run the script that makes it "
                                "(see the README) or check the path.")
    return pd.read_csv(p, float_precision="round_trip")    # exact, as written


def write(df, exp, name):
    p = path(exp, name)
    tmp = p.with_name(p.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip" if p.suffix == ".gz" else None)
    tmp.replace(p)
    return p


# ---------------------------------------------------------------- confidence fits

CONF_COLUMNS = ["subject", "model", "w", "c1", "c2", "c3", "neg_logL", "k", "bic", "n_trials"]


def confidence_rows(subject, fits):
    """Long-format rows for one participant's ``confidence.fit_subject`` output."""
    rows = []
    for m in MODELS:
        if m not in fits:
            continue
        f = fits[m]
        c1, c2, c3 = (float(v) for v in f["criteria"])
        rows.append({"subject": subject, "model": m, "w": f.get("w", np.nan),
                     "c1": c1, "c2": c2, "c3": c3, "neg_logL": float(f["neg_logL"]),
                     "k": int(f["k"]), "bic": float(f["bic"]), "n_trials": int(f["n_trials"])})
    return rows


def confidence_fits(exp):
    """{subject: {model: {"criteria", "w" (RASE), "neg_logL", "k", "bic", "n_trials"}}}."""
    out = {}
    for r in read(exp, "confidence").itertuples(index=False):
        fit = {"criteria": np.array([r.c1, r.c2, r.c3], float), "neg_logL": r.neg_logL,
               "k": int(r.k), "bic": r.bic, "n_trials": int(r.n_trials)}
        if r.model == "RASE":
            fit["w"] = float(r.w)
        out.setdefault(r.subject, {})[r.model] = fit
    return out


def bic_table(exp, models=MODELS):
    """Participants x models, BIC."""
    t = read(exp, "confidence").pivot(index="subject", columns="model", values="bic")
    return t[[m for m in models if m in t.columns]]


def w_values(exp):
    """RASE's fitted w per participant (Series)."""
    t = read(exp, "confidence")
    return t[t.model == "RASE"].set_index("subject")["w"].rename("w")
