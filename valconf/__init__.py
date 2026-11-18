"""
valconf -- the three-stage model of confidence in three-alternative value-based choice.

    rating      rating stage: value variability sigma(mu) = alpha * mu * (100 - mu)
    decision    decision stage: choose the largest of three value samples, extra noise s
    confidence  confidence stage: the seven confidence models (RASE and six others)
    predict     model-predicted confidence on every trial (for the figures)
    recovery    model and parameter recovery
    screening   participant exclusion rules
    data        loading the shared data
    results     reading and writing the result tables
    config      every setting, and the repository paths
"""

from . import config, confidence, data, decision, predict, rating, recovery, results, screening  # noqa: F401

__version__ = "1.0.0"
