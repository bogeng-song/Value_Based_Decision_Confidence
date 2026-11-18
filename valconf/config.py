"""
Every setting of the analysis, in one place.

The values are the ones used for the results in ``results/``. Paths are relative
to the repository, so nothing needs editing after cloning.
"""

from pathlib import Path

# ============================================================
# PATHS
# ============================================================

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
RESULTS_DIR = REPO / "results"

# ============================================================
# EXPERIMENTS
# ============================================================
# layout "lmr":      three foods side by side (left, middle, right)
# layout "triangle": one food on top, two below (top, bottom_left, bottom_right)

EXPERIMENTS = {
    "exp1": {
        "folder": "experiment1",
        "label": "Experiment 1",
        "short": "Exp 1",
        "layout": "lmr",
        "confidence_question": ("How confident are you that the choice you made "
                                "is the one you most want to eat?"),
    },
    "exp2": {
        "folder": "experiment2",
        "label": "Experiment 2",
        "short": "Exp 2",
        "layout": "triangle",
        "confidence_question": ("How confident are you that you'll make the same "
                                "choice if given these 3 items again?"),
    },
}

# ============================================================
# TRIALS AND PARTICIPANTS
# ============================================================

# Main-task trials with a choice response time outside this window are dropped.
RT_MIN_MS = 200
RT_MAX_MS = 5000

# Participant exclusion rules. Each rule belongs to the stage that needs it, and
# rules accumulate: a participant excluded before the decision stage is not
# fitted at the decision or the confidence stage.
#
#   rating stage      rating_sd  < 10   SD of the 64 mean food ratings (scale not used)
#                     item_mad   < 5    median absolute deviation of the same means
#                                       (most foods rated almost the same)
#   decision stage    accuracy   < .50  share of trials on which the highest-rated
#                                       food was chosen (chance = 1/3)
#   confidence stage  conf_mode_fraction > .90   one confidence rating on more
#                                       than 90% of trials
EXCLUSION = {
    "min_rating_sd": 10.0,
    "min_item_mad": 5.0,
    "min_accuracy": 0.50,
    "max_conf_mode_fraction": 0.90,
}

# ============================================================
# MODEL FITTING
# ============================================================

SEED = 42

# Decision stage: one free parameter, the extra decision noise s (rating points).
# Monte Carlo likelihood with fresh draws on every evaluation, minimised by
# PyBADS with uncertainty handling.
DECISION = {
    "n_sim": 50_000,              # samples per trial and evaluation
    "n_restarts": 3,
    "max_fun_evals": 200,
    "noise_final_samples": 15,
    "bounds": {"lb": 0.0, "ub": 1000.0,     # hard bounds on s
               "plb": 2.0, "pub": 40.0,     # plausible range (where PyBADS searches first)
               "x0_low": 2.0, "x0_high": 20.0},
}

# Confidence stage: the decision-stage parameters are held fixed; every model's
# confidence variable is computed once from the same Monte Carlo draws (seed SEED),
# and the criteria (and RASE's w) are fitted against them.
CONFIDENCE = {
    "n_sim": 10_000,              # samples per trial, the same for all seven models
    "n_grid": 300,                # value grid of the posterior (probability models)
    "prob_floor": 5e-3,           # floor on a trial's likelihood
    "n_restarts": 2,              # PyBADS restarts per model
    "max_fun_evals": 200,
    "w_grid": (-2.0, 3.0, 51),    # RASE: w is profiled over linspace(*w_grid)
}

# Model predictions (mean confidence on every trial), used by the figures.
PREDICTION = {
    "n_sim": 20_000,              # evidence-based models
    "n_sim_bayes": 1_000,         # probability-based models (posterior on a grid)
    "n_grid": 300,
    "seed": 0,
}

# Model and parameter recovery: one synthetic dataset per analysed participant and
# generating model, made from that participant's own fitted parameters.
RECOVERY = {
    "n_sim": 10_000,
    "n_grid": 300,
    "seed": SEED,
}


def experiment(exp):
    """The settings of one experiment ("exp1" or "exp2")."""
    if exp not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {exp!r}; choose from {list(EXPERIMENTS)}")
    return EXPERIMENTS[exp]


def data_dir(exp):
    return DATA_DIR / EXPERIMENTS[exp]["folder"]


def results_dir(exp):
    """results/experiment1 or results/experiment2 (created if missing)."""
    out = RESULTS_DIR / EXPERIMENTS[exp]["folder"]
    out.mkdir(parents=True, exist_ok=True)
    return out
