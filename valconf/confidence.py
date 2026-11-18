"""
Confidence stage: seven models of how the value samples become a confidence rating.

The rating- and decision-stage parameters (alpha, s) are held fixed. On each trial
the three value samples x are drawn as in the decision stage, the largest is
chosen, and a model reduces the samples to one confidence variable c. Three
criteria c1 < c2 < c3 turn c into the 1-4 rating.

With x(1) > x(2) > x(3) the ordered samples and P_i the posterior probability that
food i has the highest true value:

    evidence-based
        RASE          c = w * Top2Diff + (1 - w) * PE = x(1) - w * x(2)     (k = 4)
        PE            c = x(1)                                              (k = 3)
        Top2Diff      c = x(1) - x(2)
        Softmax       c = exp(x(1)/100) / sum_i exp(x_i/100)
    probability-based
        BCH           c = P(1)
        ProbTop2Diff  c = P(1) - P(2)
        Entropy       c = sum_i P_i log P_i           (negative entropy)

RASE contains PE (w = 0) and Top2Diff (w = 1).

Fitting
-------
The criteria only slice a distribution that the first two stages already fix, so
each model's confidence variable is simulated ONCE per participant (10,000 samples
per trial, the same draws for every model; ``build_caches``). For each trial the
sorted c values of the samples whose simulated choice equals the participant's
observed choice are kept; the likelihood of a set of criteria is then the share
of those samples falling in the observed confidence bin (``neg_log_likelihood``),
floored at ``prob_floor``. The objective is deterministic.

As a function of the criteria this likelihood is a step function, so the criteria
are searched twice -- PyBADS (``fit_criteria_bads``) and a deterministic coordinate
search (``fit_criteria_coordinate``) -- and the better fit is kept
(``fit_criteria``). RASE's w is profiled over a grid, with the criteria refitted
at every w (``fit_rase``).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm

from . import config
from .rating import value_sd

MODELS = ("RASE", "PE", "Top2Diff", "Softmax", "BCH", "ProbTop2Diff", "Entropy")
EVIDENCE_MODELS = ("RASE", "PE", "Top2Diff", "Softmax")
PROBABILITY_MODELS = ("BCH", "ProbTop2Diff", "Entropy")
N_PARAMS = {m: (4 if m == "RASE" else 3) for m in MODELS}


# ============================================================
# CONFIDENCE VARIABLES      (samples: (batch, 3, n_sim) -> (batch, n_sim))
# ============================================================

def _ordered(acts):
    return np.sort(acts, axis=1)[:, ::-1, :]


def conf_PE(acts, chosen):
    """Evidence for the chosen food (the largest sample, since the largest is chosen)."""
    batch, _, n = acts.shape
    return acts[np.arange(batch)[:, None], chosen, np.arange(n)[None, :]]


def conf_Top2Diff(acts):
    srt = _ordered(acts)
    return srt[:, 0, :] - srt[:, 1, :]


def conf_RASE(acts, w):
    srt = _ordered(acts)
    return srt[:, 0, :] - w * srt[:, 1, :]


def conf_Softmax(acts, scale=100.0):
    """Softmax over x / 100, at the chosen (largest) food. The temperature is fixed."""
    z = acts / scale
    z = z - z.max(axis=1, keepdims=True)
    return 1.0 / np.exp(z).sum(axis=1)


POSTERIOR_MAX_ELEMS = 40_000_000     # memory cap for the posterior's working arrays


def posterior(acts, alpha, s, n_grid=300, max_elems=POSTERIOR_MAX_ELEMS):
    """
    P(food i has the highest true value | samples x), for every trial and sample.

        P(x | i best) = integral over v of  N(x_i; v, sd(v)^2) * F_j(v) * F_k(v)
        F_m(v)        = Phi((v - x_m) / sd(x_m))

    normalised over the three foods; sd(.) is the same noise (alpha, s) that
    generated the samples, and v runs over a grid of n_grid points on [0, 100].
    The sample axis is processed in chunks to bound memory; the result does not
    depend on the chunk size.
    """
    T, _, N = acts.shape
    v = np.linspace(0.0, 100.0, n_grid)
    dv = 100.0 / (n_grid - 1)
    sd_v = value_sd(v, alpha, s)[None, None, :, None]
    v_b = v[None, None, :, None]
    chunk = max(1, int(max_elems // max(T * 3 * n_grid, 1)))

    pc = np.empty((T, 3, N))
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        x = acts[:, :, start:end]
        x_b = x[:, :, None, :]
        sx_b = value_sd(x, alpha, s)[:, :, None, :]
        F = norm.cdf((v_b - x_b) / sx_b)
        px = np.exp(-0.5 * ((x_b - v_b) / sd_v) ** 2) / sd_v
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            pc[:, i, start:end] = (px[:, i] * F[:, j] * F[:, k]).sum(axis=1) * dv
    return pc / np.maximum(pc.sum(axis=1, keepdims=True), 1e-300)


def probability_variables(pc):
    """BCH, ProbTop2Diff and Entropy from one posterior (batch, 3, n_sim)."""
    srt = np.sort(pc, axis=1)[:, ::-1, :]
    p = np.clip(pc, 1e-10, 1.0)
    return {"BCH": pc.max(axis=1),
            "ProbTop2Diff": srt[:, 0, :] - srt[:, 1, :],
            "Entropy": (p * np.log(p)).sum(axis=1)}


def confidence_variable(model, acts, chosen, alpha, s, n_grid=300, w=None):
    """The confidence variable of one model: (batch, 3, n) samples -> (batch, n)."""
    if model == "PE":
        return conf_PE(acts, chosen)
    if model == "Top2Diff":
        return conf_Top2Diff(acts)
    if model == "RASE":
        if w is None:
            raise ValueError("RASE needs its weight w")
        return conf_RASE(acts, w)
    if model == "Softmax":
        return conf_Softmax(acts)
    if model in PROBABILITY_MODELS:
        return probability_variables(posterior(acts, alpha, s, n_grid))[model]
    raise ValueError(f"unknown confidence model {model!r}")


def apply_criteria(c, c1, c2, c3):
    """Continuous confidence -> rating 0..3."""
    r = np.zeros_like(c, dtype=np.int32)
    r[c >= c1] = 1
    r[c >= c2] = 2
    r[c >= c3] = 3
    return r


# ============================================================
# THE PRECOMPUTED SAMPLES
# ============================================================

class ConfCache:
    """
    Per trial, the sorted confidence values of the samples whose simulated choice
    equals the observed choice, packed into one increasing vector (trial t shifted
    by t * span) so that one ``searchsorted`` serves every trial at once.
    """

    def __init__(self, flat, start, m, n_sim, lo, hi, span, trial_conf, model):
        self.flat, self.start, self.m, self.n_sim = flat, start, m, n_sim
        self.lo, self.hi, self.span = lo, hi, span
        self.trial_conf = np.asarray(trial_conf)
        self.n_trials = len(m)
        self.model = model

    def bin_counts(self, c1, c2, c3):
        """(n_trials, 4): kept samples falling in each confidence bin."""
        q = np.clip(np.array([c1, c2, c3], float), self.lo - 0.5, self.hi + 0.5)
        shifted = (q[None, :] - self.lo) + (np.arange(self.n_trials, dtype=float)
                                            * self.span)[:, None]
        idx = np.searchsorted(self.flat, shifted.ravel(), side="left")
        idx = np.clip(idx.reshape(self.n_trials, 3) - self.start[:, None], 0, self.m[:, None])
        counts = np.empty((self.n_trials, 4), dtype=np.int64)
        counts[:, 0] = idx[:, 0]
        counts[:, 1] = idx[:, 1] - idx[:, 0]
        counts[:, 2] = idx[:, 2] - idx[:, 1]
        counts[:, 3] = self.m - idx[:, 2]
        return counts

    def observed_counts(self, c1, c2, c3):
        return self.bin_counts(c1, c2, c3)[np.arange(self.n_trials), self.trial_conf]

    def pooled(self):
        """Every kept confidence value, unpacked."""
        tidx = np.repeat(np.arange(self.n_trials), self.m)
        return self.flat - tidx * self.span + self.lo


def make_cache(c, chosen, trial_chosen_pos, trial_conf, n_sim, model):
    keep = chosen == trial_chosen_pos[:, None]
    rows = [np.sort(c[t][keep[t]]) for t in range(c.shape[0])]
    m = np.array([len(r) for r in rows], dtype=np.int64)
    start = np.concatenate(([0], np.cumsum(m)[:-1])).astype(np.int64)
    finite = np.concatenate([r for r in rows if len(r)]) if m.sum() else np.array([0.0])
    lo, hi = float(finite.min()), float(finite.max())
    span = (hi - lo) + 2.0
    flat = np.empty(int(m.sum()), dtype=float)
    for t, r in enumerate(rows):
        if len(r):
            flat[start[t]:start[t] + m[t]] = (r - lo) + t * span
    return ConfCache(flat, start, m, n_sim, lo, hi, span, trial_conf, model)


def build_caches(trial_items, trial_chosen_pos, trial_conf, mean_lookup, alpha, s,
                 n_sim=10_000, n_grid=300, models=MODELS, seed=config.SEED,
                 batch_size=40):
    """
    Simulate once (seed ``seed``) and build every requested model's cache from the
    SAME draws, so the models' likelihoods are paired.

    RASE's variable depends on w, so for RASE the two largest samples are kept
    and its cache is rebuilt for each candidate w (``rase_cache``).
    """
    models = list(models)
    want_rase = "RASE" in models
    ev = [m for m in models if m in ("PE", "Top2Diff", "Softmax")]
    pr = [m for m in models if m in PROBABILITY_MODELS]

    mus = mean_lookup[trial_items]
    sds = value_sd(mus, alpha, s)
    n_trials = len(trial_items)
    c_all = {m: np.empty((n_trials, n_sim)) for m in ev + pr}
    chosen_all = np.empty((n_trials, n_sim), dtype=np.int64)
    top1 = np.empty((n_trials, n_sim)) if want_rase else None
    top2 = np.empty((n_trials, n_sim)) if want_rase else None

    rng = np.random.default_rng(seed)
    for start in range(0, n_trials, batch_size):
        end = min(start + batch_size, n_trials)
        acts = mus[start:end, :, None] + sds[start:end, :, None] * rng.standard_normal(
            (end - start, 3, n_sim))
        chosen = np.argmax(acts, axis=1)
        chosen_all[start:end] = chosen
        if want_rase:
            srt = _ordered(acts)
            top1[start:end], top2[start:end] = srt[:, 0, :], srt[:, 1, :]
        for m in ev:
            c_all[m][start:end] = confidence_variable(m, acts, chosen, alpha, s, n_grid)
        if pr:
            cv = probability_variables(posterior(acts, alpha, s, n_grid))
            for m in pr:
                c_all[m][start:end] = cv[m]

    caches = {m: make_cache(c_all.pop(m), chosen_all, trial_chosen_pos, trial_conf, n_sim, m)
              for m in ev + pr}
    if want_rase:
        caches["RASE"] = {"top1": top1, "top2": top2, "chosen": chosen_all, "n_sim": n_sim,
                          "trial_chosen_pos": np.asarray(trial_chosen_pos),
                          "trial_conf": np.asarray(trial_conf)}
    return caches


def rase_cache(rase_inputs, w):
    """RASE's cache at one weight w, from the stored samples."""
    r = rase_inputs
    return make_cache(r["top1"] - w * r["top2"], r["chosen"], r["trial_chosen_pos"],
                      r["trial_conf"], r["n_sim"], "RASE")


# ============================================================
# LIKELIHOOD
# ============================================================

def neg_log_likelihood(criteria, cache, prob_floor=5e-3):
    """
    -log L of the observed (choice, confidence) pairs: on each trial, the share of
    samples with the observed choice AND the observed confidence bin, floored at
    ``prob_floor``.
    """
    c1, c2, c3 = criteria
    if not (c1 < c2 < c3):
        return 1e10
    p = cache.observed_counts(c1, c2, c3) / cache.n_sim
    return float(-np.sum(np.log(np.maximum(p, prob_floor))))


def bic(neg_logL, k, n_trials):
    return 2 * neg_logL + k * np.log(n_trials)


# ============================================================
# CRITERIA SEARCH
# ============================================================

def pybads_box(model, rng):
    """
    (lb, ub, plb, pub, x0) of the three criteria for PyBADS.

    The hard bounds extend beyond the attainable range of each variable, so that
    "no trial gets the lowest (or highest) rating" stays reachable. RASE, PE and
    Top2Diff live on the value scale and share one box.
    """
    if model == "Softmax":
        lb, ub = np.full(3, -0.05), np.full(3, 1.05)
        plb, pub = np.array([0.335, 0.36, 0.40]), np.array([0.42, 0.50, 0.65])
        x0_ranges = [(0.34, 0.38), (0.38, 0.44), (0.44, 0.55)]
    elif model == "BCH":
        lb, ub = np.full(3, -0.05), np.full(3, 1.05)
        plb, pub = np.array([0.34, 0.45, 0.60]), np.array([0.75, 0.92, 1.02])
        x0_ranges = [(0.40, 0.55), (0.55, 0.70), (0.70, 0.90)]
    elif model == "ProbTop2Diff":
        lb, ub = np.full(3, -1.10), np.full(3, 1.10)
        plb, pub = np.array([-0.60, 0.00, 0.25]), np.array([0.35, 0.65, 1.00])
        x0_ranges = [(-0.10, 0.10), (0.10, 0.30), (0.30, 0.70)]
    elif model == "Entropy":
        lb, ub = np.full(3, -1.25), np.full(3, 0.05)
        plb, pub = np.array([-1.10, -0.75, -0.40]), np.array([-0.55, -0.25, 0.02])
        x0_ranges = [(-0.95, -0.55), (-0.55, -0.25), (-0.25, -0.05)]
    else:                                   # RASE, PE, Top2Diff: value scale
        lb, ub = np.full(3, -500.0), np.full(3, 500.0)
        plb, pub = np.array([-30.0, 5.0, 30.0]), np.array([30.0, 70.0, 180.0])
        x0_ranges = [(-20, 20), (10, 60), (40, 150)]
    x0 = np.array(sorted(rng.uniform(lo, hi) for lo, hi in x0_ranges))
    x0 = np.clip(x0, plb + 1e-6, pub - 1e-6)
    return lb, ub, plb, pub, x0


def fit_criteria_bads(cache, prob_floor=5e-3, n_restarts=2, max_fun_evals=200,
                      seed=config.SEED):
    """
    PyBADS on the deterministic objective (no uncertainty handling). The restart
    seed varies so that restarts follow different internal random paths. Returns
    (criteria, negLL); restarts with unsorted criteria are not kept.
    """
    from pybads import BADS

    rng = np.random.default_rng(seed)
    best, last = None, None
    for restart in range(n_restarts):
        lb, ub, plb, pub, x0 = pybads_box(cache.model, rng)
        options = {"uncertainty_handling": False, "max_fun_evals": max_fun_evals,
                   "display": "off", "random_seed": int(seed) + restart}
        try:
            opt = BADS(lambda x: neg_log_likelihood(x, cache, prob_floor),
                       x0, lb, ub, plb, pub, options=options).optimize()
        except Exception as exc:                                   # noqa: BLE001
            print(f"      PyBADS restart {restart + 1} failed for {cache.model}: {exc}")
            continue
        x, f = np.asarray(opt["x"]).ravel(), float(opt["fval"])
        last = (x, f)
        if x[0] < x[1] < x[2] and (best is None or f < best[1]):
            best = last
    if best is None and last is None:
        # every restart crashed inside PyBADS: fall back to the coordinate search
        return fit_criteria_coordinate(cache, prob_floor)
    return best if best is not None else last


def fit_criteria_coordinate(cache, prob_floor=5e-3, n_sweeps=7, n_grid=61, init=None):
    """
    Deterministic coordinate search. Start: the criteria at the quantiles of the
    simulated confidence variable that match the participant's own rating
    proportions. Then each criterion in turn is moved along a 1-D grid, the grid
    shrinking every sweep. It steps over the flat regions of the step-function
    likelihood instead of stalling in them. Returns (criteria, negLL).
    """
    lo, hi = cache.lo, cache.hi
    pad = 0.02 * (hi - lo) + 1e-6
    LO, HI = lo - pad, hi + pad
    if init is None:
        cnt = np.bincount(np.asarray(cache.trial_conf, int), minlength=4).astype(float)
        p = np.cumsum(cnt)[:3] / max(cnt.sum(), 1.0)
        init = np.quantile(cache.pooled(), np.clip(p, 0.002, 0.998))
    crit = np.sort(np.asarray(init, float))

    best = neg_log_likelihood(crit, cache, prob_floor)
    width = (HI - LO) / 2.0
    for sweep in range(n_sweeps):
        improved = False
        for j in range(3):
            lower = LO if j == 0 else crit[j - 1]
            upper = HI if j == 2 else crit[j + 1]
            a, b = max(lower, crit[j] - width), min(upper, crit[j] + width)
            if not b > a:
                continue
            for v in np.linspace(a, b, n_grid):
                trial = crit.copy()
                trial[j] = v
                f = neg_log_likelihood(trial, cache, prob_floor)
                if f < best - 1e-9:
                    best, crit, improved = f, trial, True
        width *= 0.35
        if not improved and sweep >= 2:
            break
    return crit, float(best)


def fit_criteria(cache, prob_floor=5e-3, n_restarts=2, max_fun_evals=200, seed=config.SEED):
    """Both searches; the lower -log L wins. Returns (criteria, negLL, "pybads" or "coordinate")."""
    cd_crit, cd_nll = fit_criteria_coordinate(cache, prob_floor)
    try:
        b_crit, b_nll = fit_criteria_bads(cache, prob_floor, n_restarts, max_fun_evals, seed)
    except Exception:                                              # noqa: BLE001
        b_crit, b_nll = None, np.inf
    if b_crit is not None and b_nll < cd_nll:
        return np.asarray(b_crit, float), float(b_nll), "pybads"
    return cd_crit, float(cd_nll), "coordinate"


def fit_rase(rase_inputs, prob_floor=5e-3, w_grid=None, n_restarts=2, max_fun_evals=200,
             seed=config.SEED):
    """
    RASE: profile over w, the criteria refitted (coordinate search) at every w.

    The coarse grid (default -2 to 3 in 51 steps) reaches well beyond 0..1, so a
    weight inside 0..1 is a result, not a constraint. The best w is refined on a
    finer grid, and at the final w the criteria are also searched with PyBADS
    (the better of the two is kept), as for the other models.

    Returns {"w", "criteria", "neg_logL", "w_at_edge"}.
    """
    grid = np.linspace(*(w_grid or config.CONFIDENCE["w_grid"]))
    best = (np.inf, None, None)
    for w in grid:
        crit, nll = fit_criteria_coordinate(rase_cache(rase_inputs, w), prob_floor,
                                            n_sweeps=4, n_grid=25)
        if nll < best[0]:
            best = (nll, w, crit)
    step = float(grid[1] - grid[0])
    for w in np.linspace(best[1] - step, best[1] + step, 9):
        crit, nll = fit_criteria_coordinate(rase_cache(rase_inputs, w), prob_floor)
        if nll < best[0]:
            best = (nll, w, crit)
    nll, w, crit = best

    try:
        b_crit, b_nll = fit_criteria_bads(rase_cache(rase_inputs, w), prob_floor,
                                          n_restarts, max_fun_evals, seed)
        if b_nll < nll:
            nll, crit = b_nll, b_crit
    except Exception:                                              # noqa: BLE001
        pass

    at_edge = bool(w <= grid.min() + step / 2 or w >= grid.max() - step / 2)
    return {"w": float(w), "criteria": np.asarray(crit, float), "neg_logL": float(nll),
            "w_at_edge": at_edge}


def fit_subject(prepared, alpha, s, models=MODELS, n_sim=None, n_grid=None,
                prob_floor=None, n_restarts=None, max_fun_evals=None, seed=config.SEED,
                verbose=True):
    """
    Fit the confidence models for one participant.

    prepared : from ``data.load_subject``;  alpha, s : rating- and decision-stage fits.
    Settings default to ``config.CONFIDENCE``.
    Returns {model: {"w" (RASE only), "criteria", "neg_logL", "k", "bic", "n_trials"}}.
    """
    cfg = config.CONFIDENCE
    n_sim = n_sim or cfg["n_sim"]
    n_grid = n_grid or cfg["n_grid"]
    prob_floor = prob_floor or cfg["prob_floor"]
    n_restarts = n_restarts or cfg["n_restarts"]
    max_fun_evals = max_fun_evals or cfg["max_fun_evals"]

    ti, tcp, tc = prepared["trial_items"], prepared["trial_chosen_pos"], prepared["trial_conf"]
    n_trials = len(ti)
    t0 = time.time()
    caches = build_caches(ti, tcp, tc, prepared["mean_lookup"], alpha, s, n_sim=n_sim,
                          n_grid=n_grid, models=models, seed=seed)
    if verbose:
        print(f"    simulated {n_trials} trials x {n_sim} samples ({time.time() - t0:.0f} s)")

    out = {}
    for m in models:
        if m == "RASE":
            r = fit_rase(caches[m], prob_floor, n_restarts=n_restarts,
                         max_fun_evals=max_fun_evals, seed=seed)
            fit = {"w": r["w"], "criteria": r["criteria"], "neg_logL": r["neg_logL"],
                   "w_at_edge": r["w_at_edge"]}
        else:
            crit, nll, _ = fit_criteria(caches[m], prob_floor, n_restarts, max_fun_evals, seed)
            fit = {"criteria": crit, "neg_logL": nll}
        fit.update(k=N_PARAMS[m], n_trials=n_trials,
                   bic=bic(fit["neg_logL"], N_PARAMS[m], n_trials))
        out[m] = fit
        if verbose:
            extra = f"  w = {fit['w']:.3f}" if m == "RASE" else ""
            print(f"    {m:13s} -logL = {fit['neg_logL']:9.2f}   BIC = {fit['bic']:9.2f}{extra}")
    return out
