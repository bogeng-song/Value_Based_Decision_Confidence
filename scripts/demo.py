"""Recompute the rating fit and score RASE for one released participant.

From the repository root, run python scripts/demo.py. No files are written.
The decision noise, RASE weight and criteria come from the released fit tables.
"""
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valconf import confidence, config, data, rating, results  # noqa: E402


def main():
    exp, subject = "exp1", "sub02"
    prepared = data.load_subject(exp, subject)
    stats = prepared["item_stats"]
    alpha = rating.fit_alpha(stats)["alpha"]
    saved = results.read(exp, "participants").set_index("subject").loc[subject]
    noise = results.read(exp, "decision").set_index("subject").loc[subject, "s"]
    fit = results.confidence_fits(exp)[subject]["RASE"]
    trials = prepared["rt_report"]
    n = trials["n_after"]

    # Recreate the same draws used to fit the released confidence model.
    inputs = confidence.build_caches(
        prepared["trial_items"], prepared["trial_chosen_pos"],
        prepared["trial_conf"], prepared["mean_lookup"], alpha, noise,
        n_sim=config.CONFIDENCE["n_sim"], seed=config.SEED, models=["RASE"],
    )["RASE"]
    cache = confidence.rase_cache(inputs, fit["w"])
    nll = confidence.neg_log_likelihood(
        fit["criteria"], cache, prob_floor=config.CONFIDENCE["prob_floor"]
    )
    bic = confidence.bic(nll, 4, n)

    print(f"Experiment 1 | {subject}")
    print(f"{stats.n_ratings.sum()} ratings | {n}/{trials['n_before']} choices retained")
    print(f"Rating alpha = {alpha:.6f}")
    print(f"RASE w = {fit['w']:.3f} | negative log likelihood = {nll:.4f} | BIC = {bic:.4f}")

    # Fail clearly if data, settings or stored results have changed.
    if (stats.n_ratings.sum(), trials["n_before"], n) != (192, 600, 592):
        raise SystemExit("Unexpected trial counts. Check the released data and RT filter.")
    for label, value, expected in [
        ("retained trials", n, fit["n_trials"]),
        ("alpha", alpha, saved["alpha"]),
        ("negative log likelihood", nll, fit["neg_logL"]),
        ("BIC", bic, fit["bic"]),
    ]:
        if not isclose(value, expected, rel_tol=1e-9, abs_tol=1e-10):
            raise SystemExit(f"{label} mismatch. Computed {value}, expected {expected}.")
    print("PASS | Recomputed values agree with the released fits.")


if __name__ == "__main__":
    main()
