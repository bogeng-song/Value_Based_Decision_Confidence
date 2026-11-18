# Results

The fitted models behind the paper, so that every figure can be redrawn without refitting.
Each table is written by one script (see the main README); rerunning a script overwrites it.

## `experiment1/`, `experiment2/`

| file | script | content |
| --- | --- | --- |
| `participants.csv` | `fit_rating_stage.py` | every participant: exclusion metrics, rating-stage fit, exclusion decision |
| `decision_fits.csv` | `fit_decision_stage.py` | decision stage, participants who reach it |
| `confidence_fits.csv` | `fit_confidence_stage.py` | confidence stage, analysed participants &times; 7 models |
| `predictions.csv.gz` | `predict_confidence.py` | each model's predicted mean confidence on every analysed trial |
| `recovery_fits.csv` | `run_recovery.py` | model recovery |
| `recovery_params.csv` | `run_recovery.py` | parameter recovery |

### `participants.csv`

| column | meaning |
| --- | --- |
| `subject` | participant |
| `rating_sd` | SD of the participant's 64 mean food ratings |
| `item_mad` | median absolute deviation of the same 64 means |
| `accuracy` | share of trials on which the highest-rated food was chosen |
| `conf_mode_fraction` | share of trials given the most-used confidence rating |
| `n_trials` | trials left after the response-time filter |
| `rt_excluded_frac` | share of trials removed by the response-time filter |
| `alpha` | rating-stage noise scale: SD of a food's ratings = `alpha` &times; &mu;(100 &minus; &mu;) |
| `alpha_r2` | R&sup2; of that fit across the participant's 64 foods |
| `excluded_at` | the first stage whose exclusion rule applies (`rating`, `decision`, `confidence`), empty if none |
| `reason` | the rules that apply, with the values |
| `analysed` | in every analysis of the paper |

### `decision_fits.csv`

| column | meaning |
| --- | --- |
| `s` | extra decision noise (rating points): the SD of a food's value sample is `alpha` &times; &mu;(100 &minus; &mu;) + `s` |
| `neg_logL`, `bic` | fit to the choices (one free parameter) |
| `n_trials` | trials fitted |

### `confidence_fits.csv`

One row per participant and model (`RASE`, `PE`, `Top2Diff`, `Softmax`, `BCH`, `ProbTop2Diff`, `Entropy`).

| column | meaning |
| --- | --- |
| `w` | RASE only: the weight on Top2Diff (c = x(1) &minus; w x(2)) |
| `c1`, `c2`, `c3` | the confidence criteria, on the scale of the model's confidence variable |
| `neg_logL`, `k`, `bic` | fit to the choice-and-confidence data; `k` free parameters |
| `n_trials` | trials fitted |

### `predictions.csv.gz`

One row per analysed trial: `subject`, `trial` (as in `data/.../choices.csv`) and one column per
model holding its predicted mean confidence (1&ndash;4) on that trial.

### `recovery_fits.csv`, `recovery_params.csv`

`recovery_fits.csv`: one row per synthetic dataset (`true_model`, `subject`) and fitted model, with
`neg_logL`, `bic` and `won` (lowest BIC of the seven). `recovery_params.csv`: one row per synthetic
dataset and parameter (`c1`&ndash;`c3`, and `w` for RASE), the generating (`true`) and recovered value.

## `perceptual/`

`model_comparison.csv`, written by `perceptual_reanalysis/fit_rase_xue2026.ipynb`: for each of the
15 participants of Xue, Shekhar and Rahnev (2026, Experiment 1), RASE's `w` and the BIC of RASE, PE
and Top2Diff.
