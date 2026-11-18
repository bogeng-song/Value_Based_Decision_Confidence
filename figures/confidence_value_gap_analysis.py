"""Human confidence regressions using item mean ratings and signed value gaps.

Used by Figure5_confidence_and_value.ipynb (panel C). Existing figure helpers
supply data exclusions and colors; this module does not fit cognitive models.
"""
from __future__ import annotations
import hashlib
import json
import warnings
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLMParams
import figstyle as F
import figstats as S

MODELS = {
    "chosen": {"label": "Chosen-item regression", "absolute": "chosen_value",
               "relative": "chosen_advantage", "absolute_label": "Chosen\nvalue",
               "relative_label": "Chosen - best\nunchosen value"},
    "highest": {"label": "Highest-item regression", "absolute": "top_value",
                "relative": "top2diff", "absolute_label": "Highest\nvalue",
                "relative_label": "Highest - second\nhighest value"},
}
# The added chosen + top-two-gap sensitivity model has its own correction family.
MODELS["chosen_top2"] = {
    "label": "Chosen value + top-two gap", "absolute": "chosen_value",
    "relative": "top2diff", "absolute_label": "Chosen\nvalue",
    "relative_label": "Highest - second\nhighest value"}
TABLE_PREFIX = "table_conf_value_gap"


def _test_family(regression):
    return "chosen_top2_sensitivity" if regression == "chosen_top2" else "original_two_regressions"


def _save_table(frame, name, out_dir):
    frame.to_csv(Path(out_dir) / f"{TABLE_PREFIX}_{name}.csv", index=False,
                 float_format="%.12g")


def build_trials(datasets):
    """Actual human trials, with the manuscript's participant/RT exclusions."""
    frames, audit = [], []
    for exp, d in datasets.items():
        for sub in d["subjects"]:
            prep = F.prepare(d, sub)
            frame = F.trial_frame(prep, sub)
            values = np.asarray(prep["mean_lookup"], float)[prep["trial_items"]]
            chosen_pos = np.asarray(prep["trial_chosen_pos"], int)
            assert values.shape == (len(frame), 3)
            assert np.all((chosen_pos >= 0) & (chosen_pos < 3))
            remaining = values.copy()
            remaining[np.arange(len(frame)), chosen_pos] = -np.inf
            frame["best_unchosen_value"] = remaining.max(axis=1)
            frame["chosen_advantage"] = frame.chosen_value - frame.best_unchosen_value
            frame.insert(0, "exp", exp)
            frame.insert(2, "sub_uid", exp + "__" + sub)
            frame["retained_trial"] = np.arange(1, len(frame) + 1)
            for pos in range(3):
                frame[f"item_{pos}"] = prep["trial_items"][:, pos]
                frame[f"value_{pos}"] = values[:, pos]
            np.testing.assert_allclose(frame.chosen_value,
                values[np.arange(len(frame)), chosen_pos])
            np.testing.assert_allclose(frame.top2diff, frame.top_value - frame.middle_value)
            # Independent value-only check, valid even with equal item ratings.
            check_remaining = np.where(frame.chosen_value == frame.top_value,
                                       frame.middle_value, frame.top_value)
            np.testing.assert_allclose(frame.best_unchosen_value, check_remaining)
            required = ["conf", "chosen_value", "chosen_advantage", "top_value", "top2diff"]
            valid = np.isfinite(frame[required].to_numpy(float)).all(axis=1)
            valid &= frame.conf.between(1, 4).to_numpy()
            kept = frame.loc[valid].copy()
            audit.append({"exp": exp, "sub_id": sub, "sub_uid": exp + "__" + sub,
                "n_input": len(frame), "n_trials": len(kept), "n_invalid": int((~valid).sum()),
                "n_negative_chosen_gap": int((kept.chosen_advantage < 0).sum()),
                "n_zero_chosen_gap": int((kept.chosen_advantage == 0).sum()),
                "n_top_ties": int((kept.top2diff == 0).sum())})
            frames.append(kept)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(audit)


def make_model_data(trials, models=None, value_per=10.0, min_trials=20):
    """Identical trials in both specifications; participant-centered predictors."""
    models = models or MODELS
    output, diagnostics = {}, []
    for model, spec in models.items():
        frames = []
        for uid, g in trials.groupby("sub_uid", sort=False):
            x = g[[spec["absolute"], spec["relative"]]].to_numpy(float)
            if len(g) < min_trials:
                raise ValueError(f"{uid}: only {len(g)} valid trials (minimum {min_trials}).")
            means, sds = x.mean(axis=0), x.std(axis=0, ddof=1)
            if not np.all(np.isfinite(sds)) or np.any(sds <= 1e-12):
                raise ValueError(f"{uid}, {model}: constant/nonfinite predictor.")
            z = (x - means) / sds
            design = np.column_stack([np.ones(len(g)), z])
            if np.linalg.matrix_rank(design) != 3:
                raise ValueError(f"{uid}, {model}: unidentified three-column design.")
            frame = g[["exp", "sub_id", "sub_uid", "retained_trial", "conf"]].copy()
            frame["absolute_raw"], frame["relative_raw"] = x.T
            frame["absolute_z"], frame["relative_z"] = z.T
            frame["absolute_per10"], frame["relative_per10"] = ((x - means) / value_per).T
            np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(z.std(axis=0, ddof=1), 1, atol=1e-12)
            corr = float(np.corrcoef(z.T)[0, 1])
            diagnostics.append({"exp": g.exp.iloc[0], "sub_id": g.sub_id.iloc[0],
                "sub_uid": uid, "regression": model, "n_trials": len(g),
                "absolute_mean": means[0], "relative_mean": means[1],
                "absolute_sd": sds[0], "relative_sd": sds[1],
                "predictor_r": corr, "vif": 1.0 / (1.0 - corr ** 2),
                "design_rank": 3, "condition_number_z": np.linalg.cond(design)})
            frames.append(frame)
        output[model] = pd.concat(frames, ignore_index=True)
    # Both regressions must describe exactly the same observations.
    keys = ["sub_uid", "retained_trial"]
    first = next(iter(output.values()))[keys].reset_index(drop=True)
    for frame in output.values():
        pd.testing.assert_frame_equal(first, frame[keys].reset_index(drop=True))
    return output, pd.DataFrame(diagnostics)


def fit_ols(model_data, scales=("z", "per10")):
    coefficients, fits = [], []
    for model, frame in model_data.items():
        for uid, g in frame.groupby("sub_uid", sort=False):
            for scale in scales:
                columns = [f"absolute_{scale}", f"relative_{scale}"]
                x = sm.add_constant(g[columns].to_numpy(float), has_constant="add")
                y = g.conf.to_numpy(float)
                fitted = sm.OLS(y, x).fit()
                # A separate linear-algebra implementation checks column alignment.
                expected = np.linalg.lstsq(x, y, rcond=None)[0]
                np.testing.assert_allclose(fitted.params, expected, rtol=1e-10, atol=1e-12)
                ci = fitted.conf_int(alpha=.05)
                common = {"exp": g.exp.iloc[0], "sub_id": g.sub_id.iloc[0],
                    "sub_uid": uid, "regression": model, "scale": scale,
                    "n_trials": len(g), "r2": fitted.rsquared}
                fits.append({**common, "adjusted_r2": fitted.rsquared_adj,
                    "intercept": fitted.params[0], "intercept_se": fitted.bse[0],
                    "rmse": np.sqrt(np.mean(fitted.resid ** 2))})
                for j, term in enumerate(["absolute", "relative"], 1):
                    coefficients.append({**common, "predictor": term,
                        "beta": fitted.params[j], "se": fitted.bse[j],
                        "ci_low": ci[j, 0], "ci_high": ci[j, 1]})
    return pd.DataFrame(coefficients), pd.DataFrame(fits)


def summarize_ols(coefficients):
    rows, contrasts = [], []
    for (exp, model, scale, term), g in coefficients.groupby(
            ["exp", "regression", "scale", "predictor"], sort=False):
        result = S.one_sample(g.beta, 0)
        sem = g.beta.std(ddof=1) / np.sqrt(len(g))
        half_ci = stats.t.ppf(.975, len(g) - 1) * sem
        rows.append({"exp": exp, "regression": model, "scale": scale,
            "predictor": term, "n": result["n"], "mean_beta": result["mean"],
            "sd": result["sd"], "sem": sem, "ci_low": result["mean"] - half_ci,
            "ci_high": result["mean"] + half_ci, "t": result["t"],
            "df": result["df"], "p": result["p"], "d": result["d"]})
    summary = pd.DataFrame(rows)
    summary["p_holm"] = np.nan
    summary["test_family"] = summary.regression.map(_test_family)
    for _, idx in summary.groupby(["exp", "scale", "test_family"]).groups.items():
        # Four coefficient-vs-zero tests per experiment and scaling.
        summary.loc[idx, "p_holm"] = S.holm(summary.loc[idx, "p"])
    for (exp, model, scale), g in coefficients.groupby(
            ["exp", "regression", "scale"], sort=False):
        wide = g.pivot(index="sub_uid", columns="predictor", values="beta")
        diff = wide.absolute - wide.relative
        result = S.one_sample(diff, 0)
        sem = diff.std(ddof=1) / np.sqrt(len(diff))
        half_ci = stats.t.ppf(.975, len(diff) - 1) * sem
        contrasts.append({"exp": exp, "regression": model, "scale": scale,
            "n": len(diff), "mean_difference": diff.mean(), "sem": sem,
            "ci_low": diff.mean() - half_ci, "ci_high": diff.mean() + half_ci,
            "t": result["t"], "df": result["df"], "p": result["p"],
            "dz": result["d"]})
    contrasts = pd.DataFrame(contrasts)
    contrasts["p_holm"] = np.nan
    contrasts["test_family"] = contrasts.regression.map(_test_family)
    for _, idx in contrasts.groupby(["exp", "scale", "test_family"]).groups.items():
        contrasts.loc[idx, "p_holm"] = S.holm(contrasts.loc[idx, "p"])
    return summary, contrasts


def validate_ols_scaling(coefficients, diagnostics, value_per=10.0):
    """Standardizing X should rescale its coefficient without changing the fit."""
    wide = coefficients.pivot(index=["exp", "sub_id", "sub_uid", "regression", "predictor"],
                               columns="scale", values="beta").reset_index()
    diag = diagnostics.set_index(["sub_uid", "regression"])
    for _, r in wide.iterrows():
        sd = diag.loc[(r.sub_uid, r.regression), r.predictor + "_sd"]
        np.testing.assert_allclose(r["z"], r["per10"] * sd / value_per,
                                   rtol=1e-10, atol=1e-12)
    print(f"Checked standardized/raw scaling for {len(wide)} participant coefficients.")


def _mixed_fingerprint(model_data, settings):
    h = hashlib.sha256(Path(__file__).read_bytes())
    for model, frame in model_data.items():
        h.update(model.encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()


def _mixed_wald(fe, cov, weights):
    contrast = pd.Series(weights, dtype=float).reindex(fe.index, fill_value=0.0).to_numpy()
    beta = float(contrast @ fe.to_numpy())
    variance = float(contrast @ cov.to_numpy() @ contrast)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(f"Invalid Wald contrast variance for {weights}: {variance}")
    se = float(np.sqrt(variance))
    z = beta / se
    return {"beta": beta, "se": se, "ci_low": beta - 1.95996398454 * se,
            "ci_high": beta + 1.95996398454 * se, "z": z,
            "p": float(2 * stats.norm.sf(abs(z)))}


def fit_mixed(model_data, out_dir, *, reml=True, maxiter=500,
              methods=("lbfgs", "bfgs"), reuse_cache=True, variant="standard"):
    """Fit participant random intercepts and both random slopes.

    The uncorrelated variant fixes all random-effect covariances at zero.
    The experiment_interactions variant fits only pooled data and estimates
    experiment differences in each fixed slope. Each variant has its own cache.
    """
    if variant not in {"standard", "uncorrelated", "experiment_interactions"}:
        raise ValueError(f"Unknown mixed-model variant: {variant}")
    uncorrelated = variant == "uncorrelated"
    interactions = variant == "experiment_interactions"
    if uncorrelated and any(method not in {"lbfgs", "bfgs"} for method in methods):
        raise ValueError("Use lbfgs or bfgs for the uncorrelated random effects.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = ["pooled"] if interactions else ["exp1", "exp2", "pooled"]
    prefix = "mixed" if variant == "standard" else f"mixed_{variant}"
    random_formula = "1 + absolute_z + relative_z"
    settings = {"reml": reml, "maxiter": maxiter, "methods": list(methods),
                "random": random_formula, "cohorts": cohorts, "variant": variant}
    fingerprint = _mixed_fingerprint(model_data, settings)
    names = [f"{prefix}_{part}" for part in
             ("coefficients", "contrasts", "subjects", "diagnostics", "fixed_all")]
    meta_path = out_dir / f"conf_value_gap_{prefix}_cache.json"
    if reuse_cache and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        paths = [out_dir / f"{TABLE_PREFIX}_{name}.csv" for name in names]
        if metadata.get("fingerprint") == fingerprint and all(p.exists() for p in paths):
            print("Loaded matching mixed-model tables (data, code, and settings fingerprint checked).")
            return tuple(pd.read_csv(p) for p in paths)
    coefficients, contrasts, subjects, diagnostics, fixed_all = [], [], [], [], []
    try:
        from threadpoolctl import threadpool_limits
        thread_context = threadpool_limits(limits=1)
    except ImportError:
        thread_context = nullcontext()
    with thread_context:
        for cohort in cohorts:
            for model, all_data in model_data.items():
                data = (all_data.copy() if cohort == "pooled" else
                        all_data.loc[all_data.exp == cohort].copy())
                data["is_exp2"] = (data.exp == "exp2").astype(float)
                formula = "conf ~ absolute_z + relative_z" + (" + is_exp2" if cohort == "pooled" else "")
                if interactions:
                    if set(data.exp) != {"exp1", "exp2"}:
                        raise ValueError("The interaction model requires both experiments.")
                    formula += " + is_exp2:absolute_z + is_exp2:relative_z"
                print(f"Fitting {variant} mixed model: {cohort}, {model}; "
                      f"{data.sub_uid.nunique()} participants, {len(data)} trials", flush=True)
                model_object = smf.mixedlm(formula, data, groups="sub_uid",
                                           re_formula=random_formula)
                fit_kwargs = {}
                if uncorrelated:
                    identity = np.eye(model_object.k_re)
                    fit_kwargs["start_params"] = MixedLMParams.from_components(
                        fe_params=np.zeros(model_object.k_fe), cov_re=identity)
                    fit_kwargs["free"] = MixedLMParams.from_components(
                        fe_params=np.ones(model_object.k_fe), cov_re=identity)
                attempts, fitted = [], None
                for method in methods:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        try:
                            candidate = model_object.fit(reml=reml, method=method,
                                maxiter=maxiter, disp=False, **fit_kwargs)
                            messages = [str(w.message) for w in caught]
                            attempts.append({"method": method, "converged": bool(candidate.converged),
                                             "warnings": messages})
                            fitted = candidate
                            if candidate.converged and np.isfinite(candidate.fe_params).all():
                                break
                        except Exception as error:
                            attempts.append({"method": method, "error": repr(error),
                                             "warnings": [str(w.message) for w in caught]})
                if fitted is None or not fitted.converged:
                    raise RuntimeError(f"Mixed model did not converge: {cohort}, {model}: {attempts}")
                fe = fitted.fe_params
                cov = fitted.cov_params().loc[fe.index, fe.index]
                if not np.isfinite(cov.to_numpy()).all() or np.any(np.diag(cov) <= 0):
                    raise RuntimeError(f"Invalid fixed-effect covariance: {cohort}, {model}")
                random_cov = fitted.cov_re.to_numpy()
                max_offdiag = float(np.max(np.abs(random_cov - np.diag(np.diag(random_cov)))))
                if uncorrelated and max_offdiag > 1e-10:
                    raise RuntimeError("The optimizer did not enforce zero random-effect covariances.")
                eig = np.linalg.eigvalsh(random_cov)
                near_singular = bool(eig.min() < max(1e-10, eig.max() * 1e-6))
                all_messages = list(dict.fromkeys(m for a in attempts for m in a.get("warnings", [])))
                common = {"cohort": cohort, "regression": model,
                          "n_subjects": data.sub_uid.nunique(), "n_trials": len(data),
                          "converged": bool(fitted.converged)}
                fixed_rows = [{**common, "term": term, **_mixed_wald(fe, cov, {term: 1})}
                              for term in fe.index]
                if interactions:
                    interaction_rows = [r for r in fixed_rows if r["term"].startswith("is_exp2:")]
                    for row, adjusted in zip(interaction_rows, S.holm([r["p"] for r in interaction_rows])):
                        row["p_holm"] = adjusted
                fixed_all.extend(fixed_rows)
                for experiment in ("exp1", "exp2") if interactions else (None,):
                    simple = {**common, "experiment": experiment} if interactions else common
                    absolute, relative = {"absolute_z": 1}, {"relative_z": 1}
                    if experiment == "exp2":
                        absolute["is_exp2:absolute_z"] = 1
                        relative["is_exp2:relative_z"] = 1
                    for label, weights in (("absolute", absolute), ("relative", relative)):
                        coefficients.append({**simple, "term": f"{label}_z",
                                             **_mixed_wald(fe, cov, weights), "predictor": label})
                    difference = _mixed_wald(fe, cov, {**absolute, **dict.fromkeys(relative, -1)})
                    contrasts.append({**simple, "difference": difference.pop("beta"), **difference})
                random_effects = fitted.random_effects
                intercept_name = fitted.cov_re.index[0]
                for uid, g in data.groupby("sub_uid", sort=False):
                    random = random_effects[uid]
                    for label, term in [("intercept", "Intercept"),
                                        ("absolute", "absolute_z"), ("relative", "relative_z")]:
                        offset_term = "is_exp2" if label == "intercept" else f"is_exp2:{term}"
                        fixed = float(fe[term] + fe.get(offset_term, 0) * g.is_exp2.iloc[0])
                        random_term = float(random[intercept_name if label == "intercept" else term])
                        subjects.append({"cohort": cohort, "exp": g.exp.iloc[0],
                            "regression": model, "sub_id": g.sub_id.iloc[0], "sub_uid": uid,
                            "predictor": label, "beta": fixed + random_term,
                            "random_effect": random_term, "fixed_effect": fixed,
                            "n_trials": len(g)})
                diagnostics.append({**common, "formula": formula,
                    "random_formula": random_formula, "reml": reml,
                    "random_covariance": "diagonal" if uncorrelated else "unstructured",
                    "max_abs_random_cov_offdiag": max_offdiag,
                    "optimizer": attempts[-1]["method"], "log_likelihood": fitted.llf,
                    "residual_variance": fitted.scale, "min_random_cov_eigenvalue": eig.min(),
                    "max_random_cov_eigenvalue": eig.max(), "near_singular_random_cov": near_singular,
                    "warnings": " | ".join(all_messages), "attempts": json.dumps(attempts)})
                (out_dir / f"conf_value_gap_{prefix}_{cohort}_{model}.txt").write_text(
                    str(fitted.summary()) + "\n\nOptimizer diagnostics:\n" + json.dumps(attempts, indent=2),
                    encoding="utf-8")
                print(f"  converged; beta(value)={fe['absolute_z']:.4f}, "
                      f"beta(gap)={fe['relative_z']:.4f}; near-singular covariance={near_singular}", flush=True)
    coefficient_table = pd.DataFrame(coefficients)
    contrast_table = pd.DataFrame(contrasts)
    for frame in [coefficient_table, contrast_table]:
        frame["p_holm"] = np.nan
        frame["test_family"] = frame.regression.map(_test_family)
        group_keys = ["cohort", "test_family"]
        if interactions:
            group_keys.append("experiment")
        for _, idx in frame.groupby(group_keys).groups.items():
            frame.loc[idx, "p_holm"] = S.holm(frame.loc[idx, "p"])
    tables = [coefficient_table, contrast_table, pd.DataFrame(subjects),
              pd.DataFrame(diagnostics), pd.DataFrame(fixed_all)]
    for name, frame in zip(names, tables):
        _save_table(frame, name, out_dir)
    meta_path.write_text(json.dumps({"fingerprint": fingerprint, "settings": settings}, indent=2),
                         encoding="utf-8")
    return tuple(tables)


def export_ols(trials, audit, model_data, diagnostics, coefficients, fits, summary, contrasts, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [("trials", trials), ("trial_audit", audit),
                        ("predictor_diagnostics", diagnostics), ("ols_individual", coefficients),
                        ("ols_fits", fits), ("ols_group", summary), ("ols_contrasts", contrasts)]:
        _save_table(frame, name, out_dir)


def print_results(summary, contrasts, mixed=None, mixed_contrasts=None):
    print("\nOLS coefficients for within-participant standardized predictors (confidence 1-4):")
    for _, r in summary.loc[summary.scale == "z"].iterrows():
        print(f"{r.exp} {r.regression:7} {r.predictor:8}: mean beta={r.mean_beta:.4f} "
              f"+/- {r['sem']:.4f} SEM; {S.apa_t(r.t, r.df, r.p_holm, r.d, 'd', holm=True)}")
    print("\nPaired standardized-coefficient contrasts: absolute minus relative")
    for _, r in contrasts.loc[contrasts.scale == "z"].iterrows():
        print(f"{r.exp} {r.regression:7}: delta beta={r.mean_difference:.4f}; "
              f"{S.apa_t(r.t, r.df, r.p_holm, r.dz, 'dz', holm=True)}")
    if mixed is not None:
        print("\nMixed-model fixed slopes for standardized predictors (Wald z tests):")
        for _, r in mixed.iterrows():
            print(f"{r.cohort:6} {r.regression:7} {r.predictor:8}: beta={r.beta:.4f}, "
                  f"95% CI [{r.ci_low:.4f}, {r.ci_high:.4f}], z={r.z:.2f}, "
                  f"{S.apa_p(r.p_holm, 'p(Holm)')}")
        print("\nMixed-model standardized-coefficient contrasts: absolute minus relative")
        for _, r in mixed_contrasts.iterrows():
            print(f"{r.cohort:6} {r.regression:7}: delta beta={r.difference:.4f}, "
                  f"95% CI [{r.ci_low:.4f}, {r.ci_high:.4f}], z={r.z:.2f}, "
                  f"{S.apa_p(r.p_holm, 'p(Holm)')}")

