"""
Shared style, palettes and data loading for the figure notebooks.

Every figure notebook imports this module, so a change here reaches every panel.

* One colour per thing across the paper. Human data are drawn in their
  experiment's colour -- Experiment 1 indigo (circles), Experiment 2 wine
  (squares); the perceptual task is dark teal. The seven confidence models use
  the colour-blind-safe Okabe-Ito palette; evidence- vs probability-based models
  differ by line style (solid vs dashed) and bar fill (solid vs hatched). The
  decision model's predictions are near-black.
* Panel sizes are fixed in millimetres, so the saved panels tile into a figure
  without rescaling.

Loading: ``load_all()`` reads the shared data (data/) and the result tables
(results/); nothing here fits a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ============================================================
# WHERE THINGS ARE
# ============================================================

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "figures" / "output"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from valconf import config as _cfg                          # noqa: E402

EXPERIMENTS = {e: {"label": c["label"], "short": c["short"], "layout": c["layout"]}
               for e, c in _cfg.EXPERIMENTS.items()}

DECISION_MODEL = "decision"     # the decision model: largest of three samples, extra noise s
SIGMA_MODEL = "Parabola"        # the rating-noise shape, sigma = alpha * mu * (100 - mu)

# ============================================================
# SIZES  (millimetres -> inches)
# ============================================================

MM = 1 / 25.4
SINGLE = (62 * MM, 52 * MM)     # one ordinary panel
NARROW = (44 * MM, 52 * MM)     # a two-group strip plot
WIDE = (88 * MM, 52 * MM)       # a panel with many groups
SMALL = (40 * MM, 34 * MM)      # one cell of a small-multiples grid


# ============================================================
# COLOUR
# ============================================================

DATA_COLOR = "#000000"
INK = "#222222"
MUTED = "#767676"
FAINT = "#D6D6D6"
CHANCE_COLOR = "#8C8C8C"

# ---- confidence models -------------------------------------------------
# RASE (relative-absolute strength of evidence): c = w * Top2Diff + (1 - w) * PE
MODEL_ORDER = ["RASE", "PE", "Top2Diff", "Softmax", "BCH", "ProbTop2Diff", "Entropy"]
MODEL_LABEL = {m: m for m in MODEL_ORDER}
EVIDENCE_MODELS = ("RASE", "PE", "Top2Diff", "Softmax")
PROBABILITY_MODELS = ("BCH", "ProbTop2Diff", "Entropy")

MODEL_COLOR = {
    "RASE":         "#0072B2",   # blue -- the reported model
    "PE":           "#E69F00",   # orange
    "Top2Diff":     "#009E73",   # bluish green
    "Softmax":      "#CC79A7",   # reddish purple
    "BCH":          "#D55E00",   # vermillion
    "ProbTop2Diff": "#56B4E9",   # sky blue
    # Okabe-Ito's yellow (#F0E442) is unreadable as a thin line on white, so
    # the eighth slot uses a dark gold that keeps the hue family.
    "Entropy":      "#8C6D1F",
}
DASH = (0, (4.0, 1.6))


def model_style(m):
    """Line style for one confidence model: solid = evidence, dashed = probability."""
    return {
        "color": MODEL_COLOR.get(m, MUTED),
        "ls": DASH if m in PROBABILITY_MODELS else "-",
        "lw": 1.8 if m == "RASE" else 1.1,
        "zorder": 5 if m == "RASE" else 3,
    }


# ---- decision model ----------------------------------------------------
DECISION_LABEL = "Decision model"
MODEL_OVERLAY = INK               # how the decision model is drawn over data


# ---- experiments -------------------------------------------------------
EXP_COLOR = {"exp1": "#332288", "exp2": "#882255"}     # indigo, wine (see the design notes)
EXP_STYLE = {
    "exp1": {"color": EXP_COLOR["exp1"], "bar": EXP_COLOR["exp1"],
             "marker": "o", "mfc": EXP_COLOR["exp1"], "ls": "-"},
    "exp2": {"color": EXP_COLOR["exp2"], "bar": EXP_COLOR["exp2"],
             "marker": "s", "mfc": EXP_COLOR["exp2"], "ls": (0, (3.0, 1.5))},
}
BAR_WIDTH = 0.62

# ---- the perceptual comparison task (Xue, Shekhar & Rahnev, 2026, Experiment 1) ----
# Fitted by perceptual_reanalysis/fit_rase_xue2026.ipynb; Figure 7 reads its result table.
PERCEPTION_DIR = REPO / "results" / "perceptual"
PERCEPTION_COLOR = "#00626B"     # dark teal
PERCEPTION_LABEL = "Perceptual task"

# ---- recovery ----------------------------------------------------------
RECOVERY_CMAP = "Blues"
RECOVERY_BAR = dict(EXP_COLOR)   # one bar per experiment: the experiment colours
DIAGONAL_BOX = "#D62728"


def lighten(color, amount=0.55):
    """Mix a colour toward white; used for hatched probability-model bars."""
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


# ============================================================
# STYLE
# ============================================================

def use_style(base=7.0):
    """Journal defaults: 7 pt Arial, thin outward spines, editable text."""
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                            "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base + 0.5,
        "axes.titleweight": "normal",
        "axes.titlepad": 4,
        "axes.labelsize": base,
        "axes.labelpad": 2.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": base - 0.5,
        "ytick.labelsize": base - 0.5,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.6,
        "errorbar.capsize": 0,
        "hatch.linewidth": 0.5,
        "legend.fontsize": base - 0.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 1.0,
        "figure.dpi": 200,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
    })


def text_sizes(label=9.0, tick=8.0, legend=8.0, text=8.0, title=None):
    """
    Text sizes (pt) for the figures a cell draws next. Every figure cell calls this from
    its settings block (LABEL_SIZE, TICK_SIZE, LEGEND_SIZE, TEXT_SIZE), because one size
    cannot suit every panel size. It sets matplotlib's defaults, so axis labels, tick
    labels, legends, titles and any text without its own fontsize follow; it holds until
    the next call. `title` defaults to the axis-label size.
    """
    title = label if title is None else title
    mpl.rcParams.update({
        "font.size": text,
        "axes.labelsize": label, "figure.labelsize": label,
        "axes.titlesize": title, "figure.titlesize": title,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "legend.fontsize": legend,
    })


def tidy(ax, offset=3):
    """
    Offset the left and bottom spines outward -- the usual journal look.

    Moving a spine makes matplotlib rebuild that axis's tick objects, which
    silently drops any rotation or alignment already set on the tick labels --
    it is why rotated model names came back horizontal and overlapped. The
    label styling is captured first and restored afterwards; rotation also goes
    through tick_params so it survives any later rebuild.
    """
    saved = {}
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        labels = axis.get_ticklabels()
        if labels:
            t = labels[0]
            saved[name] = (t.get_rotation(), t.get_horizontalalignment(),
                           t.get_rotation_mode())
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", offset))
    for name, (rot, ha, mode) in saved.items():
        ax.tick_params(axis=name, labelrotation=rot)
        axis = ax.xaxis if name == "x" else ax.yaxis
        for t in axis.get_ticklabels():
            t.set_horizontalalignment(ha)
            t.set_rotation_mode(mode)
    return ax


def chance(ax, y, text="chance"):
    ax.axhline(y, color=CHANCE_COLOR, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    if text:
        ax.text(1.0, y, text, transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=mpl.rcParams["font.size"] - 1,
                color=CHANCE_COLOR)


def data_points(ax, x, m, s=None, exp=None, label="Data", line=False,
                zorder=8, ms=3.6, elw=0.7):
    """
    Human data: markers with SEM whiskers.

    With ``exp`` given, the experiment's colour, marker and line style are
    used; otherwise black open circles, which is the convention in every
    data-versus-model panel.
    """
    st = EXP_STYLE.get(exp) if exp else None
    col = st["color"] if st else DATA_COLOR
    ax.errorbar(x, m, yerr=s,
                marker=st["marker"] if st else "o",
                markersize=ms,
                markerfacecolor=st["mfc"] if st else "white",
                markeredgecolor=col, markeredgewidth=0.8,
                linestyle=(st["ls"] if (st and line) else "none"),
                linewidth=0.9 if line else 0,
                color=col, ecolor=col, elinewidth=elw,
                label=label, zorder=zorder)


def bar_dots(ax, x, v, color, seed=0, width=BAR_WIDTH, label=None,
             dot_size=6, dot_alpha=0.3):
    """
    One bar (mean), a SEM error bar at its centre, and the participants as
    dots confined to the RIGHT half of the bar, so no dot sits on the error
    bar. The left half is left free for a model marker.

    Returns (mean, sem, n) over the finite values.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    m, s = float(v.mean()), float(sem(v))
    ax.bar(x, m, width=width, color=color, edgecolor="none", zorder=2,
           label=label)
    xs = x + np.random.default_rng(seed).uniform(0.12 * width, 0.44 * width,
                                                 len(v))
    # white-filled dots with a dark edge: readable on the dark experiment colours
    ax.scatter(xs, v, s=dot_size, facecolor=(1, 1, 1, 0.85),
               edgecolor=(0, 0, 0, min(1.0, dot_alpha + 0.45)),
               linewidth=0.4, zorder=4)
    ax.errorbar(x, m, yerr=s, fmt="none", ecolor=DATA_COLOR, elinewidth=0.9,
                capsize=2.0, capthick=0.9, zorder=6)
    return m, s, len(v)


def panel_letters(fig, axes, letters="abcdefgh", dx_mm=8.0, dy_mm=2.0):
    """
    Bold panel letters just outside each axes' top-left corner.

    Offsets are in millimetres from the axes box, so narrow and wide panels get
    their letters at the same distance. Call after tight_layout.
    """
    fw, fh = fig.get_size_inches()
    for ax, letter in zip(axes, letters):
        pos = ax.get_position()
        fig.text(pos.x0 - dx_mm * MM / fw, pos.y1 + dy_mm * MM / fh, letter,
                 ha="left", va="bottom", fontweight="bold", color=INK,
                 fontsize=mpl.rcParams["font.size"] + 2)


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


def regression_band(ax, x, y, color, lw=1.2, alpha=0.15, zorder=2):
    """OLS line with its 95% confidence band over the range of x."""
    from scipy import stats as sps
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    b1, b0 = np.polyfit(x, y, 1)
    gx = np.linspace(x.min(), x.max(), 200)
    yhat = b0 + b1 * gx
    resid = y - (b0 + b1 * x)
    s = np.sqrt(resid @ resid / (n - 2))
    se = s * np.sqrt(1 / n + (gx - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    t = sps.t.ppf(0.975, n - 2)
    ax.fill_between(gx, yhat - t * se, yhat + t * se, color=color, alpha=alpha,
                    lw=0, zorder=zorder)
    ax.plot(gx, yhat, color=color, lw=lw, zorder=zorder + 1)


def subject_dots(ax, x, v, seed=0, width=0.08, marker="o", filled=False,
                 size=4, alpha=0.6, side="right"):
    """
    Participants as dots beside a bar.

    They sit on ONE side of the bar centre by default, so they never cover the
    SEM error bar drawn there -- the convention used in every bar panel. Pass
    side="both" for the old centred jitter. ``width`` keeps its meaning: the
    dots span the same distance from the centre as the old jitter did.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    if side == "both":
        xs = x + rng.uniform(-width, width, len(v))
    else:
        sign = -1.0 if side == "left" else 1.0
        xs = x + sign * rng.uniform(0.25 * width, width, len(v))
    ax.scatter(xs, v, s=size, marker=marker,
               facecolor=DATA_COLOR if filled else "white",
               edgecolor=DATA_COLOR, linewidth=0.35, alpha=alpha, zorder=3)


def data_handle(exp):
    """Legend handle for one experiment's data (its colour and marker)."""
    st = EXP_STYLE[exp]
    return Line2D([], [], marker=st["marker"], ls="none", mfc=st["mfc"],
                  mec=st["color"], mew=0.8, ms=3.6)


def model_handles(models=None, include_data=True, exp=None, data_label="Data"):
    """
    Legend handles for data + confidence models, in the house style. With
    ``exp`` the data entry is that experiment's; without it there is one data
    entry per experiment ("Data, Exp 1", "Data, Exp 2"), for shared keys.
    """
    models = models or MODEL_ORDER
    h, l = [], []
    if include_data:
        for e in ([exp] if exp else list(EXPERIMENTS)):
            h.append(data_handle(e))
            l.append(data_label if exp else f"{data_label}, {EXPERIMENTS[e]['short']}")
    for m in models:
        st = model_style(m)
        h.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=st["lw"]))
        l.append(MODEL_LABEL[m])
    return h, l


def model_bar_handles(models=None):
    models = models or MODEL_ORDER
    h = []
    for m in models:
        c = MODEL_COLOR[m]
        if m in PROBABILITY_MODELS:
            h.append(Patch(facecolor=lighten(c), edgecolor=c, hatch="//////",
                           linewidth=0.6))
        else:
            h.append(Patch(facecolor=c, edgecolor=c, linewidth=0.6))
    return h, [MODEL_LABEL[m] for m in models]


def key_figure(handles, labels, ncol=1, size=(34 * MM, 34 * MM)):
    """A legend on its own, to place once in a combined plate."""
    fig = plt.figure(figsize=size)
    fig.legend(handles, labels, loc="center", ncol=ncol, frameon=False)
    return fig


def save(fig, stem, formats=("pdf", "png", "svg"), out_dir=None):
    out = Path(out_dir or OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    # The tight crop treats an x label as zero-width (and a y label as zero-height), so a label
    # longer than its axes was cut off; adding the labels to the default list keeps them whole.
    labels = [lab for a in fig.axes for lab in (a.xaxis.label, a.yaxis.label)
              if lab.get_visible() and lab.get_text()]
    extra = fig.get_default_bbox_extra_artists() + labels
    for ext in formats:
        fig.savefig(out / f"{stem}.{ext}", facecolor="white", bbox_extra_artists=extra)
    print(f"  saved {stem}")


def jitter(n, width=0.16, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)


def sem(a, axis=0):
    a = np.asarray(a, float)
    n = np.sum(~np.isnan(a), axis=axis)
    return np.nanstd(a, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1))


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


# ============================================================
# LOADING
# ============================================================

def sigma_of(mu, spec):
    """Rating-noise SD at mean rating mu: alpha * mu * (100 - mu) (+ s), as in the model code."""
    from valconf.rating import value_sd
    return value_sd(np.asarray(mu, float), spec["alpha"], spec.get("add_sd", 0.0))


def load_experiment(exp, verbose=True):
    """
    Everything one experiment's figures need.

    subjects   the analysed participants (all exclusion rules passed)
    stage1     every participant: rating-stage alpha, item_stats (each food's mean,
               SD and number of ratings), exclusion metrics
    stage2     decision-stage fits: {"s"}
    stage3     confidence-stage fits: {"conf_results": {model: {"criteria", "w" (RASE),
               "neg_logL", "bic", "k"}}}
    """
    from valconf import data, results, screening

    part = results.read(exp, "participants")
    subs = screening.analysed(part)
    stage1 = {}
    for r in part.itertuples(index=False):
        prep = data.load_subject(exp, r.subject)
        stage1[r.subject] = {
            "alpha": float(r.alpha), "r2": float(r.alpha_r2), "item_stats": prep["item_stats"],
            "sigma_spec": {"shape": SIGMA_MODEL, "alpha": float(r.alpha)},
            "models": {SIGMA_MODEL: {"alpha": float(r.alpha), "r2": float(r.alpha_r2)}},
            "metrics": {k: getattr(r, k) for k in ("rating_sd", "item_mad", "accuracy",
                                                   "conf_mode_fraction", "n_trials")},
        }
    dec = results.read(exp, "decision").set_index("subject")
    stage2 = {s: {"s": float(r.s), "bic": float(r.bic)} for s, r in dec.iterrows()}
    fits = results.confidence_fits(exp)
    stage3 = {}
    for s, models in fits.items():
        cr = {}
        for m, f in models.items():
            cr[m] = {**f, "aic": 2 * f["neg_logL"] + 2 * f["k"]}
        stage3[s] = {"conf_results": cr}

    spec = EXPERIMENTS[exp]
    out = {"exp": exp, "label": spec["label"], "short": spec["short"], "layout": spec["layout"],
           "participants": part, "stage1": stage1, "stage2": stage2, "stage3": stage3,
           "subjects": subs, "n": len(subs)}
    if verbose:
        print(f"{spec['label']}: {len(part)} participants -> {len(subs)} analysed")
    return out


def load_all(verbose=True):
    return {e: load_experiment(e, verbose) for e in EXPERIMENTS}


def prepare(D, sub):
    """One participant's trials and arrays (data.load_subject, RT filter applied)."""
    from valconf import data
    return data.load_subject(D["exp"], sub)


def trial_frame(prepared, sub_id=None):
    """
    One row per trial: conf (1-4), acc (1 = highest-rated food chosen), top_value,
    middle_value, lowest_value, chosen_value, chosen_pos, top2diff, diff23,
    sum_value, mean_value, decision_rt, confidence_rt.
    """
    ti, tcp = prepared["trial_items"], prepared["trial_chosen_pos"]
    vals = prepared["mean_lookup"][ti]
    srt = np.sort(vals, axis=1)[:, ::-1]
    n = len(ti)
    df = pd.DataFrame({
        "conf": prepared["trial_conf"] + 1,
        "acc": (tcp == vals.argmax(axis=1)).astype(int),
        "top_value": srt[:, 0],
        "middle_value": srt[:, 1],
        "lowest_value": srt[:, 2],
        "chosen_value": vals[np.arange(n), tcp],
        "chosen_pos": tcp,
    })
    df["top2diff"] = df["top_value"] - df["middle_value"]
    df["diff23"] = df["middle_value"] - df["lowest_value"]
    df["sum_value"] = srt.sum(axis=1)
    df["mean_value"] = srt.mean(axis=1)
    df["decision_rt"] = prepared["trials"]["decision_rt"].to_numpy()
    df["confidence_rt"] = prepared["trials"]["confidence_rt"].to_numpy()
    if sub_id is not None:
        df.insert(0, "sub_id", sub_id)
    return df


def trials_of(D, verbose=False):
    tr = pd.concat([trial_frame(prepare(D, s), s) for s in D["subjects"]], ignore_index=True)
    if verbose:
        print(f"  {D['label']}: {len(tr)} trials, {tr.sub_id.nunique()} participants")
    return tr


def rank_arrays(trial_items, trial_chosen_pos, mean_lookup):
    """Rank of each position's value (0 = highest), the chosen food's rank, and the best food."""
    n_trials = len(trial_items)
    item_vals = mean_lookup[trial_items]
    rank_order = np.argsort(item_vals, axis=1)[:, ::-1]
    rank_of_pos = np.argsort(rank_order, axis=1)
    chosen_rank = rank_of_pos[np.arange(n_trials), trial_chosen_pos]
    best_pos = np.argmax(item_vals, axis=1)
    best_val = item_vals[np.arange(n_trials), best_pos]
    chose_best = (trial_chosen_pos == best_pos).astype(float)
    return item_vals, rank_of_pos, chosen_rank, best_pos, best_val, chose_best

def phi_by_subject(trials, drop_ties=True):
    """
    Phi: the within-participant Pearson correlation between confidence (1-4)
    and accuracy (1 = chose the item they rated highest).

    Trials where the two best items have the same mean rating are dropped by
    default: "accuracy" is undefined when there is no single best item.
    Participants with no variance in confidence or accuracy get NaN.
    """
    out = {}
    for s, g in trials.groupby("sub_id"):
        if drop_ties:
            g = g[g["top_value"] > g["middle_value"]]
        c = g["conf"].to_numpy(float)
        a = g["acc"].to_numpy(float)
        ok = len(c) > 2 and c.std() > 0 and a.std() > 0
        out[s] = float(np.corrcoef(c, a)[0, 1]) if ok else np.nan
    return pd.Series(out, name="phi")


def w_of(D, model="RASE"):
    """
    The fitted RASE weight w for every analysed participant: the weight on
    Top2Diff in c = w * Top2Diff + (1 - w) * PE. w = 0 is PE (the chosen
    option's value alone), w = 1 is Top2Diff (full discounting of the strongest
    competitor). It is fitted over -2..3 without bounds; every analysed
    participant lies within 0..1.
    """
    return pd.Series({s: float(D["stage3"][s]["conf_results"][model]["w"])
                      for s in D["subjects"]}, name="w")


def ic_table(D, criterion="BIC", models=None):
    """Participants x confidence models, AIC or BIC."""
    key = criterion.lower()
    first = D["stage3"][D["subjects"][0]]["conf_results"]
    models = models or [m for m in MODEL_ORDER if m in first]
    return pd.DataFrame(
        {m: {s: D["stage3"][s]["conf_results"][m][key] for s in D["subjects"]}
         for m in models})


def choice_probs(D, sub, variant, prep, n_sim=6000, seed=0):
    """
    Per-trial P(choose each position) under the fitted decision model (``variant``
    names the model for readability; there is one).
    """
    from valconf import decision
    return decision.simulate_choice_probs(extra_noise_of(D, sub), alpha_of(D, sub),
                                          prep["trial_items"], prep["mean_lookup"],
                                          n_sim=n_sim, seed=seed)


def extra_noise_of(D, sub):
    """The decision model's fitted extra noise s (rating points) for one participant."""
    return float(D["stage2"][sub]["s"])


def alpha_of(D, sub):
    """The participant's rating-stage noise scale alpha."""
    return float(D["stage1"][sub]["alpha"])


# ============================================================
# THE RATING PHASE
# ============================================================

def rating_summary(d, middle=(25.0, 75.0)):
    """
    Value-rating phase, one row per ANALYSED participant (model-free):

    mean_rating      mean of all their ratings (= mean of the 64 foods' mean ratings,
                     every food being rated the same number of times)
    sd_middle        mean, over foods whose mean rating lies in [middle], of the SD of
                     that food's ratings (sample SD of its three ratings)
    sd_extreme       the same over foods with a mean rating outside that range
    n_middle / n_extreme   how many foods fell in each range
    """
    lo, hi = middle
    rows = {}
    for s in d["subjects"]:
        st = d["stage1"][s]["item_stats"]
        mu = st["mean_rating"].to_numpy(float)
        sd = st["sd_rating"].to_numpy(float)
        mid = (mu >= lo) & (mu <= hi)
        rows[s] = {"mean_rating": float(np.average(mu, weights=st["n_ratings"])),
                   "sd_middle": float(sd[mid].mean()) if mid.any() else np.nan,
                   "sd_extreme": float(sd[~mid].mean()) if (~mid).any() else np.nan,
                   "n_middle": int(mid.sum()), "n_extreme": int((~mid).sum())}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "sub_id"
    return out


# ============================================================
# BINNING
# ============================================================

def binned(x, y, n_bins=6, mask=None):
    """Quantile-bin x and average y within each bin."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if mask is not None:
        x, y = x[mask], y[mask]
    if len(x) < n_bins * 2:
        return np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    q = np.percentile(x, np.linspace(0, 100, n_bins + 1))
    q[0] -= 1e-9
    q[-1] += 1e-9
    idx = np.clip(np.digitize(x, q) - 1, 0, n_bins - 1)
    ctr = np.array([x[idx == b].mean() if (idx == b).any() else np.nan
                    for b in range(n_bins)])
    val = np.array([y[idx == b].mean() if (idx == b).any() else np.nan
                    for b in range(n_bins)])
    return ctr, val


def per_subject_binned(trials, x_var, y_var, n_bins=6, mask_col=None,
                       mask_val=None):
    """Bin within each subject, then average across subjects."""
    centres, values = [], []
    for _, g in trials.groupby("sub_id"):
        m = None if mask_col is None else (g[mask_col].to_numpy() == mask_val)
        if m is not None and m.sum() < n_bins * 2:
            continue
        c, v = binned(g[x_var].to_numpy(float), g[y_var].to_numpy(float),
                      n_bins, m)
        if np.all(np.isnan(v)):
            continue
        centres.append(c)
        values.append(v)
    C = np.nanmean(np.array(centres, float), axis=0)
    V = np.array(values, float)
    return C, np.nanmean(V, axis=0), sem(V), V.shape[0]


# ============================================================
# MODEL PREDICTIONS
# ============================================================

def load_sim(Dall, verbose=True):
    """
    Per analysed participant: the observed and every model's predicted confidence on
    each trial (results/experimentN/predictions.csv.gz), with the trial values:
    {sub: {emp_conf, chose_best, best_val, top2_gap, item_vals, mod_conf: {model: array}}}.
    """
    from valconf import results
    out = {}
    for e, d in Dall.items():
        pred = results.read(e, "predictions")
        out[e] = {}
        for s in d["subjects"]:
            p = prepare(d, s)
            rows = pred[pred.subject == s]
            if not np.array_equal(rows.trial.to_numpy(), p["trials"]["trial"].to_numpy()):
                raise ValueError(f"{e} {s}: predictions do not match the trials in data/")
            vals = p["mean_lookup"][p["trial_items"]]
            srt = np.sort(vals, axis=1)[:, ::-1]
            best_pos = vals.argmax(axis=1)
            out[e][s] = {"emp_conf": p["trial_conf"] + 1,
                         "chose_best": (p["trial_chosen_pos"] == best_pos).astype(float),
                         "best_val": vals[np.arange(len(vals)), best_pos],
                         "top2_gap": srt[:, 0] - srt[:, 1],
                         "item_vals": vals,
                         "mod_conf": {m: rows[m].to_numpy(float) for m in MODEL_ORDER}}
        if verbose:
            print(f"{d['label']}: model predictions for {len(out[e])} participants")
    return out


def sim_curves(d, sim, x_key, split=None, n_bins=6, models=None):
    """
    Per-subject binned data and model curves, and their group mean and SEM.

    split None = all trials, 1 = choice matched the ratings, 0 = it did not.
    Bins are computed within each subject on the trials shown, so correct and
    error curves get their own bin edges, as in the behavioural figures.

    Returns (centres, {name: (mean, sem)}, n_subjects, {name: subjects x bins}).
    """
    subs = [s for s in d["subjects"] if s in sim]
    avail = next(iter(sim.values()))["mod_conf"]
    models = models or [m for m in MODEL_ORDER if m in avail]
    raw = {"data": []}
    raw.update({m: [] for m in models})
    centres = []
    for s in subs:
        r = sim[s]
        x = np.asarray(r[x_key], float)
        keep = (np.ones(len(x), bool) if split is None
                else np.asarray(r["chose_best"]) == split)
        if keep.sum() < n_bins * 2:
            continue
        c, v = binned(x, np.asarray(r["emp_conf"], float), n_bins, keep)
        if np.all(np.isnan(v)):
            continue
        centres.append(c)
        raw["data"].append(v)
        for m in models:
            raw[m].append(binned(x, np.asarray(r["mod_conf"][m], float),
                                 n_bins, keep)[1])
    raw = {k: np.array(v, float) for k, v in raw.items()}
    ctr = np.nanmean(np.array(centres, float), axis=0)
    curves = {k: (np.nanmean(v, axis=0), sem(v))
              for k, v in raw.items() if v.size}
    return ctr, curves, raw["data"].shape[0], raw
