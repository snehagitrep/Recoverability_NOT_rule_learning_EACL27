"""Regenerate the paper's results tables and figures from ``results/*.csv`` and check them against reported values."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recoverability.cli import parse_args
from recoverability.config import REPO_ROOT, results_dir

MODEL_ORDER = ["xlsr300m", "mms300m", "w2v2large", "hubert_large"]
MODEL_COLORS = {"xlsr300m": "#1f77b4", "mms300m": "#ff7f0e", "w2v2large": "#2ca02c", "hubert_large": "#9467bd"}
MODEL_MARKERS = {"xlsr300m": "o", "mms300m": "s", "w2v2large": "^", "hubert_large": "D"}
MODEL_LINESTYLES = {"xlsr300m": "-", "mms300m": "-", "w2v2large": "--", "hubert_large": "--"}
LANGUAGES = {"assamese": "Assamese", "bengali": "Bengali", "english": "English"}
SYSTEMS = {"indic_parler": "Indic Parler-TTS", "mms": "MMS-TTS"}
BASELINE_LABELS = {"majority": "Majority", "stratified_random": "Stratified random", "f1_only": "F1 only",
                   "mfcc_39": "MFCC-39", "mfcc_39_speaker_normalized": "MFCC-39 (speaker-normalised)"}


def pct(value) -> str:
    """Proportion as a one-decimal percentage, or an en dash when missing."""
    return "–" if value is None or pd.isna(value) else f"{100 * float(value):.1f}"


def with_ci(value, low, high) -> str:
    """``value [low, high]`` in percent."""
    return f"{pct(value)} [{pct(low)}, {pct(high)}]" if not pd.isna(value) else "–"


def write_table(frame: pd.DataFrame, directory: Path, name: str) -> None:
    """Write a table as CSV and as a booktabs LaTeX tabular."""
    frame.to_csv(directory / f"{name}.csv", index=False)
    escape = lambda text: str(text).replace("_", r"\_").replace("%", r"\%")
    lines = [rf"\begin{{tabular}}{{{'l' * len(frame.columns)}}}", r"\toprule",
             " & ".join(escape(c) for c in frame.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(escape(v) for v in row) + r" \\" for row in frame.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (directory / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_exp1(results: Path, labels: dict) -> pd.DataFrame:
    """Vowel-ATR probes and baselines with word-harmony composition and the direct word probe."""
    vowel = pd.read_csv(results / "baselines_vowel_atr.csv").set_index("feature_model")
    composition = pd.read_csv(results / "baselines_word_composition.csv")
    composition = composition[composition.subset == "full"].set_index(["feature_model", "method"])
    peaks = pd.read_csv(results / "exp1_peak_layers.csv")
    word_peaks = peaks[peaks.task == "word_harmony"].set_index("model")
    rows = []
    for key in list(BASELINE_LABELS) + MODEL_ORDER:
        v = vowel.loc[key]
        hard = composition.loc[(key, "hard")] if (key, "hard") in composition.index else None
        prob = composition.loc[(key, "probabilistic")] if (key, "probabilistic") in composition.index else None
        direct = word_peaks.loc[key] if key in word_peaks.index else None
        rows.append({
            "Representation": BASELINE_LABELS.get(key, labels.get(key, key)),
            "Vowel layer": "–" if pd.isna(v.layer) else int(v.layer),
            "Vowel ATR acc. [95% CI]": with_ci(v.accuracy, v.accuracy_ci_low, v.accuracy_ci_high),
            "Vowel ATR bal. acc.": pct(v.balanced_accuracy),
            "Composed harmony, hard": pct(hard.accuracy) if hard is not None else "–",
            "Composed harmony, prob. [95% CI]": with_ci(prob.accuracy, prob.accuracy_ci_low, prob.accuracy_ci_high)
            if prob is not None else "–",
            "Word layer": int(direct.peak_layer) if direct is not None else "–",
            "Direct word probe [95% CI]": with_ci(direct.pooled_accuracy, direct.accuracy_ci_low, direct.accuracy_ci_high)
            if direct is not None else "–",
        })
    return pd.DataFrame(rows)


def table_permutation(results: Path, labels: dict) -> pd.DataFrame:
    """True versus within-lexeme-permuted vowel-ATR accuracy."""
    frame = pd.read_csv(results / "exp1_permutation_control.csv")
    return pd.DataFrame([{
        "Model": labels[r.model], "Layer": r.layer, "True labels": pct(r.true_pooled_accuracy),
        "Permuted labels (mean ± SD)": f"{pct(r.permuted_pooled_accuracy_mean)} ± {pct(r.permuted_pooled_accuracy_sd)}",
        "Permutations": r.n_permutations,
    } for r in frame.itertuples(index=False)])


def table_exp2(results: Path, labels: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre- versus post-encoding masking with paired differences, and the symbolic control."""
    pooled = lambda name: (lambda f: f[f["aggregate"] == "pooled_oof"].set_index("model"))(pd.read_csv(results / name))
    pre, post = pooled("exp2_preencoding.csv"), pooled("exp2_postencoding.csv")
    diff = pd.read_csv(results / "exp2_pre_vs_post.csv").query("metric == 'accuracy'").set_index("model")
    symbolic_diff = pd.read_csv(results / "exp2_symbolic_vs_masked.csv").query("metric == 'accuracy'").set_index("model")
    rows = []
    for model in MODEL_ORDER:
        rows.append({
            "Model": labels[model], "Layer": int(pre.loc[model, "layer"]),
            "Pre-encoding acc. [95% CI]": with_ci(pre.loc[model, "accuracy"], pre.loc[model, "accuracy_ci_low"],
                                                  pre.loc[model, "accuracy_ci_high"]),
            "Pre-encoding bal. acc.": pct(pre.loc[model, "balanced_accuracy"]),
            "Post-encoding acc. [95% CI]": with_ci(post.loc[model, "accuracy"], post.loc[model, "accuracy_ci_low"],
                                                   post.loc[model, "accuracy_ci_high"]),
            "Pre − post [95% CI]": with_ci(diff.loc[model, "effect_b_minus_a"], diff.loc[model, "ci_low"], diff.loc[model, "ci_high"]),
            "Pre − symbolic [95% CI]": with_ci(symbolic_diff.loc[model, "effect_b_minus_a"], symbolic_diff.loc[model, "ci_low"],
                                               symbolic_diff.loc[model, "ci_high"]),
        })
    symbolic = pd.read_csv(results / "exp2_symbolic.csv")
    s = symbolic[symbolic["aggregate"] == "pooled_oof"].iloc[0]
    symbolic_table = pd.DataFrame([{"Control": "Target-free symbolic context", "N": int(s.N),
                                    "Acc. [95% CI]": with_ci(s.accuracy, s.accuracy_ci_low, s.accuracy_ci_high),
                                    "Bal. acc.": pct(s.balanced_accuracy)}])
    return pd.DataFrame(rows), symbolic_table


def table_directionality(results: Path, labels: dict) -> pd.DataFrame:
    """Left- versus right-context accessibility after pre-encoding masking."""
    frame = pd.read_csv(results / "exp2_directionality.csv").query("metric == 'accuracy'").set_index("model")
    return pd.DataFrame([{
        "Model": labels[m], "Layer": int(frame.loc[m, "layer"]), "N": int(frame.loc[m, "N"]),
        "Left-context acc.": pct(frame.loc[m, "left_accuracy"]), "Right-context acc.": pct(frame.loc[m, "right_accuracy"]),
        "Right − left [95% CI]": with_ci(frame.loc[m, "effect_b_minus_a"], frame.loc[m, "ci_low"], frame.loc[m, "ci_high"]),
        "Left bal. acc.": pct(frame.loc[m, "left_balanced_accuracy"]),
        "Right bal. acc.": pct(frame.loc[m, "right_balanced_accuracy"]),
    } for m in MODEL_ORDER])


def table_distance(results: Path, labels: dict) -> pd.DataFrame:
    """Right-context accessibility by distance to the annotated trigger."""
    frame = pd.read_csv(results / "exp2_distance.csv")
    names = {"distance_1": "1", "distance_2": "2", "distance_3_plus": "3+"}
    return pd.DataFrame([{
        "Model": labels[r.model], "Layer": r.layer, "Distance": names[r.distance_bin], "N": r.N, "Lexemes": r.N_groups,
        "Acc. [95% CI]": with_ci(r.accuracy, r.accuracy_ci_low, r.accuracy_ci_high), "Bal. acc.": pct(r.balanced_accuracy),
    } for r in frame.itertuples(index=False)])


def table_exp3(results: Path, labels: dict) -> pd.DataFrame:
    """Within-TTS and human-to-TTS vowel-ATR accuracy, S3M and MFCC."""
    within = pd.read_csv(results / "exp3_within_tts.csv").set_index(["tts_system", "language", "model"])
    transfer = pd.concat([pd.read_csv(results / "exp3_transfer_s3m.csv"), pd.read_csv(results / "exp3_transfer_mfcc.csv")])
    transfer = transfer.set_index(["tts_system", "language", "model"])
    rows = []
    for system in SYSTEMS:
        for language in LANGUAGES:
            for model in MODEL_ORDER + ["mfcc39"]:
                t = transfer.loc[(system, language, model)]
                w = within.loc[(system, language, model)] if (system, language, model) in within.index else None
                rows.append({"System": SYSTEMS[system], "Language": LANGUAGES[language],
                             "Representation": labels.get(model, "MFCC-39"),
                             "Layer": "–" if pd.isna(t.layer) else int(t.layer), "N vowels": int(t.N),
                             "Within-TTS acc. [95% CI]": with_ci(w.accuracy, w.accuracy_ci_low, w.accuracy_ci_high)
                             if w is not None else "–",
                             "Human→TTS acc. [95% CI]": with_ci(t.accuracy, t.accuracy_ci_low, t.accuracy_ci_high),
                             "Human→TTS bal. acc.": pct(t.balanced_accuracy)})
    return pd.DataFrame(rows)


def table_blocker(results: Path, labels: dict) -> pd.DataFrame:
    """Matched /ɑ/ blocker pairs: unblocked versus blocked target accuracy."""
    frame = pd.read_csv(results / "exp3_blocker.csv").set_index(["tts_system", "language", "model"])
    rows = []
    for system in SYSTEMS:
        for language in LANGUAGES:
            for model in MODEL_ORDER:
                r = frame.loc[(system, language, model)]
                rows.append({"System": SYSTEMS[system], "Language": LANGUAGES[language], "Model": labels[model],
                             "Layer": int(r.layer), "Pairs": int(r.N_pairs), "Unblocked acc.": pct(r.unblocked_accuracy),
                             "Blocked acc.": pct(r.blocked_accuracy),
                             "Blocked − unblocked [95% CI]": with_ci(r.blocked_minus_unblocked_accuracy, r.accuracy_ci_low,
                                                                     r.accuracy_ci_high),
                             "Δ p(correct) [95% CI]": with_ci(r.blocked_minus_unblocked_correct_probability,
                                                              r.probability_ci_low, r.probability_ci_high)})
    return pd.DataFrame(rows)


def figure_layerwise(results: Path, labels: dict, out: Path) -> None:
    """Layerwise fold-mean accuracy (± fold SD) for vowel ATR and word harmony, with reference lines."""
    vowel_baselines = pd.read_csv(results / "baselines_vowel_atr.csv").set_index("feature_model").accuracy
    word = pd.read_csv(results / "exp1_layerwise_word_harmony.csv")
    pooled_word = word[word["aggregate"] == "pooled_oof"].iloc[0]
    reference = {
        "vowel_atr": {"F1 acoustic": vowel_baselines["f1_only"], "Majority": vowel_baselines["majority"],
                      "Random": vowel_baselines["stratified_random"]},
        "word_harmony": {"Majority": max(pooled_word.class_0_count, pooled_word.class_1_count) / pooled_word.N,
                         "Random": 0.5},
    }
    line_styles = {"F1 acoustic": ("#E1932C", ":"), "Majority": ("#000000", "-."), "Random": ("#B3B3B3", "--")}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                         "lines.markersize": 3})
    fig, axes = plt.subplots(2, 1, figsize=(3.55, 5.9), sharex=True)
    for ax, task, ylim, panel in ((axes[0], "vowel_atr", (0.45, 0.92), "(a)"), (axes[1], "word_harmony", (0.45, 0.85), "(b)")):
        frame = pd.read_csv(results / f"exp1_layerwise_{task}.csv")
        frame = frame[frame["aggregate"] == "fold_mean"]
        for model in MODEL_ORDER:
            m = frame[frame.model == model].sort_values("layer")
            ax.plot(m.layer, m.accuracy, color=MODEL_COLORS[model], linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model], markevery=4, label=labels[model], zorder=3)
            ax.fill_between(m.layer, m.accuracy - m.accuracy_fold_sd, m.accuracy + m.accuracy_fold_sd, alpha=0.06,
                            color=MODEL_COLORS[model], zorder=1)
        for name, value in reference[task].items():
            color, style = line_styles[name]
            ax.axhline(value, color=color, linestyle=style, linewidth=0.85, zorder=2)
            ax.text(1.01, value, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.5,
                    color=color, clip_on=False, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.15))
        ax.set_xlim(-0.3, 24.3)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#CFCFCF", alpha=0.9)
        ax.tick_params(axis="both", labelsize=7, width=0.5, length=3, pad=1)
        ax.text(0.5, -0.10, panel, transform=ax.transAxes, fontsize=9, va="top", ha="center")
    fig.supylabel("Accuracy", fontsize=12, x=0.02)
    fig.supxlabel("Transformer Layer", fontsize=12, x=0.59, y=0.015)
    axes[0].tick_params(labelbottom=False)
    handles = [Line2D([0], [0], color=MODEL_COLORS[m], linestyle=MODEL_LINESTYLES[m], marker=MODEL_MARKERS[m],
                      markersize=4, label=labels[m]) for m in MODEL_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99),
               columnspacing=1.4, handletextpad=0.6)
    fig.subplots_adjust(left=0.22, right=0.96, top=0.88, bottom=0.11, hspace=0.18)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"fig1_layerwise_trajectory.{extension}", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


def figure_directionality(results: Path, out: Path) -> None:
    """Right-minus-left accuracy with lexeme-clustered 95% CIs."""
    frame = pd.read_csv(results / "exp2_directionality.csv").query("metric == 'accuracy'").set_index("model")
    names = {"xlsr300m": "XLS-R-300m", "mms300m": "MMS-300m", "w2v2large": "wav2vec2", "hubert_large": "HuBERT"}
    estimate = 100 * frame.loc[MODEL_ORDER, "effect_b_minus_a"].to_numpy()
    low = 100 * frame.loc[MODEL_ORDER, "ci_low"].to_numpy()
    high = 100 * frame.loc[MODEL_ORDER, "ci_high"].to_numpy()
    y = np.arange(len(MODEL_ORDER))[::-1]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                         "ytick.major.width": 0.7})
    fig, ax = plt.subplots(figsize=(3.35, 1.9), constrained_layout=True)
    ax.axvline(0, linestyle="--", linewidth=0.9, zorder=1)
    ax.errorbar(estimate, y, xerr=[estimate - low, high - estimate], fmt="none", ecolor="C0", elinewidth=1.0, capsize=2,
                capthick=0.7, zorder=2)
    ax.scatter(estimate, y, color="C0", s=28, zorder=3)
    ax.set_yticks(y, [names[m] for m in MODEL_ORDER])
    ax.set_ylim(-0.95, 3.35)
    ax.set_xlim(-22, 8)
    ax.set_xticks(np.arange(-20, 6, 5))
    ax.set_xlabel("Directional bias (percentage points)")
    ax.text(0.97, 0.045, "Expected regressive\nadvantage →", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.7, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3)
    fig.savefig(out / "fig2_exp2_directionality.pdf")
    fig.savefig(out / "fig2_exp2_directionality.png", dpi=600)
    plt.close(fig)


def figure_exp3(results: Path, out: Path) -> None:
    """Paired dots: human-to-TTS transfer (open) versus within-TTS (filled) accuracy with 95% CIs."""
    names = {"xlsr300m": "XLS-R-300m", "mms300m": "MMS-300m", "w2v2large": "wav2vec2-large", "hubert_large": "HuBERT-large"}
    frames = {"human_to_tts": pd.read_csv(results / "exp3_transfer_s3m.csv"), "within_tts": pd.read_csv(results / "exp3_within_tts.csv")}
    data = {mode: f.set_index(["tts_system", "language", "model"]) for mode, f in frames.items()}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 18, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 13, "figure.dpi": 300, "savefig.dpi": 300,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.75), sharex=True, sharey=True)
    y_positions = np.arange(len(MODEL_ORDER))[::-1]
    axes[0, 0].set_ylim(y_positions[-1] - 0.22, y_positions[0] + 0.22)
    for row, system in enumerate(SYSTEMS):
        for col, language in enumerate(LANGUAGES):
            ax = axes[row, col]
            for y, model in zip(y_positions, MODEL_ORDER):
                points = {mode: data[mode].loc[(system, language, model)] for mode in data}
                value = {mode: 100 * points[mode].accuracy for mode in data}
                error = {mode: np.array([[max(0.0, value[mode] - 100 * points[mode].accuracy_ci_low)],
                                         [max(0.0, 100 * points[mode].accuracy_ci_high - value[mode])]]) for mode in data}
                color, marker = MODEL_COLORS[model], MODEL_MARKERS[model]
                ax.plot([value["human_to_tts"], value["within_tts"]], [y, y], color=color, linewidth=1.5, alpha=0.72, zorder=1)
                ax.errorbar(value["human_to_tts"], y, xerr=error["human_to_tts"], fmt=marker, markersize=5.2,
                            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.2, ecolor=color,
                            elinewidth=0.9, capsize=2.0, zorder=3)
                ax.errorbar(value["within_tts"], y, xerr=error["within_tts"], fmt=marker, markersize=5.2,
                            markerfacecolor=color, markeredgecolor=color, markeredgewidth=1.0, ecolor=color,
                            elinewidth=0.9, capsize=2.0, zorder=3)
            if row == 0:
                ax.set_title(LANGUAGES[language], pad=11)
            ax.set_xlim(30, 100)
            ax.set_xticks([30, 50, 70, 90])
            ax.grid(axis="x", linewidth=0.55, alpha=0.28)
            ax.set_axisbelow(True)
            ax.set_yticks(y_positions)
            if col == 0:
                ax.set_yticklabels([names[m] for m in MODEL_ORDER])
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row == 1 and col == 1:
                ax.set_xlabel("Accuracy (%)")
    for y_text, system in ((0.69, "indic_parler"), (0.24, "mms")):
        fig.text(0.016, y_text, SYSTEMS[system], rotation=90, va="center", ha="center", fontsize=16.0, fontweight="bold")
    handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=6, markerfacecolor="white",
                      markeredgecolor="black", markeredgewidth=1.1, label=r"Human$\rightarrow$TTS"),
               Line2D([0], [0], marker="o", linestyle="none", markersize=6, markerfacecolor="black",
                      markeredgecolor="black", label="Within TTS")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.005), ncol=2, frameon=False,
               handletextpad=0.5, columnspacing=1.5)
    fig.subplots_adjust(left=0.27, right=0.995, bottom=0.13, top=0.82, wspace=0.15, hspace=0.28)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"fig3_exp3_paired_dot.{extension}", bbox_inches="tight")
    plt.close(fig)


def check_paper_values(results: Path, expected: dict) -> pd.DataFrame:
    """Compare regenerated values (rounded to 0.1 percentage points) with the values reported in the paper."""
    rows = []

    def add(quantity, reported, regenerated):
        rounded = round(100 * float(regenerated), 1)
        rows.append({"quantity": quantity, "paper": reported, "regenerated": rounded, "match": abs(rounded - reported) < 0.05})

    peaks = pd.read_csv(results / "exp1_peak_layers.csv").query("task == 'vowel_atr'").set_index("model")
    for model, value in expected["vowel_atr_peak_accuracy"].items():
        add(f"Exp1 vowel ATR {model}", value, peaks.loc[model, "pooled_accuracy"])
    pre = pd.read_csv(results / "exp2_preencoding.csv")
    pre = pre[pre["aggregate"] == "pooled_oof"].set_index("model")
    for model, value in expected["preencoding_accuracy"].items():
        add(f"Exp2 pre-encoding {model}", value, pre.loc[model, "accuracy"])
    direction = pd.read_csv(results / "exp2_directionality.csv").query("metric == 'accuracy'").set_index("model")
    for model, (point, low, high) in expected["directional_bias_right_minus_left"].items():
        for name, reported, column in (("estimate", point, "effect_b_minus_a"), ("ci_low", low, "ci_low"), ("ci_high", high, "ci_high")):
            add(f"Exp2 directional bias {name} {model}", reported, direction.loc[model, column])
    within = pd.read_csv(results / "exp3_within_tts.csv").set_index(["tts_system", "language", "model"])
    transfer = pd.read_csv(results / "exp3_transfer_s3m.csv").set_index(["tts_system", "language", "model"])
    for system, languages in expected["exp3_accuracy"].items():
        for language, modes in languages.items():
            for mode, models in modes.items():
                source = within if mode == "within_tts" else transfer
                for model, value in models.items():
                    add(f"Exp3 {mode} {system} {language} {model}", value, source.loc[(system, language, model), "accuracy"])
    return pd.DataFrame(rows)


def main() -> int:
    """Write every table to ``results/tables`` and every figure to ``results/figures``."""
    _, config = parse_args(__doc__)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    results = results_dir(config)
    tables, figures = results_dir(config, "tables"), results_dir(config, "figures")
    labels = config["model_labels"]
    write_table(table_exp1(results, labels), tables, "table_exp1_probes_and_baselines")
    write_table(table_permutation(results, labels), tables, "table_exp1_permutation_control")
    masking, symbolic = table_exp2(results, labels)
    write_table(masking, tables, "table_exp2_masking")
    write_table(symbolic, tables, "table_exp2_symbolic_control")
    write_table(table_directionality(results, labels), tables, "table_exp2_directionality")
    write_table(table_distance(results, labels), tables, "table_exp2_distance")
    write_table(table_exp3(results, labels), tables, "table_exp3_within_and_transfer")
    write_table(table_blocker(results, labels), tables, "table_exp3_blocker")
    counts = pd.read_csv(results / "exp3_tts_realization_counts.csv")
    write_table(counts[["tts_system", "language", "items_requested", "retained", "excluded", "vowels_retained"]],
                tables, "table_exp3_tts_coverage")
    figure_layerwise(results, labels, figures)
    figure_directionality(results, figures)
    figure_exp3(results, figures)
    expected = yaml.safe_load((REPO_ROOT / "configs" / "paper_values.yaml").read_text(encoding="utf-8"))
    check = check_paper_values(results, expected)
    check.to_csv(tables / "paper_value_check.csv", index=False)
    mismatches = check[~check.match]
    logging.info("Paper value check: %d/%d match", len(check) - len(mismatches), len(check))
    for row in mismatches.itertuples(index=False):
        logging.warning("MISMATCH %s: paper %.1f, regenerated %.1f", row.quantity, row.paper, row.regenerated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
