"""Regenerate publication figure examples from the reviewed aggregate ledgers."""

import json
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from experiments.checkpoint_consistency import analyze


@dataclass(frozen=True)
class Config:
    """Own figure inputs and display settings; training configuration is unaffected."""

    output: Path = Path(__file__).resolve().parent
    inputs: tuple[str, ...] = (
        "checkpoint_consistency_input.json",
        "metadata_checkpoint_consistency_input.json",
    )
    names: tuple[str, ...] = ("COD-only", "COD+age+sex")
    colors: tuple[str, ...] = ("#0072B2", "#D55E00")
    markers: tuple[str, ...] = ("o", "s")
    metrics: tuple[str, ...] = (
        "pub_v1_source_mean_macro_f1_ref",
        "macro_f1",
        "micro_f1",
    )
    titles: tuple[str, ...] = (
        "Equal-source macro F1 (ref.)",
        "Pooled macro F1",
        "Micro F1",
    )
    dpi: int = 180
    bootstrap_input: str = "paired_bootstrap.json"
    bootstrap_sensitivity_input: str = "paired_bootstrap_multinomial.json"
    coverage_input: str = "label_coverage.json"
    source_pilot_input: str = "source_transfer_pilot_results.json"
    uncertainty_input: str = "holdout_uncertainty.json"
    correctness_input: str = "holdout_correctness.json"
    review_f1_input: str = "holdout_review_f1.json"
    presentation_run_id: str = "cod-p20/floor-0_synthetic-0.3_pretrain-48"
    presentation_metrics: tuple[str, ...] = ("micro_f1", "block_micro_f1", "exact_match")
    presentation_titles: tuple[str, ...] = ("Micro F1 (full codes)", "Block micro F1 (A00)", "Exact match")
    interaction_patience: int = 20
    interaction_metrics: tuple[str, ...] = ("chapter_macro_f1", "block_macro_f1", "macro_f1", "block_micro_f1", "micro_f1")
    interaction_titles: tuple[str, ...] = (
        "Chapter (A)", "Block (A00)", "Full code", "Block (A00)", "Full code"
    )
    title_fontsize: int = 15
    note_fontsize: int = 9
    legend_fontsize: int = 10


def load(
    config: Config,
) -> tuple[list[list[dict[str, Any]]], list[tuple[float, ...]], np.ndarray]:
    """Validate both ledgers and align scores by recipe, never by file order."""
    campaigns = []
    for filename in config.inputs:
        data = json.loads((config.output.parent / filename).read_text())
        analyze(data)
        campaigns.append({run["cell"]: run for run in data["runs"]})
    cells = sorted(campaigns[0])
    if len(cells) != 8 or set(cells) != set(campaigns[1]):
        raise ValueError("Expected the same eight recipes in both ledgers")
    runs = [[campaign[cell] for cell in cells] for campaign in campaigns]
    recipes = [
        tuple(
            map(
                float,
                re.fullmatch(
                    r"floor-(\d+)_synthetic-([\d.]+)_pretrain-(\d+)", cell
                ).groups(),
            )
        )
        for cell in cells
    ]
    scores = (
        np.array(
            [
                [
                    [
                        run["selected_metrics"][
                            key if key.startswith("pub_v1_") else f"pub_v1_{key}"
                        ]
                        for key in config.metrics
                    ]
                    for run in campaign
                ]
                for campaign in runs
            ]
        )
        * 100
    )
    if not np.isfinite(scores).all():
        raise ValueError("Selected scores must be finite")
    return runs, recipes, scores


def panels(rows: int, config: Config) -> tuple[plt.Figure, np.ndarray]:
    """Create the configured metric columns with consistent styling."""
    columns = len(config.titles)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, (2.6 if rows == 1 else 2) + 3.7 * rows), squeeze=False
    )
    fig.subplots_adjust(
        left=0.19,
        right=0.98,
        bottom=0.2 if rows == 1 else 0.12,
        top=0.82 if rows == 1 else 0.89,
        wspace=0.32,
        hspace=0.4,
    )
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#E3E6E8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for ax, title in zip(axes[0], config.titles, strict=True):
        ax.set_title(title, fontsize=11, pad=12)
    return fig, axes


def rows(ax: plt.Axes, labels: list[str]) -> None:
    """Keep recipe labels and ordering consistent across plots."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def save(
    fig: plt.Figure,
    name: str,
    title: str,
    note: str,
    config: Config,
    legend: bool = True,
) -> None:
    """Save compact captions with PNG previews and editable SVG copies."""
    fig.suptitle(title, x=0.02, ha="left", fontsize=config.title_fontsize, y=0.98)
    fig.text(0.02, 0.02, note, fontsize=config.note_fontsize)
    if legend:
        handles = [
            Line2D([], [], color=color, marker=marker, ls="", label=label)
            for color, marker, label in zip(
                config.colors, config.markers, config.names, strict=True
            )
        ]
        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.97),
            ncol=2,
            frameon=False,
            fontsize=config.legend_fontsize,
        )
    for extension in ("png", "svg"):
        path = config.output / f"{name}.{extension}"
        fig.savefig(
            path,
            dpi=config.dpi,
            facecolor="white",
            metadata={"Date": None} if extension == "svg" else None,
        )
        if extension == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(fig)


def evidence(config: Config, *, sensitivity: bool = False) -> dict[str, Any]:
    """Read aggregate HPC bootstrap results without accessing private predictions."""
    filename = (
        config.bootstrap_sensitivity_input if sensitivity else config.bootstrap_input
    )
    report = json.loads((config.output.parent / filename).read_text())
    if (
        report["bootstrap"]["weighting"]
        != ("multinomial" if sensitivity else "bayesian")
        or len(report["runs"]) != 32
    ):
        raise ValueError(
            "Expected the complete paired Phase 1 analysis with the requested weighting."
        )
    return {
        "runs": {run["id"]: run for run in report["runs"]},
        "pairs": {
            (pair["first"], pair["second"]): pair["metrics"]
            for pair in report["comparisons"]
        },
        "replicates": report["bootstrap"]["replicates"],
    }


def run_id(campaign: int, patience: int, recipe: tuple[float, ...]) -> str:
    """Resolve a plotted recipe to its audited run identity."""
    floor, synthesis, pretrain = recipe
    return (
        f"{'cod' if campaign == 0 else 'metadata'}-p{patience}/"
        f"floor-{floor:g}_synthetic-{synthesis:g}_pretrain-{pretrain:g}"
    )


def metric_key(key: str) -> str:
    """Map existing figure metric names to the bootstrap ledger."""
    return key.removeprefix("pub_v1_")


def paired_interval(
    data: dict[str, Any], first: str, second: str, key: str
) -> tuple[float, float, float]:
    """Return an oriented paired estimate and interval in percentage points."""
    reverse = (first, second) not in data["pairs"]
    result = data["pairs"][(second, first) if reverse else (first, second)][
        metric_key(key)
    ]
    point = result["estimate"] * 100
    low, high = np.asarray(result["ci95"]) * 100
    return (-point, -high, -low) if reverse else (point, low, high)


def interval(
    ax: plt.Axes,
    values: tuple[float, float, float],
    y: float,
    campaign: int,
    config: Config,
) -> None:
    """Draw interval endpoints separately so a skewed interval need not contain its point estimate."""
    point, low, high = values
    color = config.colors[campaign]
    ax.hlines(y, low, high, color=color, lw=1.4)
    ax.vlines([low, high], y - 0.045, y + 0.045, color=color, lw=1)
    ax.scatter(point, y, color=color, marker=config.markers[campaign], s=30, zorder=3)


def ordinary_interval(
    ax: plt.Axes,
    values: tuple[float, float, float],
    y: float,
    campaign: int,
    config: Config,
) -> None:
    """Overlay ordinary multinomial confidence intervals as a visible method sensitivity."""
    _, low, high = values
    ax.hlines(
        y + 0.06,
        low,
        high,
        color=config.colors[campaign],
        lw=1,
        linestyles="dashed",
        alpha=0.8,
    )


def selected(
    scores: np.ndarray,
    labels: list[str],
    recipes: list[tuple[float, ...]],
    data: dict[str, Any],
    config: Config,
) -> None:
    """Connect matching input regimes at their selected checkpoints."""
    fig, axes = panels(1, config)
    for j, ax in enumerate(axes[0]):
        rows(ax, labels if j == 0 else [""] * len(labels))
        for i in range(len(labels)):
            ax.plot(scores[:, i, j], [i - 0.12, i + 0.12], color="#B8BEC2", lw=1)
        for c in range(2):
            for i, recipe in enumerate(recipes):
                result = data["runs"][run_id(c, 20, recipe)]["metrics"][
                    metric_key(config.metrics[j])
                ]
                interval(
                    ax,
                    (100 * result["estimate"], *(100 * np.asarray(result["ci95"]))),
                    i + (c - 0.5) * 0.24,
                    c,
                    config,
                )
        ax.margins(x=0.15)
        ax.set_xlabel("F1 (%)")
    axes[0, 0].set_ylabel("Floor / synthesis / pretraining epochs")
    save(
        fig,
        "selected",
        "Selected validation scores",
        "Patience 20 · selected validation · 95% Bayesian cluster-bootstrap score intervals\n"
        "Conditional on trained models; paired input differences are shown separately",
        config,
    )


def differences(
    recipes: list[tuple[float, ...]],
    data: dict[str, Any],
    sensitivity: dict[str, Any],
    config: Config,
    patience: int = 20,
) -> None:
    """Show conditional factor changes for both input regimes on shared difference axes."""
    fig, axes = panels(3, config)
    factors = [
        (0, 450, 0, "Floor: 450 → 0\nSynthesis / pretraining"),
        (1, 0.3, 0.6, "Synthesis: .30 → .60\nFloor / pretraining"),
        (2, 4, 48, "Pretraining: 4 → 48\nFloor / synthesis"),
    ]
    extent = np.zeros(3)
    for row, (factor, before, after, title) in enumerate(factors):
        pairs, labels = [], []
        for i, recipe in enumerate(recipes):
            if recipe[factor] == before:
                target = list(recipe)
                target[factor] = after
                pairs.append((i, recipes.index(tuple(target))))
                labels.append(
                    " / ".join(
                        f"{value:g}" for k, value in enumerate(recipe) if k != factor
                    )
                )
        for j, ax in enumerate(axes[row]):
            rows(ax, labels if j == 0 else [""] * len(labels))
            ax.axvline(0, color="#555555", lw=0.8)
            for c in range(2):
                for i, (a, b) in enumerate(pairs):
                    values = paired_interval(
                        data,
                        run_id(c, patience, recipes[b]),
                        run_id(c, patience, recipes[a]),
                        config.metrics[j],
                    )
                    extent[j] = max(extent[j], float(np.abs(values).max()))
                    interval(ax, values, i + (c - 0.5) * 0.22, c, config)
                    ordinary = paired_interval(
                        sensitivity,
                        run_id(c, patience, recipes[b]),
                        run_id(c, patience, recipes[a]),
                        config.metrics[j],
                    )
                    extent[j] = max(extent[j], float(np.abs(ordinary).max()))
                    ordinary_interval(ax, ordinary, i + (c - 0.5) * 0.22, c, config)
            ax.set_xlabel("Difference (percentage points)")
        axes[row, 0].set_ylabel(title)
    for j in range(3):
        for ax in axes[:, j]:
            ax.set_xlim(-extent[j] * 1.15, extent[j] * 1.15)
    save(
        fig,
        "differences" if patience == 20 else "differences_p10",
        f"Matched recipe differences · patience {patience}",
        "Paired 95% intervals: solid Bayesian; dashed ordinary bootstrap · positive favors the named change\n"
        "Exploratory validation comparisons; conditional on trained models, without multiplicity adjustment",
        config,
    )


def matched_inputs_and_patience(
    recipes: list[tuple[float, ...]],
    labels: list[str],
    data: dict[str, Any],
    sensitivity: dict[str, Any],
    config: Config,
) -> None:
    """Show paired age+sex and continuation differences with their own uncertainty."""
    fig, axes = panels(2, config)
    for row, patience in enumerate((10, 20)):
        for j, ax in enumerate(axes[row]):
            rows(ax, labels if j == 0 else [""] * len(labels))
            ax.axvline(0, color="#555555", lw=0.8)
            for i, recipe in enumerate(recipes):
                values = paired_interval(
                    data,
                    run_id(1, patience, recipe),
                    run_id(0, patience, recipe),
                    config.metrics[j],
                )
                interval(ax, values, i, 1, config)
                ordinary = paired_interval(
                    sensitivity,
                    run_id(1, patience, recipe),
                    run_id(0, patience, recipe),
                    config.metrics[j],
                )
                ordinary_interval(ax, ordinary, i, 1, config)
            ax.set_xlabel("Metadata − COD-only (percentage points)")
        axes[row, 0].set_ylabel(f"Patience {patience}\nFloor / synthesis / pretraining")
    save(
        fig,
        "metadata_differences",
        "Adding age and sex",
        "Paired 95% intervals: solid Bayesian; dashed ordinary bootstrap · selected validation · seed 777\n"
        "Age and sex tested together; intervals do not include training-seed variation",
        config,
        legend=False,
    )
    fig, axes = panels(1, config)
    for j, ax in enumerate(axes[0]):
        rows(ax, labels if j == 0 else [""] * len(labels))
        ax.axvline(0, color="#555555", lw=0.8)
        for c in range(2):
            for i, recipe in enumerate(recipes):
                values = paired_interval(
                    data,
                    run_id(c, 20, recipe),
                    run_id(c, 10, recipe),
                    config.metrics[j],
                )
                interval(ax, values, i + (c - 0.5) * 0.24, c, config)
                ordinary = paired_interval(
                    sensitivity,
                    run_id(c, 20, recipe),
                    run_id(c, 10, recipe),
                    config.metrics[j],
                )
                ordinary_interval(ax, ordinary, i + (c - 0.5) * 0.24, c, config)
        ax.set_xlabel("Patience 20 − 10 (percentage points)")
    axes[0, 0].set_ylabel("Floor / synthesis / pretraining")
    save(
        fig,
        "patience_differences",
        "Patience continuations",
        "Paired 95% intervals: solid Bayesian; dashed ordinary bootstrap · selected validation\n"
        "Inherited identical checkpoints have zero differences; continuations are not independent repeats",
        config,
    )


def coverage(config: Config) -> None:
    """Contrast distinct-label coverage with occurrence-weighted coverage of the frozen splits."""
    report = json.loads((config.output.parent / config.coverage_input).read_text())[
        "cod"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.27, top=0.77, wspace=0.52)
    for ax, split, title in zip(
        axes, ("val", "test"), ("Validation", "Test"), strict=True
    ):
        values = report["partitions"][split]["all"]
        numerator = [
            values["historically_seen_codes"],
            values["historically_seen_targets"],
        ]
        denominator = [values["distinct_codes"], values["targets"]]
        percentages = 100 * np.asarray(numerator) / denominator
        ax.barh([0, 1], percentages, color=config.colors[0], height=0.5)
        ax.barh(
            [0, 1],
            100 - percentages,
            left=percentages,
            color=config.colors[1],
            height=0.5,
        )
        for i, (num, den, percent) in enumerate(
            zip(numerator, denominator, percentages, strict=True)
        ):
            ax.text(
                1,
                i,
                f"{num:,} / {den:,}  ({percent:.3f}%)",
                va="center",
                color="white",
                fontsize=10,
            )
        ax.set_yticks([0, 1], ["Distinct labels", "Label occurrences"])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Present in original historical training (%)")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    save(
        fig,
        "label_coverage",
        "Unseen descriptions mostly contain known labels",
        "Checksum-verified original grouped-COD manifests · blue: seen in historical training; orange: absent\n"
        "All 35 historically unseen test labels occur in the recorded masterlist inventory; exposure is not accuracy",
        config,
        legend=False,
    )


def consistency(
    runs: list[list[dict[str, Any]]],
    scores: np.ndarray,
    labels: list[str],
    config: Config,
) -> None:
    """Plot actual checkpoint observations without presenting them as uncertainty intervals."""
    fig, axes = panels(2, config)
    for c, campaign in enumerate(runs):
        for j, key in enumerate(config.metrics):
            ax = axes[c, j]
            annotated = [
                label + (" *" if run["history_source"] == "inherited_parent" else "")
                for label, run in zip(labels, campaign, strict=True)
            ]
            rows(ax, annotated if j == 0 else [""] * len(labels))
            for i, run in enumerate(campaign):
                observations = {
                    point["epoch"]: point["metrics"][key] * 100 for point in run["rows"]
                }
                values = [
                    observations[epoch]
                    for epoch in range(run["best_epoch"] - 9, run["best_epoch"] + 1)
                ]
                ax.scatter(
                    values,
                    i + np.linspace(-0.12, 0.12, 10),
                    color="#8A9195",
                    s=12,
                    alpha=0.65,
                )
                ax.scatter(scores[c, i, j], i, color=config.colors[c], marker="D", s=30)
            ax.set_xlabel("F1 (%)")
        axes[c, 0].set_ylabel(config.names[c] + "\nFloor / synthesis / pretraining")
    for j in range(3):
        low = min(ax.get_xlim()[0] for ax in axes[:, j])
        high = max(ax.get_xlim()[1] for ax in axes[:, j])
        for ax in axes[:, j]:
            ax.set_xlim(low, high)
    save(
        fig,
        "consistency",
        "Checkpoint context",
        "Grey: B−9,…,B · diamond: selected score · * inherited parent window\n"
        "Patience 20 · correlated, selection-conditioned checkpoints; not seed replicates or confidence intervals",
        config,
        legend=False,
    )


def legacy(config: Config) -> None:
    """Render the earlier curves separately from the grouped-COD comparison."""
    text = (config.output.parent / "results.md").read_text()
    fig, axes = panels(1, config)
    fig.set_size_inches(12, 4.4)
    fig.subplots_adjust(left=0.08, bottom=0.24, top=0.76)
    specifications = [
        ("balance floor", "Balance floor"),
        ("synthesis", "Synthetic ratio"),
        ("pretraining dose", "Pretraining epochs"),
    ]
    for ax, (section, label) in zip(axes[0], specifications, strict=True):
        section_text = text.split(f"## Legacy: {section}\n", 1)[1].split("\n## ", 1)[0]
        values = []
        for line in section_text.splitlines():
            cells = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", line).strip("| ").split("|")
            if len(cells) == 6 and re.fullmatch(r"[\d.]+|Off", cells[0].strip()):
                values.append(
                    (
                        0 if cells[0].strip() == "Off" else float(cells[0]),
                        100 * float(cells[1]),
                    )
                )
        if len(values) != (6 if section == "pretraining dose" else 7):
            raise ValueError(f"Incomplete legacy table: {section}")
        ax.plot(*zip(*values), "o-", color=config.colors[0], lw=1, ms=4)
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylim(70, 76)
    axes[0, 0].set_ylabel("Pooled macro F1 (%)")
    save(
        fig,
        "legacy",
        "Legacy response curves",
        "Row split · COD+age+sex · seed 777 · floor/dose scores provisional\n"
        "Intervals unavailable: original paired predictions and frozen manifests were not retained",
        config,
        legend=False,
    )


def source_pilots(config: Config) -> None:
    """Show both completed holdout pairs and their paired metric differences."""
    report = json.loads((config.output.parent / config.source_pilot_input).read_text())
    runs = {run["id"]: run for run in report["runs"]}
    pairs = {pair["archive"]: pair for pair in report["pairs"]}
    archives = ("belgium", "copenhagen")
    expected = {f"{arm}/{archive}" for arm in ("plain", "selected") for archive in archives}
    if set(runs) != expected or set(pairs) != set(archives):
        raise ValueError("Expected all four completed Phase 2 pilot runs and both paired comparisons")
    if not all(run["completion_verified"] for run in runs.values()) or not all(
        pair["original_partitions_matched"] and pair["prediction_rows_and_links_matched"]
        for pair in pairs.values()
    ):
        raise ValueError("Phase 2 completion and original partition pairing must be verified")
    config = replace(
        config,
        names=("Plain", "Enhanced"),
        titles=("Reference-supported macro F1", "Micro F1", "Exact match", "Block micro F1"),
    )
    metrics = ("source_mean_macro_f1_ref", "micro_f1", "exact_match", "block_micro_f1")
    fig, axes = panels(2, config)
    fig.set_size_inches(15, 8)
    fig.subplots_adjust(left=0.12, bottom=0.15, top=0.76, hspace=0.65, wspace=0.30)
    enhanced = runs[f"selected/{archives[0]}"]["config"]
    recipe_keys = (
        "pretrain_num_train_epochs", "multicod_synthetic_ratio", "base_perturbation_rate", "balance_floor",
    )
    if any(
        any(run["config"][key] != enhanced[key] for key in recipe_keys)
        for run in runs.values() if run["arm"] == "selected"
    ):
        raise ValueError("Enhanced recipe descriptions require matching settings across both archives")
    if any(
        run["config"]["pretrain_enabled"] or run["config"]["multicod_synthetic_ratio"]
        or run["config"]["base_perturbation_rate"]
        for run in runs.values() if run["arm"] == "plain"
    ) or any(run["config"]["balance_floor"] or run["config"]["masterlist_inject_enabled"] for run in runs.values()):
        raise ValueError("Plain/enhanced descriptions require the verified pilot augmentation settings")
    fig.text(
        0.02, 0.905,
        "Plain: direct fine-tuning; task pretraining, synthetic multi-COD and base COD perturbation off.",
        fontsize=10, color=config.colors[0],
    )
    fig.text(
        0.02, 0.875,
        f"Enhanced: {enhanced['pretrain_num_train_epochs']:g} masterlist-pretraining epochs; "
        f"synthetic multi-COD ratio {enhanced['multicod_synthetic_ratio']:.2f}; "
        f"base COD perturbation rate {enhanced['base_perturbation_rate']:.2f}.",
        fontsize=10, color=config.colors[1],
    )
    fig.text(
        0.02, 0.845,
        "Both: FLAN-T5-base · COD-only · seed 777 · patience 20 · max 120 epochs · "
        "floor 0 (no upsampling) · no masterlist injection",
        fontsize=9,
    )
    block_title = HPacker(
        children=[TextArea("Block micro F1", textprops={"size": 11}), TextArea("(A00)", textprops={"size": 9})],
        align="baseline", pad=0, sep=4,
    )
    axes[0, -1].set_title("")
    axes[0, -1].add_artist(
        AnnotationBbox(block_title, (0.5, 1), xybox=(0, 12), xycoords="axes fraction",
                       boxcoords="offset points", box_alignment=(0.5, 0), frameon=False)
    )
    for column, metric in enumerate(metrics):
        score_axis, delta_axis = axes[:, column]
        rows(score_axis, [archive.title() for archive in archives])
        rows(delta_axis, [archive.title() for archive in archives])
        if column:
            score_axis.tick_params(labelleft=False)
            delta_axis.tick_params(labelleft=False)
        score_axis.set_xlabel("Full holdout score (%)")
        delta_axis.set_xlabel("Enhanced − plain (pp)")
        delta_axis.axvline(0, color="#777777", linewidth=0.8)
        score_metric = "chapter_block_micro_f1" if metric == "block_micro_f1" else metric
        for y, archive in enumerate(archives):
            values = [
                100 * runs[f"{arm}/{archive}"]["holdout_metrics"][f"pub_v1_{score_metric}"]
                for arm in ("plain", "selected")
            ]
            score_axis.plot(values, [y, y], color="#B9BEC2", linewidth=1.5)
            for index, value in enumerate(values):
                score_axis.plot(value, y, config.markers[index], color=config.colors[index], ms=6)
            pair = pairs[archive]
            for method, offset, style, color in (
                ("bayesian", -0.07, "-", config.colors[1]),
                ("multinomial", 0.07, "--", "#777777"),
            ):
                result = pair["methods"][method][metric]
                low, high = np.asarray(result["ci95"]) * 100
                delta_axis.plot([low, high], [y + offset, y + offset], style, color=color, lw=1.8)
            estimate = pair["methods"]["bayesian"][metric]["estimate"] * 100
            delta_axis.plot(estimate, y - 0.07, "s", color=config.colors[1], ms=5)
        score_axis.margins(x=0.2)
        delta_axis.margins(x=0.15)
    save(
        fig,
        "source_pilots",
        "Phase 2 pilots: full held-out archives",
        "COD-only · seed 777 · validation-selected checkpoints · 2 of 5 archive pairs complete\n"
        "Differences: solid 95% Bayesian intervals; dashed ordinary-bootstrap intervals · 10,000 paired group draws\n"
        "Conditional on these trained models and archives; no seed variance or validation-selection correction",
        config,
    )


def presentation_figures(config: Config) -> None:
    """Create concise validation and archive-holdout figures from existing aggregate evidence."""
    phase1 = evidence(config)["runs"][config.presentation_run_id]
    phase2 = json.loads((config.output.parent / config.source_pilot_input).read_text())
    runs = {run["id"]: run for run in phase2["runs"]}
    pairs = {pair["archive"]: pair for pair in phase2["pairs"]}
    archives = ("belgium", "copenhagen")
    if phase1["evidence"]["identity"]["scope"] != "selected/val":
        raise ValueError("The internal presentation figure requires selected validation evidence")
    if not all(run["completion_verified"] for run in runs.values()) or not all(
        pairs[archive]["original_partitions_matched"] and pairs[archive]["prediction_rows_and_links_matched"]
        for archive in archives
    ):
        raise ValueError("Presentation holdouts require verified completed and paired artifacts")
    enhanced = runs["selected/belgium"]["config"]
    if (
        phase1["recipe"]["pretraining"] != enhanced["pretrain_num_train_epochs"]
        or phase1["recipe"]["synthesis"] != enhanced["multicod_synthetic_ratio"]
        or phase1["recipe"]["floor"] != enhanced["balance_floor"]
    ):
        raise ValueError("The validation illustration must use the pilot recipe")
    display = replace(
        config, names=("Plain", "Enhanced"), titles=config.presentation_titles,
        title_fontsize=22, note_fontsize=12, legend_fontsize=14,
    )
    recipe = (
        f"{enhanced['pretrain_num_train_epochs']:g} masterlist-pretraining epochs · "
        f"synthetic ratio {enhanced['multicod_synthetic_ratio']:.2f} · "
        f"COD perturbation rate {enhanced['base_perturbation_rate']:.2f} · floor {enhanced['balance_floor']:g}"
    )
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.subplots_adjust(left=0.25, right=0.94, top=0.78, bottom=0.23)
    values = [100 * phase1["metrics"][metric]["estimate"] for metric in config.presentation_metrics]
    ax.barh(range(len(values)), values, height=0.52, color=display.colors[1])
    ax.set_yticks(range(len(values)), config.presentation_titles, fontsize=17)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_xlabel("Validation score (%)", fontsize=16, labelpad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#E3E6E8")
    ax.set_axisbelow(True)
    for y, value in enumerate(values):
        ax.text(value - 1.5, y, f"{value:.2f}%", va="center", ha="right", fontsize=19, color="white")
    fig.text(
        0.02, 0.90,
        f"All five archives represented · {phase1['diagnostics']['rows']:,} validation records · COD-only input",
        fontsize=17,
    )
    save(
        fig, "presentation_validation", "Preliminary validation results",
        f"Enhanced recipe: {recipe}\n"
        "Grouped-COD validation guided checkpoint selection. These are validation scores; final test evaluation is pending.",
        display, legend=False,
    )

    for differences in (False, True):
        fig, axes = panels(1, display)
        fig.set_size_inches(16, 9)
        fig.subplots_adjust(left=0.14, right=0.97, top=0.71, bottom=0.25, wspace=0.23)
        fig.text(
            0.02, 0.89, "Each archive excluded entirely from training · full natural holdout · two of five archives complete",
            fontsize=16,
        )
        fig.text(
            0.02, 0.845,
            "Plain: direct fine-tuning. Enhanced: masterlist pretraining + synthetic multi-COD + COD text perturbation.",
            fontsize=14,
        )
        for column, (axis, metric) in enumerate(zip(axes[0], config.presentation_metrics, strict=True)):
            axis.set_title(config.presentation_titles[column], fontsize=18, pad=18)
            axis.set_yticks([0, 1], [archive.title() for archive in archives], fontsize=16)
            axis.set_ylim(1.5, -0.5)
            axis.tick_params(axis="x", labelsize=14)
            if column:
                axis.tick_params(labelleft=False)
            if differences:
                axis.axvline(0, color="#777777", linewidth=1)
                axis.set_xlabel("Enhanced − plain (pp)", fontsize=14, labelpad=12)
                upper = max(
                    pairs[archive]["methods"]["bayesian"][metric]["ci95"][1] * 100
                    for archive in archives
                )
                axis.set_xlim(-1, upper * 1.15)
                for y, archive in enumerate(archives):
                    result = pairs[archive]["methods"]["bayesian"][metric]
                    value = result["estimate"] * 100
                    low, high = np.asarray(result["ci95"]) * 100
                    axis.plot([low, high], [y, y], color=display.colors[1], linewidth=3)
                    axis.plot(value, y, "s", color=display.colors[1], ms=9)
                    axis.annotate(
                        f"{value:+.2f} pp", (value, y), xytext=(0, 17), textcoords="offset points",
                        ha="center", fontsize=16,
                    )
                axis.margins(x=0.15)
            else:
                axis.set_xlim(0, 100)
                axis.set_xticks([0, 25, 50, 75, 100])
                axis.set_xlabel("Full holdout score (%)", fontsize=14, labelpad=12)
                for y, archive in enumerate(archives):
                    for index, arm in enumerate(("plain", "selected")):
                        value = runs[f"{arm}/{archive}"]["bootstrap"]["bayesian"]["metrics"][metric]["estimate"] * 100
                        position = y + (index - 0.5) * 0.30
                        axis.barh(position, value, height=0.25, color=display.colors[index])
                        axis.text(value + 1.5, position, f"{value:.2f}", va="center", fontsize=14)
        counts = " · ".join(
            f"{archive.title()}: {int(runs[f'plain/{archive}']['holdout_metrics']['pub_v1_row_count']):,} records"
            for archive in archives
        )
        if differences:
            note = (
                "Whiskers: 95% paired Bayesian group-bootstrap intervals · 10,000 draws · single training seed\n"
                "Conditional on these trained models and archives; no training-seed variation or selection correction.\n"
                f"Enhanced: {recipe}"
            )
        else:
            note = (
                f"{counts} · selected checkpoints · seed 777\n"
                f"Enhanced: {recipe}\n"
                "Point estimates; paired uncertainty is shown in the companion differences figure."
            )
        save(
            fig, "presentation_holdout_differences" if differences else "presentation_holdout",
            "Dataset holdout: enhanced − plain" if differences else "Preliminary dataset-holdout results",
            note, display, legend=not differences,
        )


def presentation_interaction(config: Config) -> None:
    """Show the eight COD-only recipes as a validation grid at the final patience policy."""
    data = evidence(config)
    runs = [
        run for run in data["runs"].values()
        if run["input"] == "cod" and run["patience"] == config.interaction_patience
    ]
    cells = {
        (run["recipe"]["floor"], run["recipe"]["synthesis"], run["recipe"]["pretraining"]): run
        for run in runs
    }
    floors = sorted({cell[0] for cell in cells})
    synthesis = sorted({cell[1] for cell in cells})
    pretraining = sorted({cell[2] for cell in cells})
    if len(runs) != 8 or len(cells) != 8 or tuple(map(len, (floors, synthesis, pretraining))) != (2, 2, 2):
        raise ValueError("The presentation requires the complete eight-cell COD-only interaction grid")
    if any(run["evidence"]["identity"]["scope"] != "selected/val" for run in runs):
        raise ValueError("Interaction scores must come from selected validation predictions")
    ids = {run["id"] for run in runs}
    block_scores = json.loads((config.output.parent / "interaction_block_macro_f1.json").read_text())
    chapter_scores = json.loads((config.output.parent / "interaction_chapter_macro_f1.json").read_text())
    if block_scores.keys() != ids or chapter_scores.keys() != ids:
        raise ValueError("Chapter and block macro F1 must cover the same eight interaction runs")
    scores = {}
    for cell, run in cells.items():
        archived = block_scores[run["id"]]
        if archived["selected_sha256"] != run["evidence"]["selected_sha256"]:
            raise ValueError(f"Block macro F1 checkpoint mismatch for {run['id']}")
        chapter = chapter_scores[run["id"]]
        if chapter["prediction_sha256"] != run["evidence"]["prediction_sha256"]:
            raise ValueError(f"Chapter macro F1 prediction mismatch for {run['id']}")
        scores[cell] = {key: result["estimate"] for key, result in run["metrics"].items()}
        scores[cell]["block_macro_f1"] = archived["pub_v1_chapter_block_macro_f1"]
        scores[cell]["chapter_macro_f1"] = chapter["chapter_macro_f1"]
    if sum(first in ids and second in ids for first, second in data["pairs"]) != 28:
        raise ValueError("Interaction recipes require all 28 verified paired comparisons")
    counts = {run["diagnostics"]["rows"] for run in runs}
    if len(counts) != 1:
        raise ValueError("Interaction recipes must have matching validation row counts")
    display = replace(config, title_fontsize=24, note_fontsize=12)
    fig, axes = plt.subplots(2, len(config.interaction_metrics), figsize=(16, 9), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.72, bottom=0.27, wspace=0.15, hspace=0.19)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
    cmap = plt.get_cmap("Blues")
    for label, group in (("Macro F1", axes[0, :3]), ("Micro F1", axes[0, 3:])):
        left, right = group[0].get_position().x0, group[-1].get_position().x1
        fig.text((left + right) / 2, 0.815, label, ha="center", fontsize=18, weight="bold")
        fig.add_artist(Line2D([left, right], [0.798, 0.798], transform=fig.transFigure, color="#9babb7", linewidth=1))
    for column, (metric, title) in enumerate(zip(config.interaction_metrics, config.interaction_titles, strict=True)):
        values = np.array([
            [[100 * scores[(floor, ratio, epochs)][metric] for epochs in pretraining]
             for ratio in synthesis]
            for floor in floors
        ])
        if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
            raise ValueError("Expected finite interaction scores from 0 to 100 percent")
        for row, floor in enumerate(floors):
            ax = axes[row, column]
            ax.imshow(values[row], cmap=cmap, norm=norm, aspect="auto")
            ax.set_xticks(range(2), [f"{epochs:g}" for epochs in pretraining], fontsize=15)
            ax.set_yticks(range(2), [f"{ratio:.2f}" for ratio in synthesis], fontsize=15)
            ax.tick_params(length=0, pad=8)
            ax.tick_params(labelbottom=row == 1, labelleft=column == 0)
            ax.spines[:].set_visible(False)
            ax.set_xticks([0.5], minor=True)
            ax.set_yticks([0.5], minor=True)
            ax.grid(which="minor", color="white", linewidth=3)
            ax.tick_params(which="minor", length=0)
            if row == 0:
                ax.set_title(title, fontsize=16, pad=12)
            if column == 0:
                ax.set_ylabel("Synthetic ratio", fontsize=14, labelpad=12)
                ax.text(-0.62, 0.5, f"Floor {floor:g}", transform=ax.transAxes,
                        rotation=90, ha="center", va="center", fontsize=19, weight="bold")
            for y, x in np.ndindex(2, 2):
                value = values[row, y, x]
                ax.text(x, y, f"{value:.2f}%", ha="center", va="center", fontsize=18,
                        color="white" if value >= 62 else "#102030")
    fig.text(0.55, 0.20, "Pretraining epochs", ha="center", fontsize=14)
    color_axis = fig.add_axes([0.32, 0.125, 0.46, 0.016])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                            orientation="horizontal", ticks=range(0, 101, 20), format="%.0f%%")
    colorbar.ax.tick_params(labelsize=12, length=0)
    colorbar.outline.set_visible(False)
    fig.text(0.30, 0.127, "F1 score", ha="right", va="center", fontsize=13)
    fig.text(0.02, 0.90, f"Grouped-COD validation · {next(iter(counts)):,} records · "
             f"final patience-{config.interaction_patience} results · seed 777", fontsize=17)
    save(
        fig, "presentation_interaction", "COD-only interaction grid",
        "All panels use the checkpoint selected by full-code macro F1. Values are validation point estimates.",
        display, legend=False,
    )


def presentation_tail_accuracy(config: Config) -> None:
    """Compare matched floors on nested rare-code cohorts and the entire validation panel."""
    data = json.loads((config.output.parent / "tail_accuracy.json").read_text())
    cohorts = data["cohorts"]
    runs = {(r["synthesis"], r["pretraining"], r["floor"]): r for r in data["runs"]}
    counts = np.array([c["rows"] for c in cohorts])
    labels = [f"Rarest {c['percent']}%" for c in cohorts[:-1]] + ["All records"]
    y = np.arange(len(cohorts))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.87, top=0.80, bottom=0.16, wspace=0.76, hspace=0.52)
    for ax, (synth, epochs) in zip(axes.flat, ((0.3, 48), (0.3, 4), (0.6, 48), (0.6, 4)), strict=True):
        ax.set_title(f"Synthesis {synth:.0%}  ·  Pretraining {epochs} epochs", fontsize=15, loc="left")
        ax.axhspan(3.55, 4.45, color="#edf0f2", zorder=0)
        ax.set(xlim=(0, 100), ylim=(4.5, -0.75), yticks=y, yticklabels=labels, xticks=range(0, 101, 25))
        ax.tick_params(axis="both", length=0, labelsize=11, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dadfe2", linewidth=0.8)
        ax.set_axisbelow(True)
        for i, floor in enumerate((0, 450)):
            scores = 100 * np.array(runs[synth, epochs, floor]["correct"]) / counts
            color = config.colors[i]
            ax.scatter(scores, y + (i - 0.5) * 0.23, color=color, marker=config.markers[i], s=40)
            column = 1.10 + i * 0.19
            ax.text(column, -0.63, f"Floor {floor}", transform=ax.get_yaxis_transform(),
                    color=color, ha="center", fontsize=10, fontweight="bold")
            for row, score in enumerate(scores):
                ax.text(column, row, f"{score:.1f}%", transform=ax.get_yaxis_transform(),
                        color=color, va="center", ha="center", fontsize=12)
    for ax in axes[-1]:
        ax.set_xlabel("Exact-match accuracy (%)", fontsize=12)
    fig.text(0.02, 0.895, "Grouped-COD validation   ·   Full ICD10h code sets   ·   Matched floor 0 and floor 450 runs",
             fontsize=15)
    note = "Codes ranked by original training frequency. Each record counts once if any reference code qualifies.\n"
    note += "Validation records at each cutoff (ties included): " + "   ·   ".join(
        f"{c['percent']}% = {c['rows']:,}" for c in cohorts[:-1]
    ) + f"   ·   Overall = {counts[-1]:,}"
    save(fig, "presentation_tail_accuracy", "Validation accuracy on records with rare codes", note,
         replace(config, title_fontsize=22, note_fontsize=11), legend=False)


def presentation_uncertainty(config: Config) -> None:
    """Plot calibrated enhanced-model block F1 on the actual held-out archives."""
    data = json.loads((config.output.parent / config.uncertainty_input).read_text())
    if data["scope"] != "holdout/full" or data["metric"] != "block_micro_f1" or data["arms"] != ["enhanced"]:
        raise ValueError("Require enhanced-only full-holdout block-F1 evidence")
    runs = {run["archive"]: run for run in data["runs"]}
    if set(runs) != {"belgium", "copenhagen"} or not all(run["temperature_applied"] for run in runs.values()):
        raise ValueError("Both held-out archives require applied validation temperature scaling")
    display = replace(config, title_fontsize=23, note_fontsize=12)
    variants = (
        ("mean_entropy", 95, "presentation_uncertainty", "Mean token entropy"),
        ("mean_entropy", 30, "presentation_uncertainty_detail", "Mean token entropy"),
        ("mean_logprob", 95, "presentation_uncertainty_logprob", "Mean token log-probability"),
    )
    for signal, maximum, name, ranking in variants:
        fig, axis = plt.subplots(figsize=(16, 9))
        fig.subplots_adjust(left=0.10, right=0.96, top=0.74, bottom=0.25)
        fig.text(0.02, 0.90, "Enhanced models only · each evaluated on its excluded archive", fontsize=18)
        fig.text(0.02, 0.85, f"{ranking} · temperature fitted on validation and applied before uncertainty scoring", fontsize=15)
        minimum = 100.0
        for index, archive in enumerate(("belgium", "copenhagen")):
            run = runs[archive]
            points = [point for point in run["curves"][signal] if point["marked_uncertain_percent"] <= maximum + 0.01]
            x = np.array([point["marked_uncertain_percent"] for point in points])
            y = np.array([point["remaining_block_micro_f1_percent"] for point in points])
            if not np.isfinite(y).all() or (y < 0).any() or (y > 100).any() or x[0] != 0:
                raise ValueError("Invalid block-F1 rejection curve")
            minimum = min(minimum, float(y.min()))
            axis.plot(x, y, color=display.colors[index], linewidth=3,
                      linestyle=("-", "--")[index], label=f"{archive.title()} · {run['rows']:,} held-out records")
            axis.scatter(x[::10], y[::10], color=display.colors[index], marker=display.markers[index], s=42)
            axis.annotate(f"{y[0]:.2f}%", (x[0], y[0]), xytext=(10, 14 if index == 0 else -23),
                          textcoords="offset points", color=display.colors[index], fontsize=15,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
        axis.set_xlim(0, maximum)
        axis.set_xticks([0, 5, 10, 15, 20, 25, 30] if maximum == 30 else [0, 20, 40, 60, 80, 95])
        lower = max(0, 10 * np.floor(minimum / 10))
        axis.set_ylim(lower, 100.5)
        axis.set_yticks(np.arange(lower, 101, 10))
        axis.set_xlabel("Marked uncertain (%)", fontsize=17, labelpad=12)
        axis.set_ylabel("Remaining block micro F1 (%)", fontsize=17, labelpad=12)
        axis.tick_params(labelsize=15)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#E3E6E8", linewidth=0.8)
        axis.set_axisbelow(True)
        fig.legend(*axis.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.12),
                   ncol=2, frameon=False, fontsize=15, handlelength=3)
        note = (
            "Most uncertain records removed first; block F1 pools codes after collapsing to their first three characters (A00).\n"
            "Archive holdout: Dutch was present via Amsterdam; Danish was absent from codLLM task adaptation.\n"
            "Pretrained-backbone language exposure is not assessed. Holdout labels were not used to fit temperature."
        )
        save(fig, name, "Uncertainty on held-out Belgium and Copenhagen", note, display, legend=False)


def holdout_correctness(config: Config, frontier: dict | None = None) -> None:
    """Plot same-emission error capture and archive accuracy forecasts from frozen pilot aggregates."""
    if frontier is None:
        data = json.loads((config.output.parent / config.correctness_input).read_text())
        names = ("Belgium", "Copenhagen")
        reports = [data["archives"][name.lower()]["comparison"] for name in names]
    else:
        names = ("Frontier · internal test",)
        reports = [frontier["comparison"]]
    prefix = "holdout_correctness" if frontier is None else "frontier_test"
    cohort = "archive" if frontier is None else "test set"
    styles = (
        ("combined", "Decoder + history", "#007A60", "-", 2.4),
        ("decoder", "Decoder only", "#A74C03", ":", 2.0),
        ("history", "History only", "#7849A3", "-.", 1.65),
        ("entropy", "Full-validation entropy", "#1367A3", "-", 1.8),
        ("legacy_entropy", "First-2,000 entropy", "#6F6477", "--", 1.6),
    )
    fig, axes = plt.subplots(1, len(names), figsize=(10.8 if frontier is None else 8.5, 5.55), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=.085, right=.985, bottom=.30, top=.82, wspace=.12)
    for ax, name, report in zip(axes, names, reports, strict=True):
        bounds = report["benchmark_curve"]
        ax.fill_between([p["review_percent"] for p in bounds], [100 * p["row_oracle_capture"] for p in bounds],
                        100, color="#F0F1F2", linewidth=0, zorder=0)
        ax.plot([0, 100], [0, 100], color="#ACAFB2", ls=":", lw=1.1, label="Random review")
        for key, label, color, ls, width in reversed(styles):
            curve = report["methods"][key]["capture_curve"]
            x = [p["review_percent"] for p in curve]
            y = [100 * p["error_capture"] for p in curve]
            ax.plot(x, y, color=color, ls=ls, lw=width, label=label)
            if key in {"combined", "entropy"}:
                ax.scatter([20, 50], [y[20], y[50]], color=color, s=22, zorder=5, edgecolors="white", linewidths=.5)
        ax.set(title=f"{name}  ·  {report['errors']:,} errors", xlabel="Records sent for review (%)",
               xticks=[0, 20, 50, 75, 100], yticks=[0, 25, 50, 75, 100], xlim=(0, 100), ylim=(0, 102))
        ax.grid(color="#e6e9eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("All wrong code sets caught (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", bbox_to_anchor=(.5, .105),
               ncol=3, frameon=False, handlelength=2.4, columnspacing=2, fontsize=9)
    save(fig, f"{prefix}_review", "How many errors does review catch?",
         "Gray lies above the maximum possible capture at each budget. Dots mark 20% and 50% review.\n"
         "An error is any difference in the full code set. Equal scores follow original record order.", config, legend=False)

    fig, ax = plt.subplots(figsize=(9.4, 4.65))
    fig.subplots_adjust(left=.16 if frontier is None else .22, right=.94, bottom=.28, top=.82)
    offsets = (.23, 0, -.23)
    forecast_styles = (("Observed", "#24292e", "D"), ("Full-validation entropy", "#1367A3", "s"),
                       ("Decoder + history (mean probability)", "#007A60", "o"))
    all_values = []
    for i, report in enumerate(reports):
        data_row = (
            report["observed_accuracy"],
            report["methods"]["entropy"]["forecast"]["atc_accuracy"],
            report["methods"]["combined"]["forecast"]["mean_probability"],
        )
        values = [100 * v for v in data_row]
        all_values.extend(values)
        for j, (value, (label, color, marker)) in enumerate(zip(values, forecast_styles, strict=True)):
            y = len(reports) - 1 - i + offsets[j]
            ax.scatter(value, y, color=color, marker=marker, s=57, label=label if i == 0 else None)
            ax.annotate(f"{value:.1f}%", (value, y), xytext=(8, 0), textcoords="offset points", va="center", color=color)
    low, high = min(all_values), max(all_values)
    ax.set(xlim=(max(0, 5*np.floor((low-2)/5)), min(106, 5*np.ceil((high+8)/5))), ylim=(-.43, len(reports) - .55),
           yticks=list(reversed(range(len(reports)))), yticklabels=names, xlabel="Full code sets correct (%)")
    ax.grid(axis="x", color="#e6e9eb")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, frameon=False, fontsize=9)
    save(fig, f"{prefix}_forecast", "Can the model predict accuracy in a new archive?" if frontier is None else "Frontier internal test · forecast and observed accuracy",
         "The entropy forecast is the share of records above a cutoff fitted on internal validation.\n"
         f"The combined detector averages its record-level probabilities. Observed accuracy uses the {cohort} references.",
         config, legend=False)

    fig, axes = plt.subplots(1, len(names), figsize=(10.5 if frontier is None else 8.6, 4.65), sharex=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=.18, right=.985, bottom=.28, top=.80, wspace=.55)
    for ax, name, report in zip(axes, names, reports, strict=True):
        labels = []
        for i, (slice_name, title) in enumerate(((None, "All records"), ("frequency_zero", "Code unseen"),
                                                  ("frequency_1_9", "Code seen 1–9×"))):
            for key, label, color, marker, offset in (("entropy", "Full-validation entropy", "#1367A3", "s", .10),
                                                     ("combined", "Decoder + history", "#007A60", "o", -.10)):
                queue = report["methods"][key]["review"]["20"]
                subset = queue["slices"][slice_name] if slice_name else queue
                errors = subset["errors"] if slice_name else report["errors"]
                if subset["error_capture"] is not None:
                    point = (100 * subset["error_capture"], 2-i+offset)
                    ax.scatter(*point, color=color, marker=marker, s=48, label=label if i == 0 else None)
                    dx = -6 if key == "entropy" else 6
                    ax.annotate(f"{point[0]:.1f}%", point, xytext=(dx, 0), textcoords="offset points",
                                ha="right" if dx < 0 else "left", va="center", color=color, fontsize=8)
            labels.append(f"{title}\n{errors:,} errors")
        ax.set(title=name, xlim=(0, 100), ylim=(-.45, 2.45), yticks=[2, 1, 0], yticklabels=labels,
               xticks=[0, 25, 50, 75, 100], xlabel="Errors caught within group (%)")
        ax.grid(axis="x", color="#e6e9eb")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.105),
               ncol=2, frameon=False)
    save(fig, f"{prefix}_tail", "Which rare-code errors reach the reviewer?",
         f"Each method sends 20% of the entire {cohort} for review. Each point shows the share of a group's errors in that queue.\n"
         "A record qualifies when any reference code has the indicated frequency in original training. Groups can overlap.",
         config, legend=False)


def holdout_review_f1(config: Config, frontier: dict | None = None) -> None:
    """Plot unreviewed model F1 and whole-archive F1 under perfect human correction."""
    if frontier is None:
        data = json.loads((config.output.parent / config.review_f1_input).read_text())
        cohorts = [(name, data["archives"][name.lower()]["methods"]) for name in ("Belgium", "Copenhagen")]
    else:
        cohorts = [("Frontier internal test", frontier["review_f1"])]
    fig, axes = plt.subplots(len(cohorts), 2, figsize=(11.6, 7.7 if frontier is None else 5.8),
                             squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.985, bottom=.229 if frontier is None else .29, top=.86, wspace=.085, hspace=.15)
    axes[0, 0].set_title("Model output on unreviewed records", fontsize=13)
    axes[0, 1].set_title("Whole archive after perfect review" if frontier is None else "Whole test set after perfect review", fontsize=13)
    methods = (("entropy", "full-validation entropy", "#1367A3", "s"), ("combined", "decoder + history", "#007A60", "o"))
    levels = (("full_code", "Full codes", "-"), ("block", "Three-character blocks", "--"))
    all_scores = []
    for row, (name, curves) in enumerate(cohorts):
        axes[row, 0].set_ylabel(f"{name}\nMicro F1 (%)")
        for col, metric in enumerate(("unreviewed_micro_f1", "whole_archive_micro_f1")):
            ax = axes[row, col]
            for method, ranker, color, marker in methods:
                for level, resolution, style in levels:
                    points = [(p["review_percent"], 100 * p[level][metric]) for p in curves[method]
                              if p[level][metric] is not None]
                    x, y = zip(*points, strict=True)
                    all_scores.extend(y)
                    ax.plot(x, y, color=color, linestyle=style, marker=marker, markersize=4, linewidth=1.6,
                            markerfacecolor="white", label=f"{resolution} · {ranker}")
            ax.set(xticks=range(0, 101, 10), xlim=(-2, 102))
            ax.grid(color="#e6e9eb", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == len(cohorts) - 1:
                ax.set_xlabel("Archive records sent for review (%)" if frontier is None else "Test records sent for review (%)")
    low = 10 * np.floor(min(all_scores) / 10)
    axes[0, 0].set(ylim=(low - 1, 102), yticks=np.arange(low, 101, 10))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .068 if frontier is None else .085),
               ncol=2, frameon=False, handlelength=2.7, columnspacing=2, fontsize=9.5)
    save(fig, "holdout_review_f1" if frontier is None else "frontier_test_f1",
         "How does F1 change as records go to review?" if frontier is None else "Frontier internal test · F1 as records go to review",
         "The left panels score only the records coded by the model alone. At 100% review none remain.\n"
         "The right panels score every record, with each reviewed prediction replaced by its complete reference code set.",
         config, legend=False)


def review_metrics(config: Config) -> None:
    """Compare equal-label benefit at the primary budget and incremental review yield."""
    data = json.loads((config.output.parent / "review_metrics.json").read_text())
    cohorts = (("frontier", "Frontier · internal test"), ("belgium", "Belgium · held out"),
               ("copenhagen", "Copenhagen · held out"))
    methods = (("entropy", "Full-validation entropy"), ("combined", "Decoder + history"),
               ("history", "History only"), ("decoder", "Decoder only"), ("boosted", "Boosted"),
               ("legacy_entropy", "First-2,000 entropy"))
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.985, bottom=.26, top=.79, wspace=.12)
    for ax, (cohort, title) in zip(axes, cohorts, strict=True):
        report = data[cohort]
        vals = []
        for level in ("full", "block"):
            curves = report[level]["methods"]
            vals.append([100 * (curves[key][2] - curves[key][0]) for key, _ in methods])
        for pos, (full, block) in enumerate(zip(*vals, strict=True)):
            ax.plot([full, block], [pos, pos], color="#B9C1C3", lw=1.5)
            for value, color, side in ((full, "#176897", 1 if full >= block else -1),
                                       (block, "#9E4A1A", -1 if full >= block else 1)):
                ax.annotate(f"{value:.1f}", (value, pos), xytext=(5 * side, 0), textcoords="offset points",
                            color=color, ha="left" if side > 0 else "right", va="center", fontsize=8)
        ax.scatter(vals[0], y, color="#176897", marker="o", s=45, label="Full codes", zorder=3)
        ax.scatter(vals[1], y, color="#9E4A1A", marker="D", s=35, label="Three-character blocks", zorder=4)
        ax.set(title=title, xlabel="Macro F1 gain (percentage points)", yticks=y,
               yticklabels=[label for _, label in methods], ylim=(len(methods)-.45, -.55))
        ax.grid(axis="x", color="#E8EAEC")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(0, axes[0].get_xlim()[1] + 4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.085), ncol=2, frameon=False)
    save(fig, "review_macro_gain", "Which review queue improves F1 across the coding vocabulary?",
         "Gain over the original whole-cohort macro F1 after perfect correction of the first 20% of records.\n"
         "Each reference-supported full code or block receives equal weight within its cohort.", config, legend=False)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5), sharey=True)
    fig.subplots_adjust(left=.155, right=.985, bottom=.23, top=.76, wspace=.13)
    for ax, (cohort, title) in zip(axes, cohorts, strict=True):
        report = data[cohort]
        values = np.asarray([report["methods"][key]["batch_error_yield"][:5] for key, _ in methods]) * 100
        ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:.0f}", ha="center", va="center", color="white" if value >= 55 else "#152D43")
        base = 100 * report["errors"] / report["rows"]
        ax.set(title=f"{title}\nRandom review: {base:.1f} per 100", yticks=y,
               yticklabels=[label for _, label in methods], xticks=range(5),
               xticklabels=["0–10", "10–20", "20–30", "30–40", "40–50"], xlabel="Position in review queue (%)")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    save(fig, "review_batch_yield", "How many errors does the next batch of reviews find?",
         "Each cell gives wrong code sets per 100 records in that slice of the queue, rounded to the nearest record.\n"
         "Higher values mean more errors found for the same work. Ties use the frozen manifest order.", config, legend=False)


def frontier_council_split(config: Config) -> None:
    """Draw target membership directly from the three-member training specification."""
    spec_path = Path(__file__).resolve().parents[4] / "runs/publication/frontier_council.toml"
    spec = tomllib.loads(spec_path.read_text())
    members = sorted(spec["variants"], key=lambda v: v["env"]["CODLLM_COUNCIL_MEMBER"])
    env = spec["env"]
    train, val, cal, test = [100 * env[k] for k in (
        "CODLLM_TRAIN_SIZE", "CODLLM_VAL_SIZE", "CODLLM_COUNCIL_CALIBRATION_SIZE", "CODLLM_TEST_SIZE"
    )]
    common = train - (len(members) - 1) * val
    frac = [common] + [val] * len(members) + [cal, test]
    labels = ["Shared training", "Slice A", "Slice B", "Slice C", "Calibration", "Final test"]
    pool_colors = ["#237065", "#e7bb78", "#dcae67", "#c99a55", "#6687ae", "#675a8a"]
    roles = {"Train": ("#d5eae4", "#164d45"), "Validate": ("#f8e4bf", "#624317"),
             "Reserve": ("#dce7f3", "#294d70"), "Seal": ("#e6e1ef", "#4d3e67")}
    fig, ax = plt.subplots(figsize=(12, 6.1))
    fig.subplots_adjust(left=.035, right=.985, bottom=.025, top=.985)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    def label(x, y, txt, size=11, color="#193335", **kwargs):
        ax.text(x, y, txt, fontsize=size, color=color, va="center", **kwargs)
    label(0, 94, "How Frontier Council shares the historical records", 23, weight="bold")
    label(0, 86, "Target allocation of original records before augmentation", 13)
    left = 0
    for value, color in zip(frac, pool_colors, strict=True):
        ax.add_patch(Rectangle((left, 74), value, 7, color=color, linewidth=0))
        left += value
    label(2, 77.5, f"{common:g}% trains all three members", 12, "white", weight="bold")
    label(0, 65, "Role of each pool for each member", 14, weight="bold")
    left, width = 21, 13
    for i, (name, value) in enumerate(zip(labels, frac, strict=True)):
        label(left + (i + .5) * width, 56, name, 11, ha="center", weight="bold")
        label(left + (i + .5) * width, 51, f"{value:g}%", 11, ha="center")
    for j, member in enumerate(members):
        y = 44 - j * 8
        label(0, y, member["name"], 12, weight="bold")
        for i in range(len(labels)):
            role = "Validate" if i == j + 1 else ("Reserve" if i == 4 else "Seal" if i == 5 else "Train")
            bg, fg = roles[role]
            ax.add_patch(Rectangle((left + i * width + .22, y - 3.4), width - .44, 6.8, color=bg, linewidth=0))
            label(left + (i + .5) * width, y, role, 11, fg, ha="center", weight="bold")
    label(0, 18, f"Each member trains on {train:g}% and selects checkpoints on its own {val:g}% validation slice.", 12)
    label(0, 12, f"All three reserve {cal:g}% for council calibration and seal {test:g}% for final evaluation.", 12)
    label(0, 4, "Percentages are targets. Matching cause descriptions and linked records move together, so row counts can vary.", 10)
    for ext in ("png", "svg"):
        fig.savefig(config.output / f"frontier_council_split.{ext}", dpi=config.dpi, metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


def main() -> None:
    """Create all examples using local aggregate evidence only."""
    config = Config()
    plt.rcParams.update(
        {"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "codllm-publication"}
    )
    frontier_council_split(config)
    runs, recipes, scores = load(config)
    data = evidence(config)
    sensitivity = evidence(config, sensitivity=True)
    labels = [
        f"{floor:g} / {synth:.2f} / {pretrain:g}" for floor, synth, pretrain in recipes
    ]
    selected(scores, labels, recipes, data, config)
    differences(recipes, data, sensitivity, config)
    differences(recipes, data, sensitivity, config, patience=10)
    matched_inputs_and_patience(recipes, labels, data, sensitivity, config)
    coverage(config)
    consistency(runs, scores, labels, config)
    legacy(config)
    source_pilots(config)
    presentation_figures(config)
    presentation_interaction(config)
    presentation_tail_accuracy(config)
    if (config.output.parent / config.uncertainty_input).exists():
        presentation_uncertainty(config)
    if (config.output.parent / config.correctness_input).exists():
        holdout_correctness(config)
    if (config.output.parent / config.review_f1_input).exists():
        holdout_review_f1(config)
    frontier_path = config.output.parent / "frontier_test.json"
    if frontier_path.exists():
        frontier = json.loads(frontier_path.read_text())
        if frontier["scope"] != "test":
            raise ValueError("Expected frontier internal test results.")
        holdout_correctness(config, frontier)
        holdout_review_f1(config, frontier)
    if (config.output.parent / "review_metrics.json").exists():
        review_metrics(config)
    print(f"Created publication PNG/SVG figure pairs in {config.output}")


if __name__ == "__main__":
    main()
