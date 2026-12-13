import argparse
import csv
import json
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup
from matplotlib import rc_context
from matplotlib.figure import Figure
from pydantic import TypeAdapter

from come_a_little_bit_closer.evaluation.layer_pilot import checksum
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    CohortEvidence,
    DepthPlan,
    DepthSplit,
    Panel,
)
from come_a_little_bit_closer.evaluation.local_depth.summary import (
    all_panels,
    decline_rows,
)
from come_a_little_bit_closer.models.catalog import find_model


def export_figure(figure: Figure, root: Path, name: str) -> str:
    for extension in ["svg", "pdf", "png"]:
        figure.savefig(root / f"{name}.{extension}", bbox_inches="tight", dpi=150)
    content = (root / f"{name}.svg").read_text()
    return content[content.index("<svg") :]


def find_panel(panels: list[Panel], model: str, condition: str, regime: str) -> Panel:
    return next(
        panel
        for panel in panels
        if panel.model_id == model
        and panel.condition == condition
        and panel.regime == regime
    )


def curve_figure(plan: DepthPlan, panels: list[Panel], metric: int) -> Figure:
    figure = Figure(figsize=(14, 8), layout="constrained")
    axes = figure.subplots(2, 3, squeeze=False, sharey="row")
    scale = 100 if metric == 3 else 1
    colors = ["#117a85", "#ad4f69"]
    for row, condition in enumerate(plan.conditions):
        for column, model in enumerate(plan.model_ids):
            axis = axes[row, column]
            for regime_index, regime in enumerate(plan.regimes):
                panel = find_panel(panels, model, condition, regime)
                xvalues = np.arange(len(panel.records))
                means = panel.block_values.mean(axis=1)[:, metric] * scale
                radius = panel.simultaneous_radius[metric] * scale
                axis.plot(xvalues, means, color=colors[regime_index], label=regime)
                axis.fill_between(
                    xvalues,
                    means - radius,
                    means + radius,
                    color=colors[regime_index],
                    alpha=0.12,
                )
                peak = panel.peak_layers[plan.metric_names[metric]]
                axis.scatter(
                    [peak],
                    [means[peak]],
                    marker="D",
                    color=colors[regime_index],
                    s=30,
                    zorder=4,
                )
            if metric == 3:
                ceilings = [
                    find_panel(panels, model, condition, regime)
                    .records[-1]
                    .audit_scores["oracle_gain"]
                    * 100
                    for regime in plan.regimes
                ]
                axis.text(
                    0.02,
                    0.97,
                    f"True-neighbor ceiling: {ceilings[0]:.1f}% new places; "
                    f"{ceilings[1]:.1f}% new blocks",
                    transform=axis.transAxes,
                    va="top",
                    fontsize=7,
                    color="#536875",
                )
                axis.margins(y=0.22)
            axis.axhline(0, color="#777777", linewidth=0.8)
            axis.set_title(f"{find_model(model).label}\n{condition}")
            axis.set_xlabel("Transformer block · 0 = input")
            axis.set_ylabel(
                "Gain over country centroid (km)"
                if metric == 0
                else "Closer than random same-country (%)"
            )
            axis.legend(fontsize=8)
    return figure


def final_figure(plan: DepthPlan, panels: list[Panel]) -> Figure:
    figure = Figure(figsize=(12, 8), layout="constrained")
    axes = figure.subplots(2, 2, squeeze=False)
    colors = ["#147d92", "#ba6d43"]
    positions = np.arange(len(plan.model_ids))
    for row, regime in enumerate(plan.regimes):
        for column, metric in enumerate([0, 3]):
            axis = axes[row, column]
            scale = 100 if metric == 3 else 1
            for condition_index, condition in enumerate(plan.conditions):
                selected = [
                    find_panel(panels, model, condition, regime)
                    for model in plan.model_ids
                ]
                means = (
                    np.asarray(
                        [
                            panel.block_values.mean(axis=1)[-1, metric]
                            for panel in selected
                        ]
                    )
                    * scale
                )
                lows = (
                    np.asarray([panel.pointwise_low[-1, metric] for panel in selected])
                    * scale
                )
                highs = (
                    np.asarray([panel.pointwise_high[-1, metric] for panel in selected])
                    * scale
                )
                locations = positions + (condition_index - 0.5) * 0.34
                axis.bar(
                    locations,
                    means,
                    width=0.32,
                    color=colors[condition_index],
                    label=condition,
                )
                axis.errorbar(
                    locations,
                    means,
                    yerr=np.maximum(np.stack([means - lows, highs - means]), 0),
                    fmt="none",
                    color="#333333",
                    capsize=3,
                )
            axis.set_xticks(positions, plan.model_ids)
            axis.set_title(f"{regime} · final output")
            axis.set_ylabel(
                "Residual probe gain (km)"
                if metric == 0
                else "Cosine-neighbor gain (%)"
            )
            axis.axhline(0, color="#777777", linewidth=0.8)
            axis.legend(fontsize=9)
    return figure


def decline_figure(plan: DepthPlan, panels: list[Panel]) -> Figure:
    figure = Figure(figsize=(14, 8), layout="constrained")
    axes = figure.subplots(2, 2, squeeze=False)
    for row, regime in enumerate(plan.regimes):
        for column, metric in enumerate([0, 3]):
            axis = axes[row, column]
            labels = []
            for model_index, model in enumerate(plan.model_ids):
                for condition_index, condition in enumerate(plan.conditions):
                    panel = find_panel(panels, model, condition, regime)
                    scale = 100 if metric == 3 else 1
                    peak = panel.peak_layers[plan.metric_names[metric]]
                    means = panel.block_values.mean(axis=1)[:, metric]
                    value = (means[peak] - means[-1]) * scale
                    low, high = (
                        panel.drop_low[-1, metric] * scale,
                        panel.drop_high[-1, metric] * scale,
                    )
                    position = model_index * 2 + condition_index
                    axis.errorbar(
                        value,
                        position,
                        xerr=[[value - low], [high - value]],
                        fmt="o",
                        color=["#147d92", "#ba6d43"][condition_index],
                        capsize=3,
                    )
                    labels.append(f"{model} · {condition} · peak L{peak}")
            axis.set_yticks(np.arange(len(labels)), labels, fontsize=8)
            axis.axvline(0, color="#777777", linewidth=0.8)
            axis.set_title(regime)
            axis.set_xlabel(
                "Peak minus final · probe gain (km)"
                if metric == 0
                else "Peak minus final · neighbor gain (percentage points)"
            )
    return figure


def control_figure(plan: DepthPlan, panels: list[Panel]) -> Figure:
    figure = Figure(figsize=(12, 8), layout="constrained")
    axes = figure.subplots(2, 2, squeeze=False)
    positions = np.arange(3)
    for row, regime in enumerate(plan.regimes):
        for column, condition in enumerate(plan.conditions):
            axis = axes[row, column]
            for control_index, metric in enumerate([0, 2]):
                selected = [
                    find_panel(panels, model, condition, regime)
                    for model in plan.model_ids
                ]
                means = np.asarray(
                    [panel.block_values.mean(axis=1)[-1, metric] for panel in selected]
                )
                lows = np.asarray(
                    [panel.pointwise_low[-1, metric] for panel in selected]
                )
                highs = np.asarray(
                    [panel.pointwise_high[-1, metric] for panel in selected]
                )
                locations = positions + (control_index - 0.5) * 0.34
                axis.bar(
                    locations,
                    means,
                    width=0.32,
                    color=["#147d92", "#919aa2"][control_index],
                    label=["True residual labels", "Within-country shuffled labels"][
                        control_index
                    ],
                )
                axis.errorbar(
                    locations,
                    means,
                    yerr=np.maximum(np.stack([means - lows, highs - means]), 0),
                    fmt="none",
                    color="#333333",
                    capsize=3,
                )
            axis.axhline(0, color="#777777", linewidth=0.8)
            axis.set_xticks(positions, plan.model_ids)
            axis.set_title(f"{regime} · {condition}")
            axis.set_ylabel("Final residual probe gain (km)")
            axis.legend(fontsize=8)
    return figure


def trajectory_figure(plan: DepthPlan, panels: list[Panel]) -> Figure:
    figure = Figure(figsize=(14, 8), layout="constrained")
    axes = figure.subplots(2, 3, squeeze=False)
    for row, regime in enumerate(plan.regimes):
        for column, model in enumerate(plan.model_ids):
            panel = find_panel(panels, model, "name-country", regime)
            means = panel.block_values.mean(axis=1)
            axis = axes[row, column]
            axis.plot(means[:, 0], means[:, 3] * 100, color="#bcc4c9", zorder=1)
            points = axis.scatter(
                means[:, 0],
                means[:, 3] * 100,
                c=np.linspace(0, 1, len(means)),
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=35,
            )
            axis.scatter(
                [means[-1, 0]],
                [means[-1, 3] * 100],
                marker="*",
                s=150,
                color="#d25b35",
                zorder=4,
                label=f"Final L{len(means)-1}",
            )
            axis.axhline(0, color="#bbbbbb", linewidth=0.6)
            axis.axvline(0, color="#bbbbbb", linewidth=0.6)
            axis.set_xlabel("Residual probe gain (km)")
            axis.set_ylabel("Cosine-neighbor gain (%)")
            axis.set_title(f"{model} · {regime}")
            axis.legend(fontsize=8)
    figure.colorbar(
        points,
        ax=axes.ravel().tolist(),
        label="Relative depth (0=input, 1=final)",
        shrink=0.65,
    )
    return figure


def build_report(plan_path: Path, destination: Path) -> None:
    plan = DepthPlan.model_validate_json(plan_path.read_bytes())
    panels = all_panels(plan)
    rows = decline_rows(plan, panels)
    evidence = CohortEvidence.model_validate_json(plan.cohort_evidence.read_bytes())
    splits = TypeAdapter(list[DepthSplit]).validate_json(
        (plan.output_directory / "splits.json").read_bytes()
    )
    asset_root = destination.parent / "local-depth"
    figure_root = asset_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    gallery = []
    figure_specs = [
        (
            "layer-residual-geography",
            "Where location is recoverable",
            "A country-residual ridge probe predicts location beyond the "
            "training-country centroid. Diamonds mark tuning-selected peaks; "
            "shaded bands are simultaneous, multiplicity-adjusted bootstrap "
            "bands. Zero means no gain over the centroid.",
            curve_figure(plan, panels, 0),
        ),
        (
            "layer-cosine-geography",
            "Where cosine similarity exposes geography",
            "Neighbors are chosen from same-country training cities. Scores "
            "measure distance reduction against random same-country candidates; "
            "annotations give the true geographic-neighbor ceiling, outside "
            "the displayed score range. Complete "
            "ties are averaged. Bands and diamonds follow Figure 1.",
            curve_figure(plan, panels, 3),
        ),
        (
            "final-country-context",
            "What reaches the final embedding",
            "City name versus city-country text at the final layer. Error bars "
            "here are descriptive pointwise 95% block-bootstrap intervals, "
            "not simultaneous tests of model or text-condition differences.",
            final_figure(plan, panels),
        ),
        (
            "peak-to-final-decline",
            "Does performance fall after the tuning-selected peak?",
            "Positive values mean the final embedding performs worse than the "
            "independently selected layer. Intervals jointly cover the layer "
            "curves and peak-to-layer contrasts, with correction over 24 primary "
            "families. A positive interval alone does not establish information "
            "erasure.",
            decline_figure(plan, panels),
        ),
        (
            "final-shuffled-control",
            "Does the probe beat shuffled residual labels?",
            "True labels and labels shuffled within each training country share "
            "the same features and tuning protocol. These final-layer controls "
            "and their pointwise intervals are descriptive, not an additional "
            "corrected hypothesis family.",
            control_figure(plan, panels),
        ),
        (
            "decodable-versus-accessible",
            "Recoverable location versus neighbor-accessible location",
            "Each point is a layer; color moves from input to output, and the "
            "star marks the final layer. The axes measure different properties "
            "and have different units. These paths describe association, "
            "not a causal flow of information.",
            trajectory_figure(plan, panels),
        ),
    ]
    with rc_context(
        {
            "font.size": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        for name, title, caption, figure in figure_specs:
            gallery.append(
                {
                    "name": name,
                    "title": title,
                    "caption": caption,
                    "svg": Markup(export_figure(figure, figure_root, name)),
                }
            )
    models = []
    for model in plan.model_ids:
        primary = find_panel(panels, model, "name-country", "new-places")
        means = primary.block_values.mean(axis=1)
        model_rows = [
            row
            for row in rows
            if row["model"] == model
            and row["condition"] == "name-country"
            and row["regime"] == "new-places"
        ]
        models.append(
            {
                "id": model,
                "label": find_model(model).label,
                "pooling": primary.records[0].native_pooling,
                "layers": len(primary.records),
                "residual_final": float(means[-1, 0]),
                "cosine_final": float(means[-1, 3] * 100),
                "oracle_percent": float(means[-1, 5] * 100),
                "name_cosine_final": float(
                    find_panel(panels, model, "name", "new-places").block_values.mean(
                        axis=1
                    )[-1, 3]
                    * 100
                ),
                "rows": model_rows,
            }
        )
    payload = {
        "plan": plan.model_dump(mode="json"),
        "plan_sha256": checksum(plan_path),
        "cohort": evidence.model_dump(exclude={"records"}),
        "splits": [
            {
                "regime": split.regime,
                "training": len(split.training),
                "tuning": len(split.tuning),
                "audit": len(split.audit),
                "audit_blocks": len(set(split.audit_blocks)),
                "audit_countries": len(set(split.audit_countries)),
                "excluded_tuning": split.excluded_tuning,
                "excluded_audit": split.excluded_audit,
            }
            for split in splits
        ],
        "declines": rows,
        "cells": [record.model_dump() for panel in panels for record in panel.records],
        "report_source_sha256": checksum(Path(__file__)),
        "summary_source_sha256": checksum(Path(__file__).with_name("summary.py")),
    }
    (asset_root / "analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    )
    with (asset_root / "peak-to-final.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (asset_root / "layer-scores.csv").open("w", newline="") as output:
        names = [
            "model",
            "condition",
            "regime",
            "layer",
            "metric",
            "tuning",
            "audit",
            "pointwise_low",
            "pointwise_high",
            "simultaneous_radius",
        ]
        writer = csv.DictWriter(output, fieldnames=names)
        writer.writeheader()
        for panel in panels:
            for record in panel.records:
                for metric_index, metric in enumerate(plan.metric_names):
                    writer.writerow(
                        {
                            "model": panel.model_id,
                            "condition": panel.condition,
                            "regime": panel.regime,
                            "layer": record.layer,
                            "metric": metric,
                            "tuning": record.tuning_scores[metric],
                            "audit": record.audit_scores[metric],
                            "pointwise_low": panel.pointwise_low[
                                record.layer, metric_index
                            ],
                            "pointwise_high": panel.pointwise_high[
                                record.layer, metric_index
                            ],
                            "simultaneous_radius": panel.simultaneous_radius[
                                metric_index
                            ],
                        }
                    )
    environment = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=select_autoescape(["html"]),
    )
    rendered = environment.get_template("report.html").render(
        models=models,
        gallery=gallery,
        rows=rows,
        splits=payload["splits"],
        evidence=evidence,
        limitations=plan.limitations,
        plan_hash=payload["plan_sha256"],
        detected_count=sum(bool(row["detected_final_decline"]) for row in rows),
        sustained_count=sum(
            row["first_sustained_decline_layer"] is not None for row in rows
        ),
        all_intervals_cover_zero=all(
            float(row["corrected_drop_ci_low"]) <= 0
            and float(row["corrected_drop_ci_high"]) >= 0
            for row in rows
        ),
    )
    destination.write_text(rendered)
    print(
        json.dumps(
            {
                "report": str(destination),
                "cells": len(payload["cells"]),
                "decline_comparisons": len(rows),
                "detected_final_declines": sum(
                    bool(row["detected_final_decline"]) for row in rows
                ),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan", type=Path, default=Path("experiments/local-depth-v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/local-depth-analysis.html")
    )
    arguments = parser.parse_args()
    build_report(arguments.plan, arguments.output)


if __name__ == "__main__":
    main()
