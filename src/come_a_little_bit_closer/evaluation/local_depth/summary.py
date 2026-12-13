import numpy as np
from beartype import beartype
from jaxtyping import jaxtyped
from pydantic import TypeAdapter

from come_a_little_bit_closer.evaluation.layer_pilot import checksum
from come_a_little_bit_closer.evaluation.local_depth.kernels import block_average
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    AnalysisProgress,
    CellRecord,
    DepthPlan,
    DepthSplit,
    Panel,
)


@jaxtyped(typechecker=beartype)
def panel_summary(
    plan: DepthPlan, model: str, condition: str, split: DepthSplit
) -> Panel:
    root = plan.output_directory / model
    progress = AnalysisProgress.model_validate_json(
        (root / "progress.json").read_bytes()
    )
    if progress.phase != "complete":
        raise ValueError(f"Analysis incomplete: {model}")
    records = []
    for commit in progress.cells:
        path = root / commit.path
        if checksum(path) != commit.sha256:
            raise ValueError("Changed cell while reporting.")
        record = CellRecord.model_validate_json(path.read_bytes())
        if record.condition == condition and record.regime == split.regime:
            records.append(record)
    records.sort(key=lambda record: record.layer)
    if [record.layer for record in records] != list(range(records[0].total_layers)):
        raise ValueError("Layer coverage incomplete.")
    blocks = sorted(set(split.audit_blocks))
    values = []
    for record in records:
        path = root / record.prediction_file
        if checksum(path) != record.prediction_sha256:
            raise ValueError("Changed per-place outcomes.")
        with np.load(path, allow_pickle=False) as predictions:
            assert predictions["audit_indices"].tolist() == split.audit
            values.append(block_average(predictions["values"], split.audit_blocks))
    block_values = np.stack(values)
    means = block_values.mean(axis=1)
    assert np.allclose(
        means,
        np.asarray(
            [
                [record.audit_scores[name] for name in plan.metric_names]
                for record in records
            ]
        ),
        atol=1e-9,
    )
    generator = np.random.default_rng(plan.bootstrap_seed)
    weights = generator.multinomial(
        len(blocks),
        np.full(len(blocks), 1 / len(blocks)),
        size=plan.bootstrap_replicates,
    ) / len(blocks)
    draws = np.einsum("rb,lbm->rlm", weights, block_values, optimize=True)
    point_low, point_high = np.quantile(draws, [0.025, 0.975], axis=0)
    peak_layers = {
        name: int(np.argmax([record.tuning_scores[name] for record in records]))
        for name in plan.metric_names
    }
    radii = []
    drop_lows = []
    drop_highs = []
    for index, name in enumerate(plan.metric_names):
        peak = peak_layers[name]
        difference = means[peak, index] - means[:, index]
        difference_draws = draws[:, peak, index, None] - draws[:, :, index]
        gain_deviation = np.max(
            np.abs(draws[:, :, index] - means[None, :, index]), axis=1
        )
        difference_deviation = np.max(
            np.abs(difference_draws - difference[None]), axis=1
        )
        joint_deviation = np.maximum(gain_deviation, difference_deviation)
        radius = float(
            np.quantile(
                joint_deviation, 1 - plan.family_alpha / plan.simultaneous_families
            )
        )
        radii.append(radius)
        drop_lows.append(difference - radius)
        drop_highs.append(difference + radius)
    return Panel(
        model_id=model,
        condition=condition,
        regime=split.regime,
        records=records,
        blocks=blocks,
        block_values=block_values,
        pointwise_low=point_low,
        pointwise_high=point_high,
        simultaneous_radius=np.asarray(radii),
        peak_layers=peak_layers,
        drop_low=np.stack(drop_lows, axis=1),
        drop_high=np.stack(drop_highs, axis=1),
    )


def all_panels(plan: DepthPlan) -> list[Panel]:
    splits = TypeAdapter(list[DepthSplit]).validate_json(
        (plan.output_directory / "splits.json").read_bytes()
    )
    return [
        panel_summary(plan, model, condition, split)
        for model in plan.model_ids
        for condition in plan.conditions
        for split in splits
    ]


def decline_rows(
    plan: DepthPlan, panels: list[Panel]
) -> list[dict[str, str | int | float | bool | None]]:
    rows: list[dict[str, str | int | float | bool | None]] = []
    for panel in panels:
        means = panel.block_values.mean(axis=1)
        for index in [0, 3]:
            metric = plan.metric_names[index]
            peak = panel.peak_layers[metric]
            peak_positive = bool(
                means[peak, index] - panel.simultaneous_radius[index] > 0
            )
            sustained: int | None = None
            if peak_positive:
                for start in range(
                    peak + 1, len(panel.records) - plan.sustained_layers + 1
                ):
                    if np.all(
                        panel.drop_low[start : start + plan.sustained_layers, index] > 0
                    ):
                        sustained = start
                        break
            final = len(panel.records) - 1
            rows.append(
                {
                    "model": panel.model_id,
                    "condition": panel.condition,
                    "regime": panel.regime,
                    "metric": metric,
                    "tuning_peak_layer": peak,
                    "final_layer": final,
                    "peak_audit_score": float(means[peak, index]),
                    "final_audit_score": float(means[-1, index]),
                    "peak_minus_final": float(means[peak, index] - means[-1, index]),
                    "corrected_drop_ci_low": float(panel.drop_low[-1, index]),
                    "corrected_drop_ci_high": float(panel.drop_high[-1, index]),
                    "peak_above_baseline_corrected": peak_positive,
                    "detected_final_decline": bool(
                        peak_positive and panel.drop_low[-1, index] > 0
                    ),
                    "first_sustained_decline_layer": sustained,
                    "audit_places": panel.records[0].audit_items,
                    "audit_blocks": len(panel.blocks),
                }
            )
    return rows
