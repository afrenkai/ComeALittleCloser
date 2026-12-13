from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from come_a_little_bit_closer.evaluation.layer_pilot import checksum
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    DepthPlan,
    DepthSplit,
)
from come_a_little_bit_closer.evaluation.local_layers.run import atomic_bytes
from come_a_little_bit_closer.evaluation.local_layers.schemas import (
    ExtractionPlan,
    PlaceSample,
)
from come_a_little_bit_closer.evaluation.splits import spatial_block


def samples(plan: DepthPlan) -> tuple[PlaceSample, PlaceSample]:
    training = ExtractionPlan.model_validate_json(plan.training_plan.read_bytes())
    fresh = ExtractionPlan.model_validate_json(plan.fresh_plan.read_bytes())
    return (
        PlaceSample.model_validate_json(
            (training.output_directory / "places.json").read_bytes()
        ),
        PlaceSample.model_validate_json(
            (fresh.output_directory / "places.json").read_bytes()
        ),
    )


def prepare_splits(plan: DepthPlan, plan_path: Path) -> list[DepthSplit]:
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    frozen = plan.output_directory / "plan.json"
    if frozen.exists() and checksum(frozen) != checksum(plan_path):
        raise ValueError("Frozen scoring plan changed.")
    atomic_bytes(frozen, plan_path.read_bytes())
    training, fresh = samples(plan)
    training_blocks = [
        spatial_block(
            place.coordinates.latitude, place.coordinates.longitude, plan.block_degrees
        )
        for place in training.places
    ]
    fresh_blocks = [
        spatial_block(
            place.coordinates.latitude, place.coordinates.longitude, plan.block_degrees
        )
        for place in fresh.places
    ]
    splits = []
    for regime in plan.regimes:
        for seed in plan.split_seeds:
            generator = np.random.default_rng(seed)
            fresh_order = generator.permutation(len(fresh.places))
            fresh_boundary = int(len(fresh_order) * plan.fresh_tuning_fraction)
            tuning_pool = {int(index) for index in fresh_order[:fresh_boundary]}
            audit_pool = {int(index) for index in fresh_order[fresh_boundary:]}
            if regime == "new-places":
                fit = list(range(len(training.places)))
                tuning = sorted(tuning_pool)
                audit = sorted(audit_pool)
            else:
                blocks = sorted(set(training_blocks + fresh_blocks))
                shuffled = generator.permutation(len(blocks))
                train_end = int(len(blocks) * plan.train_fraction)
                tune_end = int(
                    len(blocks) * (plan.train_fraction + plan.validation_fraction)
                )
                fit_blocks = {blocks[int(index)] for index in shuffled[:train_end]}
                tune_blocks = {
                    blocks[int(index)] for index in shuffled[train_end:tune_end]
                }
                audit_blocks = {blocks[int(index)] for index in shuffled[tune_end:]}
                fit = [
                    index
                    for index, block in enumerate(training_blocks)
                    if block in fit_blocks
                ]
                tuning = [
                    index
                    for index, block in enumerate(fresh_blocks)
                    if block in tune_blocks and index in tuning_pool
                ]
                audit = [
                    index
                    for index, block in enumerate(fresh_blocks)
                    if block in audit_blocks and index in audit_pool
                ]
                assert not set(fit_blocks) & audit_blocks
                assert not tune_blocks & audit_blocks
            counts = Counter(training.places[index].country_code for index in fit)
            eligible = {
                code
                for code, count in counts.items()
                if count >= plan.minimum_training_country
            }
            qualified_tuning = [
                index
                for index in tuning
                if fresh.places[index].country_code in eligible
            ]
            qualified_audit = [
                index for index in audit if fresh.places[index].country_code in eligible
            ]
            if not qualified_tuning or not qualified_audit:
                raise ValueError("Empty eligible evaluation cohort.")
            splits.append(
                DepthSplit(
                    regime=regime,
                    seed=seed,
                    training=fit,
                    tuning=qualified_tuning,
                    audit=qualified_audit,
                    tuning_blocks=[fresh_blocks[index] for index in qualified_tuning],
                    audit_blocks=[fresh_blocks[index] for index in qualified_audit],
                    audit_countries=[
                        fresh.places[index].country_code for index in qualified_audit
                    ],
                    excluded_tuning=len(tuning) - len(qualified_tuning),
                    excluded_audit=len(audit) - len(qualified_audit),
                )
            )
    destination = plan.output_directory / "splits.json"
    content = TypeAdapter(list[DepthSplit]).dump_json(splits, indent=2)
    if destination.exists() and destination.read_bytes() != content:
        raise ValueError("Frozen split assignments changed.")
    atomic_bytes(destination, content)
    return splits
