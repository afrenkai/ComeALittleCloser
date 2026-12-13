from pathlib import Path

import numpy as np

from come_a_little_bit_closer.evaluation.local_depth.kernels import (
    block_average,
    evaluate_layer,
    make_context,
    neighbor_gains,
)
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    DepthPlan,
    DepthSplit,
    ScoringContext,
)
from come_a_little_bit_closer.geometry.distances import spherical_vectors


def synthetic_context() -> tuple[DepthPlan, ScoringContext]:
    plan = DepthPlan.model_validate_json(
        Path("experiments/local-depth-v1.json").read_bytes()
    )
    plan = plan.model_copy(update={"neighbors": 2, "ridge_alphas": [1e-9]})
    generator = np.random.default_rng(73)
    training = spherical_vectors(generator.uniform([-60, -160], [60, 160], (60, 2)))
    fresh = spherical_vectors(generator.uniform([-60, -160], [60, 160], (9, 2)))
    split = DepthSplit(
        regime="new-places",
        seed=73,
        training=list(range(60)),
        tuning=[0, 1, 2, 3],
        audit=[4, 5, 6, 7, 8],
        tuning_blocks=["a", "a", "b", "b"],
        audit_blocks=["c", "c", "d", "d", "e"],
        audit_countries=["AA"] * 5,
        excluded_tuning=0,
        excluded_audit=0,
    )
    context = make_context(split, training, fresh, ["AA"] * 60, ["AA"] * 9, plan)
    return plan, context


def test_tied_embeddings_have_zero_expected_neighbor_gain() -> None:
    plan, context = synthetic_context()
    tuning, audit = neighbor_gains(
        np.ones((60, 7)),
        np.ones((9, 7)),
        context,
        plan.neighbors,
        plan.tie_tolerance,
    )
    assert np.allclose(tuning[:, :2], 0, atol=1e-12)
    assert np.allclose(audit[:, :2], 0, atol=1e-12)


def test_oracle_geometry_recovers_probes_and_nearest_neighbors() -> None:
    plan, context = synthetic_context()
    outcomes = evaluate_layer(
        context.training_truth, context.query_truth, context, plan
    )
    assert np.max(np.abs(outcomes.values[:, 1] - context.country_errors[4:])) < 0.01
    assert np.allclose(outcomes.values[:, 3], outcomes.values[:, 5], atol=1e-12)
    assert (
        outcomes.audit_scores["residual_gain_km"]
        > outcomes.audit_scores["permuted_residual_gain_km"]
    )


def test_blocks_have_equal_weight_instead_of_places() -> None:
    values = np.asarray([[1.0], [1.0], [10.0]])
    assert float(block_average(values, ["a", "a", "b"]).mean()) == 5.5
