import numpy as np
from beartype import beartype
from jaxtyping import jaxtyped

from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    AuditOutcomes,
    BlockMatrix,
    CellOutcomes,
    CountryPool,
    DepthPlan,
    DepthSplit,
    FreshTruth,
    OutcomeMatrix,
    QueryFeatures,
    RidgeFit,
    ScoringContext,
    TrainingFeatures,
    TrainingTruth,
    TuningFeatures,
    TuningOutcomes,
)
from come_a_little_bit_closer.evaluation.probes import (
    angular_errors,
    coordinate_centroid,
    country_predictions,
    unit_predictions,
)
from come_a_little_bit_closer.geometry.schemas import EmbeddingMatrix


@jaxtyped(typechecker=beartype)
def normalize(features: EmbeddingMatrix) -> EmbeddingMatrix:
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite features.")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, np.finfo(np.float64).eps)


@jaxtyped(typechecker=beartype)
def block_average(values: OutcomeMatrix, blocks: list[str]) -> BlockMatrix:
    if len(values) != len(blocks) or not len(blocks):
        raise ValueError("Block aggregation needs aligned nonempty rows.")
    unique = sorted(set(blocks))
    return np.asarray(
        [
            values[np.asarray([block == name for block in blocks])].mean(axis=0)
            for name in unique
        ],
        dtype=np.float64,
    )


@jaxtyped(typechecker=beartype)
def make_context(
    split: DepthSplit,
    training_truth: TrainingTruth,
    fresh_truth: FreshTruth,
    training_codes: list[str],
    fresh_codes: list[str],
    plan: DepthPlan,
) -> ScoringContext:
    training = np.asarray(split.training, dtype=np.int64)
    query_rows = np.asarray(split.tuning + split.audit, dtype=np.int64)
    truth = fresh_truth[query_rows]
    queries_codes = np.asarray([fresh_codes[int(row)] for row in query_rows])
    codes = np.asarray([training_codes[int(row)] for row in training])
    centroid_by_code = {
        code: coordinate_centroid(training_truth[training[codes == code]])
        for code in np.unique(codes)
    }
    centroids = np.asarray([centroid_by_code[code] for code in queries_codes])
    training_centroids = country_predictions(
        training_truth[training],
        codes.tolist(),
        np.arange(len(training), dtype=np.int64),
    )
    country_errors = angular_errors(centroids, truth, plan.geometry.earth_radius_km)
    pools = []
    for code in np.unique(queries_codes):
        rows = np.flatnonzero(queries_codes == code)
        candidates = np.flatnonzero(codes == code)
        if len(candidates) < plan.neighbors:
            raise ValueError("Not enough same-country training candidates.")
        distances = plan.geometry.earth_radius_km * np.arccos(
            np.clip(
                truth[rows] @ training_truth[training[candidates]].T,
                -1.0,
                1.0,
            )
        )
        random = distances.mean(axis=1)
        if np.any(random <= 1e-9):
            raise ValueError("Degenerate same-country random baseline.")
        nearest = np.sort(distances, axis=1)[:, : plan.neighbors].mean(axis=1)
        pools.append(
            CountryPool(
                query_positions=rows,
                training_positions=candidates,
                distances_km=distances,
                random_km=random,
                ceiling_gain=1.0 - nearest / random,
            )
        )
    return ScoringContext(
        split=split,
        training_truth=training_truth[training],
        training_country_codes=codes.tolist(),
        query_truth=truth,
        training_centroids=training_centroids,
        query_centroids=centroids,
        country_errors=country_errors,
        pools=pools,
        tuning_count=len(split.tuning),
        block_positions={
            name: np.flatnonzero(np.asarray(split.audit_blocks) == name)
            for name in sorted(set(split.audit_blocks))
        },
    )


@jaxtyped(typechecker=beartype)
def neighbor_gains(
    training: TrainingFeatures,
    queries: QueryFeatures,
    context: ScoringContext,
    neighbors: int,
    tie_tolerance: float,
) -> tuple[TuningOutcomes, AuditOutcomes]:
    raw_training, raw_queries = normalize(training), normalize(queries)
    mean = raw_training.mean(axis=0)
    centered_training = normalize(raw_training - mean)
    centered_queries = normalize(raw_queries - mean)
    gains = np.empty((len(queries), 3), dtype=np.float64)
    for pool in context.pools:
        candidates = pool.training_positions
        rows = pool.query_positions
        for column, database, query in [
            (0, raw_training, raw_queries),
            (1, centered_training, centered_queries),
        ]:
            similarities = query[rows] @ database[candidates].T
            cutoff = np.sort(similarities, axis=1)[:, -neighbors, None]
            strict = similarities > cutoff + tie_tolerance
            tied = np.abs(similarities - cutoff) <= tie_tolerance
            remaining = neighbors - strict.sum(axis=1)
            actual = (
                (pool.distances_km * strict).sum(axis=1)
                + (pool.distances_km * tied).sum(axis=1) * remaining / tied.sum(axis=1)
            ) / neighbors
            gains[rows, column] = 1.0 - actual / pool.random_km
        gains[rows, 2] = pool.ceiling_gain
    return gains[: context.tuning_count], gains[context.tuning_count :]


@jaxtyped(typechecker=beartype)
def fit_probes(
    training: TrainingFeatures,
    tuning: TuningFeatures,
    context: ScoringContext,
    plan: DepthPlan,
) -> RidgeFit:
    residual = context.training_truth - context.training_centroids
    permuted = residual.copy()
    generator = np.random.default_rng(context.split.seed + 1)
    groups: dict[str, list[int]] = {}
    for index, code in enumerate(context.training_country_codes):
        groups.setdefault(code, []).append(index)
    for members in groups.values():
        permuted[members] = residual[generator.permutation(members)]
    targets = np.concatenate([residual, context.training_truth, permuted], axis=1)
    mean = training.mean(axis=0)
    centered = training - mean
    target_mean = np.zeros(9, dtype=np.float64)
    target_mean[3:6] = context.training_truth.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
    rotated = eigenvectors.T @ (centered.T @ (targets - target_mean))
    best_scores = np.full(3, np.inf)
    best_weights = np.empty((training.shape[1], 9), dtype=np.float64)
    alphas: dict[str, float] = {}
    count = context.tuning_count
    fallback = coordinate_centroid(context.training_truth)
    names = ["residual", "sphere", "permuted-residual"]
    for alpha in plan.ridge_alphas:
        weights = eigenvectors @ (
            rotated / (np.maximum(eigenvalues, 0) + alpha)[:, None]
        )
        outputs = (tuning - mean) @ weights + target_mean
        for index, name in enumerate(names):
            raw = outputs[:, index * 3 : (index + 1) * 3]
            if name != "sphere":
                raw = raw + context.query_centroids[:count]
            predicted = unit_predictions(raw, fallback)
            errors = angular_errors(
                predicted, context.query_truth[:count], plan.geometry.earth_radius_km
            )
            score = float(
                block_average(errors[:, None], context.split.tuning_blocks).mean()
            )
            if score < best_scores[index]:
                best_scores[index] = score
                best_weights[:, index * 3 : (index + 1) * 3] = weights[
                    :, index * 3 : (index + 1) * 3
                ]
                alphas[name] = alpha
    return RidgeFit(mean, target_mean, best_weights, alphas)


@jaxtyped(typechecker=beartype)
def evaluate_layer(
    training: TrainingFeatures,
    queries: QueryFeatures,
    context: ScoringContext,
    plan: DepthPlan,
) -> CellOutcomes:
    training, queries = normalize(training), normalize(queries)
    count = context.tuning_count
    fit = fit_probes(training, queries[:count], context, plan)
    outputs = (queries - fit.feature_mean) @ fit.weights + fit.target_mean
    values = np.empty((len(queries), len(plan.metric_names)), dtype=np.float64)
    fallback = coordinate_centroid(context.training_truth)
    for index in range(3):
        raw = outputs[:, index * 3 : (index + 1) * 3]
        if index != 1:
            raw = raw + context.query_centroids
        errors = angular_errors(
            unit_predictions(raw, fallback),
            context.query_truth,
            plan.geometry.earth_radius_km,
        )
        values[:, index] = context.country_errors - errors
    tune_neighbors, audit_neighbors = neighbor_gains(
        training,
        queries,
        context,
        plan.neighbors,
        plan.tie_tolerance,
    )
    values[:, 3:] = np.concatenate([tune_neighbors, audit_neighbors], axis=0)
    tune_scores = block_average(values[:count], context.split.tuning_blocks).mean(
        axis=0
    )
    audit_scores = block_average(values[count:], context.split.audit_blocks).mean(
        axis=0
    )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scoring output.")
    return CellOutcomes(
        values=values[count:],
        tuning_scores={
            name: float(tune_scores[index])
            for index, name in enumerate(plan.metric_names)
        },
        audit_scores={
            name: float(audit_scores[index])
            for index, name in enumerate(plan.metric_names)
        },
        selected_alphas=fit.alphas,
    )
