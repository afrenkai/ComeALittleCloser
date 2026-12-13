from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Float64
from pydantic import BaseModel, Field

from come_a_little_bit_closer.data.schemas import Place, PlaceCondition
from come_a_little_bit_closer.evaluation.location_schemas import (
    IndexVector,
    ProbeSettings,
)
from come_a_little_bit_closer.geometry.schemas import EmbeddingMatrix, SpatialMatrix

type Regime = Literal["new-places", "new-blocks"]
type OutcomeMatrix = Float64[np.ndarray, "places metrics"]
type FeatureMean = Float64[np.ndarray, "features"]
type BlockMatrix = Float64[np.ndarray, "blocks metrics"]
type TrainingTruth = Float64[np.ndarray, "training 3"]
type FreshTruth = Float64[np.ndarray, "fresh 3"]
type TrainingFeatures = Float64[np.ndarray, "training features"]
type QueryFeatures = Float64[np.ndarray, "queries features"]
type TuningFeatures = Float64[np.ndarray, "tuning features"]
type TuningOutcomes = Float64[np.ndarray, "tuning metrics"]
type AuditOutcomes = Float64[np.ndarray, "audit metrics"]


class CohortPlan(BaseModel):
    archive: Path
    country_info: Path
    references: list[Path]
    training_sample: Path
    source_sha256: dict[str, str]
    minimum_population: int
    maximum_population: int
    latest_modification: date
    feature_class: str
    feature_code: str
    sample_size: int
    seed: int
    output_directory: Path
    extraction_plan: Path


class FreshRecord(BaseModel):
    place: Place
    modification_date: date
    feature_class: str
    feature_code: str


class CohortEvidence(BaseModel):
    plan_sha256: str
    sources: dict[str, str]
    preparation_code_sha256: str
    source_count: int
    eligible_count: int
    selected_count: int
    countries: int
    country_counts: dict[str, int]
    selection_rule: str
    freshness_basis: str
    records: list[FreshRecord]


class DepthPlan(ProbeSettings):
    experiment_id: str
    model_ids: list[str]
    conditions: list[PlaceCondition]
    regimes: list[Regime]
    training_plan: Path
    fresh_plan: Path
    cohort_evidence: Path
    output_directory: Path
    neighbors: int = Field(gt=0)
    minimum_training_country: int = Field(gt=0)
    fresh_tuning_fraction: float
    simultaneous_families: int
    family_alpha: float
    metric_names: list[str]
    sustained_layers: int
    tie_tolerance: float
    limitations: list[str]


class DepthSplit(BaseModel):
    regime: Regime
    seed: int
    training: list[int]
    tuning: list[int]
    audit: list[int]
    tuning_blocks: list[str]
    audit_blocks: list[str]
    audit_countries: list[str]
    excluded_tuning: int
    excluded_audit: int


class CellRecord(BaseModel):
    cell_id: str
    condition: PlaceCondition
    regime: Regime
    layer: int
    total_layers: int
    native_pooling: str
    selected_alphas: dict[str, float]
    tuning_scores: dict[str, float]
    audit_scores: dict[str, float]
    audit_items: int
    audit_blocks: int
    audit_countries: int
    prediction_file: str
    prediction_sha256: str
    seconds: float


class CellCommit(BaseModel):
    cell_id: str
    path: str
    sha256: str


class AnalysisProgress(BaseModel):
    model_id: str
    identity: dict[str, str]
    phase: str
    started_at: str
    updated_at: str
    cells: list[CellCommit] = Field(default_factory=list)


@dataclass(frozen=True)
class CountryPool:
    query_positions: IndexVector
    training_positions: IndexVector
    distances_km: Float64[np.ndarray, "queries candidates"]
    random_km: Float64[np.ndarray, "queries"]
    ceiling_gain: Float64[np.ndarray, "queries"]


@dataclass(frozen=True)
class ScoringContext:
    split: DepthSplit
    training_truth: SpatialMatrix
    training_country_codes: list[str]
    query_truth: SpatialMatrix
    training_centroids: SpatialMatrix
    query_centroids: SpatialMatrix
    country_errors: Float64[np.ndarray, "places"]
    pools: list[CountryPool]
    tuning_count: int
    block_positions: dict[str, IndexVector]


@dataclass(frozen=True)
class RidgeFit:
    feature_mean: FeatureMean
    target_mean: Float64[np.ndarray, "outputs"]
    weights: Float64[np.ndarray, "features outputs"]
    alphas: dict[str, float]


@dataclass(frozen=True)
class CellOutcomes:
    values: OutcomeMatrix
    tuning_scores: dict[str, float]
    audit_scores: dict[str, float]
    selected_alphas: dict[str, float]


@dataclass(frozen=True)
class Panel:
    model_id: str
    condition: str
    regime: str
    records: list[CellRecord]
    blocks: list[str]
    block_values: Float64[np.ndarray, "layers blocks metrics"]
    pointwise_low: Float64[np.ndarray, "layers metrics"]
    pointwise_high: Float64[np.ndarray, "layers metrics"]
    simultaneous_radius: Float64[np.ndarray, "metrics"]
    peak_layers: dict[str, int]
    drop_low: Float64[np.ndarray, "layers metrics"]
    drop_high: Float64[np.ndarray, "layers metrics"]


@dataclass(frozen=True)
class LayerInputs:
    training: EmbeddingMatrix
    fresh: EmbeddingMatrix
