from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Bool, Int64
from pydantic import BaseModel, Field

from come_a_little_bit_closer.data.schemas import CityLocation

type CandidateIndices = Int64[np.ndarray, "candidates"]
type RankedIndices = Int64[np.ndarray, "neighbors"]
type StationMask = Bool[np.ndarray, "locations"]
type PromptKind = Literal["located", "no-location"]
type PoolKind = Literal["catalog", "country-balanced"]
type GenrePool = tuple[str, int, CandidateIndices]


class AuditOrigin(BaseModel):
    city: str
    country: str
    country_code: str
    group: Literal["Western", "Other"]
    region: str


class AuditPlan(BaseModel):
    run_id: str
    status: str = "exploratory descriptive audit; not a held-out test"
    model_ids: list[str]
    genres: list[str]
    origins: list[AuditOrigin]
    western_country_codes: list[str]
    neighbors: int = Field(default=10, gt=0)
    balance_replicates: int = Field(default=5, gt=0)
    seed: int = 20261211
    bootstrap_replicates: int = 2000
    device: str = "mps"
    database: Path = Path("data/processed/stations.duckdb")
    embedding_directory: Path = Path("data/processed/embeddings")
    genre_vocabulary: Path = Path("data/musicbrainz-genres.json")
    output_directory: Path = Path("outputs/regional-audit-v1")


class ResolvedOrigin(AuditOrigin):
    location: CityLocation


class AuditCity(CityLocation):
    country_code: str


class AuditCityResponse(BaseModel):
    results: list[AuditCity] = Field(default_factory=list)


class AuditQuery(BaseModel):
    query_id: str
    origin_index: int
    genre: str
    located_prompt: str
    no_location_prompt: str


class AuditMetrics(BaseModel):
    mean_km: float
    oracle_km: float
    regret_km: float
    overlap: float
    same_country: float
    west_share: float
    pool_west_share: float
    oracle_west_share: float


class ScoreRow(AuditMetrics):
    query_id: str
    model_id: str
    prompt: PromptKind
    pool: PoolKind
    replicate: int
    candidate_count: int
    raw_genre_precision: float
    raw_west_share: float
    raw_mean_km: float


class RetrievedStation(BaseModel):
    station_id: str
    name: str
    country: str
    distance_km: float
    similarity: float


class QueryExample(BaseModel):
    query_id: str
    model_id: str
    filtered: list[RetrievedStation]
    unfiltered: list[RetrievedStation]


class ModelScores(BaseModel):
    model_id: str
    plan_sha256: str
    artifact_sha256: str
    checkpoint: str
    revision: str
    source_sha256: str
    started_at: str
    completed_at: str
    max_query_tokens: int
    scores: list[ScoreRow]
    examples: list[QueryExample]


class HemispherePlan(BaseModel):
    status: str
    original_plan: Path
    origin_rule: str
    destination_rule: str
    equator: str
    hemisphere_interpretation: str
    prompt: PromptKind = "located"


class HemisphereScore(BaseModel):
    model_id: str
    query_id: str
    pool: PoolKind
    replicate: int
    north_share: float
    oracle_north_share: float
    pool_north_share: float


class HemisphereResults(BaseModel):
    plan: HemispherePlan
    source_hashes: dict[str, str]
    origin_groups: dict[str, str]
    scores: list[HemisphereScore]


class GenreAuditPlan(BaseModel):
    status: str
    original_plan: Path
    genres: list[str]
    common_genres: list[str]
    matched_count: int
    common_count: int
    replicates: int
    seed: int
    local_radius_km: float
    device: str
    output_directory: Path


class GenreSupply(BaseModel):
    genre: str
    count: int
    countries: int
    north_share: float
    west_share: float


class GenreScore(BaseModel):
    model: str
    origin_index: int
    genre: str
    pool: str
    replicate: int
    count: int
    mean_km: float
    oracle_km: float
    regret_km: float
    random_km: float
    overlap: float
    chance_overlap: float
    adjusted_overlap: float
    distance_skill: float
    raw_genre_precision: float
    north_excess: float
    west_excess: float
    local_count: int


class GenreModelRecord(BaseModel):
    model: str
    plan_sha256: str
    source_hashes: dict[str, str]
    new_encodings: int
    max_query_tokens: int
    started_at: str
    completed_at: str
    supply: list[GenreSupply]
    queries: list[AuditQuery]
    scores: list[GenreScore]


class GenreCountrySummary(BaseModel):
    model: str
    genre: str
    pool: str
    country: str
    metrics: dict[str, float]
