from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from come_a_little_bit_closer.data.schemas import Place, PlaceCondition
from come_a_little_bit_closer.evaluation.layer_pilot_schemas import PilotParity


class ExtractionPlan(BaseModel):
    purpose: str
    model_ids: list[str]
    archive_path: Path
    country_info_path: Path
    source_urls: dict[str, str]
    source_sha256: dict[str, str]
    sample_size: int = Field(gt=0)
    sample_seed: int
    conditions: list[PlaceCondition]
    device: Literal["mps"]
    max_length: int = Field(gt=1)
    batch_size: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    minimum_parity_cosine: float
    output_directory: Path


class PlaceSample(BaseModel):
    plan_sha256: str
    source_items: int
    eligible_items: int
    countries: int
    created_at: str
    places: list[Place]


class ChunkRecord(BaseModel):
    condition: PlaceCondition
    start: int
    stop: int
    path: str
    sha256: str
    layers: int
    hidden: int
    bytes: int
    extraction_seconds: float
    maximum_tokens: int
    parity: PilotParity


class ModelProgress(BaseModel):
    model_id: str
    checkpoint: str
    revision: str
    native_pooling: str = "pending"
    plan_sha256: str
    sample_sha256: str
    code_sha256: dict[str, str]
    versions: dict[str, str]
    started_at: str
    updated_at: str
    phase: str
    chunks: list[ChunkRecord] = Field(default_factory=list)


class RunEvent(BaseModel):
    timestamp: str
    model_id: str
    action: str
    completed_chunks: int
    process_id: int


class PauseRequest(BaseModel):
    requested: bool = False
