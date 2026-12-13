from pathlib import Path

import numpy as np
from jaxtyping import Float32
from pydantic import BaseModel

type PilotFeatures = Float32[np.ndarray, "layers items hidden"]


class LayerPilotPlan(BaseModel):
    purpose: str
    origins_path: Path
    model_ids: list[str]
    input_repetitions: int = 1
    layer_model_ids: dict[str, str]
    device: str
    max_length: int
    batch_sizes: list[int]
    repeats: int
    warmup_items: int
    parity_items: int
    minimum_parity_cosine: float
    memory_poll_seconds: float
    projected_items: list[int]
    output_directory: Path


class PilotTiming(BaseModel):
    batch_size: int
    seconds: list[float]
    median_seconds: float
    items_per_second: float


class PilotMemory(BaseModel):
    sampled_peak_mps_allocated_bytes: int
    sampled_peak_mps_driver_bytes: int
    process_peak_rss_bytes: int
    recommended_mps_bytes: int
    poll_seconds: float


class PilotParity(BaseModel):
    minimum_cosine: float
    mean_cosine: float
    maximum_absolute_difference: float


class LayerPilotResult(BaseModel):
    model_id: str
    checkpoint: str
    revision: str
    plan_sha256: str
    sources: dict[str, str]
    versions: dict[str, str]
    started_at: str
    completed_at: str
    device: str
    item_count: int
    input_description: str
    input_max_tokens: int
    layers_including_input: int
    hidden_dimensions: int
    native_pooling: str
    native_model_load_seconds: float
    timings: list[PilotTiming]
    memory: PilotMemory
    native_pipeline_parity: PilotParity
    stored_float16_parity: PilotParity
    cpu_mps_parity: PilotParity
    native_parity_passed: bool
    legacy_research_extraction_seconds: float
    legacy_pooling_parity: dict[str, PilotParity]
    projected_extraction_seconds: dict[int, float]
    projected_float16_bytes: dict[int, int]
