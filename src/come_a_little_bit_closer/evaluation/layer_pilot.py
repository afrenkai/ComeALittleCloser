import argparse
import gc
import hashlib
import json
import resource
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter
from typing import cast

import numpy as np
import sentence_transformers
import torch
import transformers
from beartype import beartype
from jaxtyping import jaxtyped
from pydantic import TypeAdapter
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import (
    Normalize,
    Pooling,
    Transformer,
)
from sentence_transformers.util import batch_to_device

from come_a_little_bit_closer.evaluation.layer_pilot_schemas import (
    LayerPilotPlan,
    LayerPilotResult,
    PilotFeatures,
    PilotMemory,
    PilotParity,
    PilotTiming,
)
from come_a_little_bit_closer.evaluation.regional_audit.schemas import ResolvedOrigin
from come_a_little_bit_closer.geometry.schemas import EmbeddingMatrix
from come_a_little_bit_closer.models.catalog import find_model
from come_a_little_bit_closer.models.encoder import normalize_vectors
from come_a_little_bit_closer.models.hidden_states import (
    LayerExtractor,
    last_token_pool,
    mean_pool,
)
from come_a_little_bit_closer.models.layer_catalog import find_layer_model
from come_a_little_bit_closer.models.layer_schemas import (
    HiddenStates,
    PooledStates,
    TokenMask,
)


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class MemorySampler:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.finished = Event()
        self.allocated = 0
        self.driver = 0
        self.thread = Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.finished.is_set():
            self.allocated = max(self.allocated, torch.mps.current_allocated_memory())
            self.driver = max(self.driver, torch.mps.driver_allocated_memory())
            self.finished.wait(self.seconds)

    def start(self) -> None:
        self.thread.start()

    def finish(self) -> PilotMemory:
        self.finished.set()
        self.thread.join()
        return PilotMemory(
            sampled_peak_mps_allocated_bytes=self.allocated,
            sampled_peak_mps_driver_bytes=self.driver,
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            recommended_mps_bytes=torch.mps.recommended_max_memory(),
            poll_seconds=self.seconds,
        )


class NativeLayerExtractor:
    def __init__(self, model_id: str, plan: LayerPilotPlan) -> None:
        spec = find_model(model_id)
        self.device = plan.device
        self.model = SentenceTransformer(
            spec.checkpoint,
            revision=spec.revision,
            device=plan.device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float32},
        )
        self.model.max_seq_length = plan.max_length
        assert len(self.model) == 3
        transformer = self.model[0]
        pooling = self.model[1]
        assert isinstance(transformer, Transformer)
        assert isinstance(pooling, Pooling)
        assert isinstance(self.model[2], Normalize)
        assert pooling.pooling_mode in {"cls", "mean", "lasttoken"}
        self.pooling = cast(str, pooling.pooling_mode)
        transformer.model.config.output_hidden_states = True
        self.model.eval()

    @jaxtyped(typechecker=beartype)
    def pool(self, states: HiddenStates, mask: TokenMask) -> PooledStates:
        if self.pooling == "cls":
            return states[:, 0]
        if self.pooling == "mean":
            return mean_pool(states, mask)
        return last_token_pool(states, mask)

    @jaxtyped(typechecker=beartype)
    def extract(
        self, texts: list[str], batch_size: int
    ) -> tuple[PilotFeatures, EmbeddingMatrix]:
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        features: PilotFeatures | None = None
        native: EmbeddingMatrix | None = None
        for start in range(0, len(order), batch_size):
            positions = order[start : start + batch_size]
            inputs = batch_to_device(
                self.model.preprocess([texts[index] for index in positions], prompt=""),
                self.device,
            )
            with torch.inference_mode():
                outputs = self.model(inputs)
                states = cast(tuple[HiddenStates, ...], outputs["all_layer_embeddings"])
                mask = cast(torch.Tensor, outputs["attention_mask"]).bool()
                pooled = torch.stack([self.pool(state, mask) for state in states])
                sentence_vectors = cast(torch.Tensor, outputs["sentence_embedding"])
            values = pooled.cpu().numpy()
            final = sentence_vectors.cpu().numpy().astype(np.float64)
            if features is None:
                features = np.empty(
                    (len(states), len(texts), values.shape[2]), dtype=np.float32
                )
                native = np.empty((len(texts), final.shape[1]), dtype=np.float64)
            features[:, positions] = values
            assert native is not None
            native[positions] = final
        assert features is not None and native is not None
        assert np.isfinite(features).all() and np.isfinite(native).all()
        return features, normalize_vectors(native)


@jaxtyped(typechecker=beartype)
def parity(left: EmbeddingMatrix, right: EmbeddingMatrix) -> PilotParity:
    left = normalize_vectors(left)
    right = normalize_vectors(right)
    cosines = np.sum(left * right, axis=1)
    return PilotParity(
        minimum_cosine=float(cosines.min()),
        mean_cosine=float(cosines.mean()),
        maximum_absolute_difference=float(np.abs(left - right).max()),
    )


def run_pilot(plan_path: Path, model_id: str) -> None:
    plan = LayerPilotPlan.model_validate_json(plan_path.read_bytes())
    assert sys.platform == "darwin" and plan.device == "mps"
    assert torch.backends.mps.is_available()
    assert model_id in plan.model_ids
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    plan_hash = checksum(plan_path)
    plan_copy = plan.output_directory / "plan.json"
    if plan_copy.exists():
        assert checksum(plan_copy) == plan_hash
    else:
        plan_copy.write_bytes(plan_path.read_bytes())
    destination = plan.output_directory / f"{model_id}.json"
    if destination.exists():
        record = LayerPilotResult.model_validate_json(destination.read_bytes())
        assert record.plan_sha256 == plan_hash
        print(f"Already complete: {model_id}", flush=True)
        return
    started = datetime.now(UTC).isoformat()
    origins = TypeAdapter(list[ResolvedOrigin]).validate_json(
        plan.origins_path.read_bytes()
    )
    texts = [origin.location.name for origin in origins] + [
        ", ".join(dict.fromkeys([origin.location.name, origin.location.country]))
        for origin in origins
    ]
    assert len(texts) == len(set(texts))
    unique_text_count = len(texts)
    texts = texts * plan.input_repetitions
    text_path = plan.output_directory / "texts.json"
    if text_path.exists():
        assert json.loads(text_path.read_text()) == texts
    else:
        text_path.write_text(json.dumps(texts, ensure_ascii=False, indent=2))
    sampler = MemorySampler(plan.memory_poll_seconds)
    sampler.start()
    load_start = perf_counter()
    extractor = NativeLayerExtractor(model_id, plan)
    torch.mps.synchronize()
    load_seconds = perf_counter() - load_start
    print(
        f"{model_id}: native pooling={extractor.pooling}; "
        f"loaded in {load_seconds:.2f}s",
        flush=True,
    )
    tokenized = extractor.model.tokenizer(texts, truncation=False, padding=False)
    maximum_tokens = max(len(token_ids) for token_ids in tokenized["input_ids"])
    assert maximum_tokens <= plan.max_length
    extractor.extract(texts[: plan.warmup_items], plan.batch_sizes[0])
    torch.mps.synchronize()
    timings: list[PilotTiming] = []
    features: PilotFeatures | None = None
    reference: EmbeddingMatrix | None = None
    for batch_size in plan.batch_sizes:
        durations = []
        for repetition in range(plan.repeats):
            torch.mps.synchronize()
            start = perf_counter()
            features, reference = extractor.extract(texts, batch_size)
            torch.mps.synchronize()
            durations.append(perf_counter() - start)
        duration = median(durations)
        timings.append(
            PilotTiming(
                batch_size=batch_size,
                seconds=durations,
                median_seconds=duration,
                items_per_second=len(texts) / duration,
            )
        )
        print(
            f"{model_id}: batch {batch_size}, median {duration:.3f}s, "
            f"{len(texts)/duration:.1f} places/s",
            flush=True,
        )
    assert features is not None and reference is not None
    native_parity = parity(features[-1].astype(np.float64), reference)
    stored = features.astype(np.float16)
    assert np.isfinite(stored).all()
    stored_parity = parity(stored[-1].astype(np.float64), reference)
    np.save(plan.output_directory / f"{model_id}-native-layers.npy", stored)
    encoded_reference = np.asarray(
        extractor.model.encode(
            texts,
            prompt="",
            batch_size=plan.batch_sizes[0],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float64,
    )
    encode_parity = parity(reference, encoded_reference)
    cpu_reference = np.asarray(
        extractor.model.encode(
            texts[: plan.parity_items],
            prompt="",
            batch_size=plan.parity_items,
            device="cpu",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float64,
    )
    cpu_parity = parity(reference[: plan.parity_items], cpu_reference)
    pooling = extractor.pooling
    layers, items, hidden = features.shape
    del extractor
    gc.collect()
    torch.mps.empty_cache()
    legacy_start = perf_counter()
    legacy = LayerExtractor(
        find_layer_model(plan.layer_model_ids[model_id]), plan.device, plan.max_length
    )
    torch.mps.synchronize()
    legacy.extract(texts[: plan.warmup_items], plan.batch_sizes[0])
    torch.mps.synchronize()
    legacy_start = perf_counter()
    legacy_features = legacy.extract(texts, plan.batch_sizes[0])
    torch.mps.synchronize()
    legacy_seconds = perf_counter() - legacy_start
    legacy_parity = {
        name: parity(values[-1].astype(np.float64), reference)
        for name, values in legacy_features.items()
    }
    memory = sampler.finish()
    minimum_native = min(
        native_parity.minimum_cosine,
        stored_parity.minimum_cosine,
        encode_parity.minimum_cosine,
        cpu_parity.minimum_cosine,
    )
    assert native_parity.minimum_cosine >= plan.minimum_parity_cosine
    assert encode_parity.minimum_cosine >= plan.minimum_parity_cosine
    best = min(timings, key=lambda timing: timing.median_seconds)
    spec = find_model(model_id)
    assert spec.revision is not None
    sources = [
        plan_path,
        plan.origins_path,
        text_path,
        Path(__file__),
        Path(__file__).with_name("layer_pilot_schemas.py"),
        Path("src/come_a_little_bit_closer/models/hidden_states.py"),
    ]
    record = LayerPilotResult(
        model_id=model_id,
        checkpoint=spec.checkpoint,
        revision=spec.revision,
        plan_sha256=plan_hash,
        sources={str(path): checksum(path) for path in sources},
        versions={
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
        },
        started_at=started,
        completed_at=datetime.now(UTC).isoformat(),
        device=plan.device,
        item_count=items,
        input_description=(
            f"{unique_text_count} unique name/name-country strings from 48 "
            f"previously observed cities, repeated {plan.input_repetitions} times; "
            "unprefixed engineering workload, not a held-out geographic test"
        ),
        input_max_tokens=maximum_tokens,
        layers_including_input=layers,
        hidden_dimensions=hidden,
        native_pooling=pooling,
        native_model_load_seconds=load_seconds,
        timings=timings,
        memory=memory,
        native_pipeline_parity=encode_parity,
        stored_float16_parity=stored_parity,
        cpu_mps_parity=cpu_parity,
        native_parity_passed=minimum_native >= plan.minimum_parity_cosine,
        legacy_research_extraction_seconds=legacy_seconds,
        legacy_pooling_parity=legacy_parity,
        projected_extraction_seconds={
            count: count / len(texts) * best.median_seconds
            for count in plan.projected_items
        },
        projected_float16_bytes={
            count: layers * count * hidden * 2 for count in plan.projected_items
        },
    )
    destination.write_text(record.model_dump_json(indent=2))
    print(
        f"COMPLETE {model_id}; native parity={record.native_parity_passed}; "
        f"legacy={legacy_parity}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", required=True)
    arguments = parser.parse_args()
    run_pilot(arguments.plan, arguments.model)


if __name__ == "__main__":
    main()
