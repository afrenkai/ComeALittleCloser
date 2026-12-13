import argparse
import fcntl
import gc
import os
import signal
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import FrameType

import numpy as np
import sentence_transformers
import torch
import transformers

from come_a_little_bit_closer.data.cities import load_places, place_text
from come_a_little_bit_closer.evaluation.layer_pilot import (
    NativeLayerExtractor,
    checksum,
    parity,
)
from come_a_little_bit_closer.evaluation.layer_pilot_schemas import LayerPilotPlan
from come_a_little_bit_closer.evaluation.local_layers.schemas import (
    ChunkRecord,
    ExtractionPlan,
    ModelProgress,
    PauseRequest,
    PlaceSample,
    RunEvent,
)
from come_a_little_bit_closer.models.catalog import find_model


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def atomic_bytes(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def prepare_sample(plan: ExtractionPlan, plan_path: Path) -> PlaceSample:
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    for source, expected in plan.source_sha256.items():
        if checksum(Path(source)) != expected:
            raise ValueError(f"Source checksum mismatch: {source}")
    frozen = plan.output_directory / "plan.json"
    if frozen.exists() and checksum(frozen) != checksum(plan_path):
        raise ValueError("Output directory belongs to another plan.")
    atomic_bytes(frozen, plan_path.read_bytes())
    destination = plan.output_directory / "places.json"
    if destination.exists():
        sample = PlaceSample.model_validate_json(destination.read_bytes())
        if sample.plan_sha256 != checksum(plan_path):
            raise ValueError("Place sample belongs to another plan.")
        return sample
    places = load_places(plan.archive_path, plan.country_info_path)
    counts = Counter(place_text(place, "name-country") for place in places)
    eligible = [
        place
        for place in places
        if place.country_name and counts[place_text(place, "name-country")] == 1
    ]
    if len(eligible) < plan.sample_size:
        raise ValueError("Not enough uniquely named city-country pairs.")
    positions = np.sort(
        np.random.default_rng(plan.sample_seed).choice(
            len(eligible), plan.sample_size, replace=False
        )
    )
    selected = [eligible[int(position)] for position in positions]
    sample = PlaceSample(
        plan_sha256=checksum(plan_path),
        source_items=len(places),
        eligible_items=len(eligible),
        countries=len({place.country_code for place in selected}),
        created_at=timestamp(),
        places=selected,
    )
    atomic_bytes(destination, sample.model_dump_json(indent=2).encode())
    return sample


def extractor_settings(plan: ExtractionPlan) -> LayerPilotPlan:
    return LayerPilotPlan(
        purpose=plan.purpose,
        origins_path=plan.output_directory / "places.json",
        model_ids=plan.model_ids,
        layer_model_ids={},
        device=plan.device,
        max_length=plan.max_length,
        batch_sizes=[plan.batch_size],
        repeats=1,
        warmup_items=8,
        parity_items=8,
        minimum_parity_cosine=plan.minimum_parity_cosine,
        memory_poll_seconds=0.05,
        projected_items=[],
        output_directory=plan.output_directory,
    )


def identity(plan_path: Path, plan: ExtractionPlan, model_id: str) -> ModelProgress:
    spec = find_model(model_id)
    assert spec.revision is not None
    code_paths = [
        Path(__file__),
        Path(__file__).with_name("schemas.py"),
        Path("src/come_a_little_bit_closer/evaluation/layer_pilot.py"),
        Path("src/come_a_little_bit_closer/evaluation/layer_pilot_schemas.py"),
        Path("src/come_a_little_bit_closer/models/hidden_states.py"),
        Path("src/come_a_little_bit_closer/models/catalog.py"),
        Path("src/come_a_little_bit_closer/data/cities.py"),
    ]
    return ModelProgress(
        model_id=model_id,
        checkpoint=spec.checkpoint,
        revision=spec.revision,
        plan_sha256=checksum(plan_path),
        sample_sha256=checksum(plan.output_directory / "places.json"),
        code_sha256={str(path): checksum(path) for path in code_paths},
        versions={
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "numpy": np.__version__,
        },
        started_at=timestamp(),
        updated_at=timestamp(),
        phase="ready",
    )


def save_progress(root: Path, progress: ModelProgress, action: str) -> None:
    progress.updated_at = timestamp()
    atomic_bytes(root / "progress.json", progress.model_dump_json(indent=2).encode())
    event = RunEvent(
        timestamp=progress.updated_at,
        model_id=progress.model_id,
        action=action,
        completed_chunks=len(progress.chunks),
        process_id=os.getpid(),
    )
    with (root.parent / "events.jsonl").open("a") as log:
        log.write(event.model_dump_json() + "\n")
        log.flush()
        os.fsync(log.fileno())


def load_progress(root: Path, expected: ModelProgress) -> ModelProgress:
    destination = root / "progress.json"
    if not destination.exists():
        return expected
    progress = ModelProgress.model_validate_json(destination.read_bytes())
    fields = {
        "model_id",
        "checkpoint",
        "revision",
        "plan_sha256",
        "sample_sha256",
        "code_sha256",
        "versions",
    }
    if progress.model_dump(include=fields) != expected.model_dump(include=fields):
        raise ValueError(
            "Resume identity changed; preserve this run and use a new plan."
        )
    for record in progress.chunks:
        path = root / record.path
        if checksum(path) != record.sha256:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != (record.layers, record.stop - record.start, record.hidden):
            raise ValueError(f"Checkpoint shape mismatch: {path}")
    return progress


def run_model(
    plan_path: Path,
    plan: ExtractionPlan,
    model_id: str,
    resume: bool,
    chunk_limit: int | None,
) -> None:
    if model_id not in plan.model_ids:
        raise ValueError("Model is outside this plan.")
    root = plan.output_directory / model_id
    root.mkdir(parents=True, exist_ok=True)
    pause_path = plan.output_directory / "PAUSE"
    with (plan.output_directory / "RUN.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another model is running. Pause it first.") from error
        if resume:
            pause_path.unlink(missing_ok=True)
        if pause_path.exists():
            print("Pause requested. Use resume to continue.", flush=True)
            return
        sample = prepare_sample(plan, plan_path)
        progress = load_progress(root, identity(plan_path, plan, model_id))
        if progress.phase == "complete":
            print(f"{model_id}: already complete; checksums verified.", flush=True)
            return
        request = PauseRequest()

        def request_pause(signum: int, frame: FrameType | None) -> None:
            request.requested = True

        previous_interrupt = signal.signal(signal.SIGINT, request_pause)
        previous_terminate = signal.signal(signal.SIGTERM, request_pause)
        extractor: NativeLayerExtractor | None = None
        try:
            progress.phase = "running"
            save_progress(root, progress, "started-or-resumed")
            extractor = NativeLayerExtractor(model_id, extractor_settings(plan))
            progress.native_pooling = extractor.pooling
            complete_keys = {
                (record.condition, record.start, record.stop)
                for record in progress.chunks
            }
            newly_written = 0
            for condition in plan.conditions:
                texts = [place_text(place, condition) for place in sample.places]
                for start in range(0, len(texts), plan.chunk_size):
                    stop = min(start + plan.chunk_size, len(texts))
                    if (condition, start, stop) in complete_keys:
                        continue
                    if (
                        request.requested
                        or pause_path.exists()
                        or (chunk_limit is not None and newly_written >= chunk_limit)
                    ):
                        progress.phase = "paused"
                        save_progress(root, progress, "paused-after-committed-chunk")
                        print(
                            f"PAUSED {model_id}: {len(progress.chunks)} chunks saved.",
                            flush=True,
                        )
                        return
                    batch = texts[start:stop]
                    tokenized = extractor.model.tokenizer(batch, truncation=False)
                    maximum_tokens = max(len(ids) for ids in tokenized["input_ids"])
                    if maximum_tokens > plan.max_length:
                        raise ValueError(
                            "Input would be truncated; freeze a longer plan."
                        )
                    torch.mps.synchronize()
                    started = perf_counter()
                    features, native = extractor.extract(batch, plan.batch_size)
                    torch.mps.synchronize()
                    seconds = perf_counter() - started
                    stored = features.astype(np.float16)
                    agreement = parity(stored[-1].astype(np.float64), native)
                    if not np.isfinite(stored).all() or (
                        agreement.minimum_cosine < plan.minimum_parity_cosine
                    ):
                        raise ValueError("Stored feature parity failed.")
                    filename = f"{condition}-{start:06d}-{stop:06d}.npy"
                    destination = root / filename
                    with tempfile.NamedTemporaryFile(dir=root, delete=False) as handle:
                        temporary = Path(handle.name)
                        np.save(handle, stored, allow_pickle=False)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, destination)
                    record = ChunkRecord(
                        condition=condition,
                        start=start,
                        stop=stop,
                        path=filename,
                        sha256=checksum(destination),
                        layers=stored.shape[0],
                        hidden=stored.shape[2],
                        bytes=destination.stat().st_size,
                        extraction_seconds=seconds,
                        maximum_tokens=maximum_tokens,
                        parity=agreement,
                    )
                    progress.chunks.append(record)
                    save_progress(root, progress, f"committed:{filename}")
                    newly_written += 1
                    print(
                        f"{model_id} {condition}: {stop}/{len(texts)}, "
                        f"{len(progress.chunks)} saved chunks, {seconds:.2f}s",
                        flush=True,
                    )
            progress.phase = "complete"
            save_progress(root, progress, "completed")
            print(f"COMPLETE {model_id}: {len(progress.chunks)} chunks.", flush=True)
        except BaseException:
            progress.phase = "interrupted"
            save_progress(root, progress, "failed-or-interrupted-resumable")
            raise
        finally:
            signal.signal(signal.SIGINT, previous_interrupt)
            signal.signal(signal.SIGTERM, previous_terminate)
            del extractor
            gc.collect()
            torch.mps.empty_cache()


def show_status(plan: ExtractionPlan) -> None:
    print(f"Pause requested: {(plan.output_directory / 'PAUSE').exists()}")
    for model_id in plan.model_ids:
        path = plan.output_directory / model_id / "progress.json"
        if not path.exists():
            print(f"{model_id}: not started")
            continue
        progress = ModelProgress.model_validate_json(path.read_bytes())
        rows = sum(record.stop - record.start for record in progress.chunks)
        total = plan.sample_size * len(plan.conditions)
        print(
            f"{model_id}: {progress.phase}; {rows}/{total} "
            f"strings, {len(progress.chunks)} chunks; updated {progress.updated_at}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resumable native all-layer extraction."
    )
    parser.add_argument("action", choices=["run", "resume", "pause", "status"])
    parser.add_argument(
        "--plan", type=Path, default=Path("experiments/local-layers-v1.json")
    )
    parser.add_argument("--model", choices=["qwen3", "e5", "bge-m3"])
    parser.add_argument("--chunk-limit", type=int)
    arguments = parser.parse_args()
    plan = ExtractionPlan.model_validate_json(arguments.plan.read_bytes())
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    if arguments.action == "status":
        show_status(plan)
    elif arguments.action == "pause":
        atomic_bytes(plan.output_directory / "PAUSE", timestamp().encode())
        print("Pause requested; the active chunk will commit before stopping.")
    else:
        if arguments.model is None:
            parser.error("--model is required; models are run one at a time.")
        if arguments.chunk_limit is not None and arguments.chunk_limit < 1:
            parser.error("--chunk-limit must be positive.")
        run_model(
            arguments.plan,
            plan,
            arguments.model,
            arguments.action == "resume",
            arguments.chunk_limit,
        )


if __name__ == "__main__":
    main()
