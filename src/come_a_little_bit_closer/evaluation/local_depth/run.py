import argparse
import fcntl
import io
import json
import os
import platform
import signal
from pathlib import Path
from time import perf_counter
from types import FrameType

import numpy as np

from come_a_little_bit_closer.evaluation.layer_pilot import checksum
from come_a_little_bit_closer.evaluation.local_depth.kernels import (
    evaluate_layer,
    make_context,
)
from come_a_little_bit_closer.evaluation.local_depth.prepare import (
    prepare_splits,
    samples,
)
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    AnalysisProgress,
    CellCommit,
    CellRecord,
    DepthPlan,
)
from come_a_little_bit_closer.evaluation.local_layers.run import (
    atomic_bytes,
    identity,
    load_progress,
    timestamp,
)
from come_a_little_bit_closer.evaluation.local_layers.schemas import (
    ExtractionPlan,
    ModelProgress,
    PauseRequest,
)
from come_a_little_bit_closer.geometry.distances import spherical_vectors
from come_a_little_bit_closer.geometry.schemas import EmbeddingMatrix


def event(root: Path, model: str, action: str) -> None:
    with (root / "events.jsonl").open("a") as output:
        output.write(
            json.dumps(
                {
                    "at": timestamp(),
                    "pid": os.getpid(),
                    "model": model,
                    "action": action,
                }
            )
            + "\n"
        )
        output.flush()
        os.fsync(output.fileno())


def source_progress(path: Path, model_id: str) -> tuple[Path, ModelProgress]:
    plan = ExtractionPlan.model_validate_json(path.read_bytes())
    root = plan.output_directory / model_id
    record = load_progress(root, identity(path, plan, model_id))
    if record.phase != "complete":
        raise ValueError(f"Feature acquisition incomplete: {root}")
    expected = {
        (condition, start, min(start + plan.chunk_size, plan.sample_size))
        for condition in plan.conditions
        for start in range(0, plan.sample_size, plan.chunk_size)
    }
    actual = {(chunk.condition, chunk.start, chunk.stop) for chunk in record.chunks}
    if actual != expected or len(actual) != len(record.chunks):
        raise ValueError("Feature coverage is incomplete or duplicated.")
    return root, record


def layer_features(
    root: Path, progress: ModelProgress, condition: str, layer: int
) -> EmbeddingMatrix:
    chunks = sorted(
        [chunk for chunk in progress.chunks if chunk.condition == condition],
        key=lambda chunk: chunk.start,
    )
    return np.concatenate(
        [
            np.asarray(
                np.load(root / chunk.path, mmap_mode="r", allow_pickle=False)[layer],
                dtype=np.float64,
            )
            for chunk in chunks
        ],
        axis=0,
    )


def run_analysis(
    plan_path: Path, model_id: str, resume: bool, cell_limit: int | None
) -> None:
    plan = DepthPlan.model_validate_json(plan_path.read_bytes())
    if model_id not in plan.model_ids:
        raise ValueError("Model is outside the fixed scoring plan.")
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    root = plan.output_directory / model_id
    root.mkdir(exist_ok=True)
    pause = plan.output_directory / "PAUSE"
    with (plan.output_directory / "RUN.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another model is being analyzed.") from error
        if resume:
            pause.unlink(missing_ok=True)
        if pause.exists():
            print("Pause pending; use resume.", flush=True)
            return
        splits = prepare_splits(plan, plan_path)
        training_sample, fresh_sample = samples(plan)
        training_root, training = source_progress(plan.training_plan, model_id)
        fresh_root, fresh = source_progress(plan.fresh_plan, model_id)
        sources = [
            plan_path,
            plan.cohort_evidence,
            plan.output_directory / "splits.json",
            training_root / "progress.json",
            fresh_root / "progress.json",
            training_root.parent / "places.json",
            fresh_root.parent / "places.json",
            *sorted(Path(__file__).parent.glob("*.py")),
        ]
        # Report rendering is independent of numerical scoring and may be revised.
        sources = [
            path for path in sources if path.name not in {"report.py", "summary.py"}
        ]
        fingerprints = {str(path): checksum(path) for path in sources}
        fingerprints["numpy"] = np.__version__
        fingerprints["python"] = platform.python_version()
        fingerprints["geometry_source"] = checksum(
            Path("src/come_a_little_bit_closer/geometry/distances.py")
        )
        fingerprints["probe_source"] = checksum(
            Path("src/come_a_little_bit_closer/evaluation/probes.py")
        )
        destination = root / "progress.json"
        progress = AnalysisProgress(
            model_id=model_id,
            identity=fingerprints,
            phase="ready",
            started_at=timestamp(),
            updated_at=timestamp(),
        )
        if destination.exists():
            progress = AnalysisProgress.model_validate_json(destination.read_bytes())
            if progress.identity != fingerprints:
                raise ValueError(
                    "Numerical run identity changed; preserve outputs, use a new plan."
                )
            for commit in progress.cells:
                if checksum(root / commit.path) != commit.sha256:
                    raise ValueError("Completed cell checksum changed.")
                cell = CellRecord.model_validate_json((root / commit.path).read_bytes())
                if checksum(root / cell.prediction_file) != cell.prediction_sha256:
                    raise ValueError("Completed predictions changed.")
        if progress.phase == "complete":
            print(f"{model_id}: already complete; all cells verified.", flush=True)
            return
        truth = spherical_vectors(
            np.asarray(
                [
                    [place.coordinates.latitude, place.coordinates.longitude]
                    for place in training_sample.places
                ],
                dtype=np.float64,
            )
        )
        fresh_truth = spherical_vectors(
            np.asarray(
                [
                    [place.coordinates.latitude, place.coordinates.longitude]
                    for place in fresh_sample.places
                ],
                dtype=np.float64,
            )
        )
        contexts = {
            split.regime: make_context(
                split,
                truth,
                fresh_truth,
                [place.country_code for place in training_sample.places],
                [place.country_code for place in fresh_sample.places],
                plan,
            )
            for split in splits
        }
        request = PauseRequest()

        def request_pause(signum: int, frame: FrameType | None) -> None:
            request.requested = True

        previous_interrupt = signal.signal(signal.SIGINT, request_pause)
        previous_terminate = signal.signal(signal.SIGTERM, request_pause)
        complete = {commit.cell_id for commit in progress.cells}
        layers = training.chunks[0].layers
        if layers != fresh.chunks[0].layers:
            raise ValueError("Feature layer counts differ.")
        written = 0
        try:
            progress.phase = "running"
            event(plan.output_directory, model_id, "started-or-resumed")
            for condition in plan.conditions:
                for layer in range(layers):
                    pending = [
                        regime
                        for regime in plan.regimes
                        if f"{condition}-{regime}-{layer:03d}" not in complete
                    ]
                    if not pending:
                        continue
                    if (
                        request.requested
                        or pause.exists()
                        or (cell_limit is not None and written >= cell_limit)
                    ):
                        progress.phase = "paused"
                        break
                    training_features = layer_features(
                        training_root, training, condition, layer
                    )
                    fresh_features = layer_features(fresh_root, fresh, condition, layer)
                    for regime in pending:
                        if (
                            request.requested
                            or pause.exists()
                            or (cell_limit is not None and written >= cell_limit)
                        ):
                            progress.phase = "paused"
                            break
                        context = contexts[regime]
                        split = context.split
                        cell_id = f"{condition}-{regime}-{layer:03d}"
                        event(plan.output_directory, model_id, f"started:{cell_id}")
                        started = perf_counter()
                        outcomes = evaluate_layer(
                            training_features[np.asarray(split.training)],
                            fresh_features[np.asarray(split.tuning + split.audit)],
                            context,
                            plan,
                        )
                        prediction_file = f"{cell_id}.npz"
                        buffer = io.BytesIO()
                        np.savez_compressed(
                            buffer,
                            values=outcomes.values,
                            country_errors=context.country_errors[
                                context.tuning_count :
                            ],
                            audit_indices=np.asarray(split.audit, dtype=np.int64),
                        )
                        atomic_bytes(root / prediction_file, buffer.getvalue())
                        cell = CellRecord(
                            cell_id=cell_id,
                            condition=condition,
                            regime=regime,
                            layer=layer,
                            total_layers=layers,
                            native_pooling=training.native_pooling,
                            selected_alphas=outcomes.selected_alphas,
                            tuning_scores=outcomes.tuning_scores,
                            audit_scores=outcomes.audit_scores,
                            audit_items=len(split.audit),
                            audit_blocks=len(set(split.audit_blocks)),
                            audit_countries=len(set(split.audit_countries)),
                            prediction_file=prediction_file,
                            prediction_sha256=checksum(root / prediction_file),
                            seconds=perf_counter() - started,
                        )
                        cell_path = root / f"{cell_id}.json"
                        atomic_bytes(cell_path, cell.model_dump_json(indent=2).encode())
                        progress.cells.append(
                            CellCommit(
                                cell_id=cell_id,
                                path=cell_path.name,
                                sha256=checksum(cell_path),
                            )
                        )
                        progress.updated_at = timestamp()
                        atomic_bytes(
                            destination, progress.model_dump_json(indent=2).encode()
                        )
                        event(plan.output_directory, model_id, f"committed:{cell_id}")
                        written += 1
                        total_cells = layers * len(plan.conditions) * len(plan.regimes)
                        print(
                            f"{model_id}: {cell_id}; {len(progress.cells)}/"
                            f"{total_cells} cells; {cell.seconds:.2f}s",
                            flush=True,
                        )
                    if progress.phase == "paused":
                        break
                if progress.phase == "paused":
                    break
            if len(progress.cells) == layers * len(plan.conditions) * len(plan.regimes):
                progress.phase = "complete"
        except BaseException:
            progress.phase = "interrupted"
            raise
        finally:
            progress.updated_at = timestamp()
            atomic_bytes(destination, progress.model_dump_json(indent=2).encode())
            event(plan.output_directory, model_id, progress.phase)
            signal.signal(signal.SIGINT, previous_interrupt)
            signal.signal(signal.SIGTERM, previous_terminate)
        print(
            f"{progress.phase.upper()} {model_id}: {len(progress.cells)} saved cells.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "resume", "pause", "status"])
    parser.add_argument("--model", choices=["qwen3", "e5", "bge-m3"])
    parser.add_argument(
        "--plan", type=Path, default=Path("experiments/local-depth-v1.json")
    )
    parser.add_argument("--cell-limit", type=int)
    arguments = parser.parse_args()
    plan = DepthPlan.model_validate_json(arguments.plan.read_bytes())
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    if arguments.action == "pause":
        atomic_bytes(plan.output_directory / "PAUSE", timestamp().encode())
        print("Pause requested; the active layer/split cell will commit first.")
    elif arguments.action == "status":
        for model in plan.model_ids:
            path = plan.output_directory / model / "progress.json"
            if path.exists():
                progress = AnalysisProgress.model_validate_json(path.read_bytes())
                print(
                    f"{model}: {progress.phase}, {len(progress.cells)} saved cells, "
                    f"{progress.updated_at}"
                )
            else:
                print(f"{model}: not started")
    else:
        if arguments.model is None:
            parser.error("--model is required; models run one at a time.")
        if arguments.cell_limit is not None and arguments.cell_limit <= 0:
            parser.error("--cell-limit must be positive.")
        run_analysis(
            arguments.plan,
            arguments.model,
            arguments.action == "resume",
            arguments.cell_limit,
        )


if __name__ == "__main__":
    main()
