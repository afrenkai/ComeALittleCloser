import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from come_a_little_bit_closer.data.genre_matching import GenreMatcher
from come_a_little_bit_closer.evaluation.regional_audit.run import (
    checksum,
    ordered_top,
)
from come_a_little_bit_closer.evaluation.regional_audit.schemas import (
    AuditPlan,
    AuditQuery,
    CandidateIndices,
    GenreAuditPlan,
    GenreModelRecord,
    GenrePool,
    GenreScore,
    GenreSupply,
    ModelScores,
    ResolvedOrigin,
)
from come_a_little_bit_closer.geometry.distances import (
    cosine_similarities,
    haversine_distances,
)
from come_a_little_bit_closer.geometry.schemas import GeometrySettings
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact
from come_a_little_bit_closer.models.catalog import find_model
from come_a_little_bit_closer.models.factory import create_encoder
from come_a_little_bit_closer.storage.catalog import StationCatalog


def genre_run(plan_path: Path, model: str) -> None:
    supplement = GenreAuditPlan.model_validate_json(plan_path.read_bytes())
    plan = AuditPlan.model_validate_json(supplement.original_plan.read_bytes())
    output = supplement.output_directory
    output.mkdir(parents=True, exist_ok=True)
    plan_hash = checksum(plan_path)
    plan_copy = output / "plan.json"
    if plan_copy.exists():
        assert checksum(plan_copy) == plan_hash
    else:
        plan_copy.write_bytes(plan_path.read_bytes())
    destination = output / f"{model}.json"
    if destination.exists():
        record = GenreModelRecord.model_validate_json(destination.read_bytes())
        assert record.plan_sha256 == plan_hash
        print(f"Already complete: {model}", flush=True)
        return
    started = datetime.now(UTC).isoformat()
    origins = TypeAdapter(list[ResolvedOrigin]).validate_json(
        (plan.output_directory / "origins.json").read_bytes()
    )
    original_queries = TypeAdapter(list[AuditQuery]).validate_json(
        (plan.output_directory / "queries.json").read_bytes()
    )
    queries: list[AuditQuery] = []
    for origin_index, origin in enumerate(origins):
        label = ", ".join(
            dict.fromkeys(
                part
                for part in [
                    origin.location.name,
                    origin.location.admin1,
                    origin.location.country,
                ]
                if part
            )
        )
        for genre in supplement.genres:
            request = f"Give me the closest radio station playing {genre}."
            queries.append(
                AuditQuery(
                    query_id=f"{origin_index:02d}-{genre}",
                    origin_index=origin_index,
                    genre=genre,
                    located_prompt=f"I am currently in {label}. {request}",
                    no_location_prompt=request,
                )
            )
    assert {query.located_prompt for query in original_queries} <= {
        query.located_prompt for query in queries
    }
    catalog = StationCatalog(plan.database)
    stations = sorted(catalog.stations(), key=lambda station: station.station_id)
    matcher = GenreMatcher(plan.genre_vocabulary, stations)
    locations = np.asarray(
        [
            [station.coordinates.latitude, station.coordinates.longitude]
            for station in stations
        ],
        dtype=np.float64,
    )
    north = locations[:, 0] >= 0
    west = np.asarray(
        [station.country_code in plan.western_country_codes for station in stations]
    )
    eligible_sets: dict[str, CandidateIndices] = {}
    pools: dict[str, list[GenrePool]] = {}
    supply: list[GenreSupply] = []
    for genre_index, genre in enumerate(supplement.genres):
        tags = matcher.resolve(genre, genre).station_tags
        eligible = np.flatnonzero(
            [any(tag in tags for tag in station.genre_tags) for station in stations]
        )
        eligible_sets[genre] = eligible
        assert len(eligible) >= supplement.matched_count > plan.neighbors
        pools[genre] = [("catalog", 0, eligible)]
        for pool_name, count in [
            ("equal-17", supplement.matched_count),
            ("equal-125", supplement.common_count),
        ]:
            if pool_name == "equal-125" and genre not in supplement.common_genres:
                continue
            assert count <= len(eligible)
            generator = np.random.default_rng(supplement.seed + genre_index)
            pools[genre].extend(
                (
                    pool_name,
                    replicate,
                    np.sort(generator.choice(eligible, count, replace=False)),
                )
                for replicate in range(supplement.replicates)
            )
        supply.append(
            GenreSupply(
                genre=genre,
                count=len(eligible),
                countries=len(
                    {stations[int(position)].country_code for position in eligible}
                ),
                north_share=float(north[eligible].mean()),
                west_share=float(west[eligible].mean()),
            )
        )
    artifact_path = plan.embedding_directory / f"{model}.npz"
    artifact = EmbeddingArtifact(artifact_path)
    original = ModelScores.model_validate_json(
        (plan.output_directory / f"{model}.json").read_bytes()
    )
    assert original.artifact_sha256 == checksum(artifact_path)
    assert original.plan_sha256 == checksum(supplement.original_plan)
    assert (
        original.source_sha256
        == artifact.manifest.source_sha256
        == catalog.stats().source_sha256
    )
    original_scores = {
        row.query_id: row
        for row in original.scores
        if row.pool == "catalog" and row.prompt == "located"
    }
    texts = [query.located_prompt for query in queries]
    vector_path = output / f"{model}-queries.npy"
    text_path = output / f"{model}-query-texts.json"
    spec = find_model(model)
    assert spec.revision == artifact.manifest.revision
    assert spec.revision is not None
    encoder = create_encoder(
        spec, spec.revision, supplement.device, artifact.manifest.max_sequence_length
    )
    maximum_tokens = max(encoder.token_lengths(texts, document=False))
    assert maximum_tokens <= artifact.manifest.max_sequence_length
    if vector_path.exists():
        assert json.loads(text_path.read_text()) == texts
        query_vectors = np.load(vector_path, allow_pickle=False)
    else:
        previous_texts = json.loads(
            (plan.output_directory / f"{model}-query-texts.json").read_text()
        )
        previous_vectors = np.load(
            plan.output_directory / f"{model}-queries.npy", allow_pickle=False
        )
        previous_positions = {text: index for index, text in enumerate(previous_texts)}
        vectors = []
        for text_index, text in enumerate(texts):
            vectors.append(
                previous_vectors[previous_positions[text]]
                if text in previous_positions
                else encoder.query(text)
            )
            if text_index % 48 == 0:
                print(
                    f"{model}: prepared {text_index + 1}/{len(texts)} queries",
                    flush=True,
                )
        query_vectors = np.asarray(vectors, dtype=np.float64)
        np.save(vector_path, query_vectors)
        text_path.write_text(json.dumps(texts, ensure_ascii=False))
    assert query_vectors.shape == (len(queries), artifact.manifest.dimensions)
    assert np.isfinite(query_vectors).all()
    documents = artifact.select([station.station_id for station in stations])
    all_positions = np.arange(len(stations), dtype=np.int64)
    scores: list[GenreScore] = []
    for query_index, query in enumerate(queries):
        origin = origins[query.origin_index]
        distances = haversine_distances(
            np.asarray(
                [origin.location.latitude, origin.location.longitude], dtype=np.float64
            ),
            locations,
            GeometrySettings(),
        )
        similarities = cosine_similarities(query_vectors[query_index], documents)
        raw = ordered_top(similarities, all_positions, plan.neighbors, True)
        genre_precision = (
            len(set(raw.tolist()) & set(eligible_sets[query.genre].tolist()))
            / plan.neighbors
        )
        for pool_kind, replicate, candidates in pools[query.genre]:
            chosen = ordered_top(similarities, candidates, plan.neighbors, True)
            oracle = ordered_top(distances, candidates, plan.neighbors, False)
            mean_km = float(distances[chosen].mean())
            oracle_km = float(distances[oracle].mean())
            random_km = float(distances[candidates].mean())
            assert random_km > oracle_km + 1e-8
            overlap = len(set(chosen.tolist()) & set(oracle.tolist())) / plan.neighbors
            chance = plan.neighbors / len(candidates)
            assert mean_km >= oracle_km - 1e-7
            if pool_kind == "catalog" and query.query_id in original_scores:
                prior = original_scores[query.query_id]
                assert abs(mean_km - prior.mean_km) < 1e-7
                assert abs(oracle_km - prior.oracle_km) < 1e-7
                assert abs(overlap - prior.overlap) < 1e-12
            scores.append(
                GenreScore(
                    model=model,
                    origin_index=query.origin_index,
                    genre=query.genre,
                    pool=pool_kind,
                    replicate=replicate,
                    count=len(candidates),
                    mean_km=mean_km,
                    oracle_km=oracle_km,
                    regret_km=max(0.0, mean_km - oracle_km),
                    random_km=random_km,
                    overlap=overlap,
                    chance_overlap=chance,
                    adjusted_overlap=(overlap - chance) / (1 - chance),
                    distance_skill=(random_km - mean_km) / (random_km - oracle_km),
                    raw_genre_precision=genre_precision,
                    north_excess=float(north[chosen].mean() - north[oracle].mean()),
                    west_excess=float(west[chosen].mean() - west[oracle].mean()),
                    local_count=int(
                        np.count_nonzero(
                            distances[candidates] <= supplement.local_radius_km
                        )
                    ),
                )
            )
    sources = [
        plan_path,
        supplement.original_plan,
        artifact_path,
        vector_path,
        text_path,
        plan.output_directory / "origins.json",
        plan.output_directory / f"{model}.json",
        plan.output_directory / f"{model}-queries.npy",
        Path(__file__),
    ]
    record = GenreModelRecord(
        model=model,
        plan_sha256=plan_hash,
        source_hashes={str(path): checksum(path) for path in sources},
        new_encodings=len(queries) - len(original_queries),
        max_query_tokens=maximum_tokens,
        started_at=started,
        completed_at=datetime.now(UTC).isoformat(),
        supply=supply,
        queries=queries,
        scores=scores,
    )
    destination.write_text(record.model_dump_json())
    print(
        f"COMPLETE {model}: {len(scores)} rows; original catalog rankings verified",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", required=True)
    arguments = parser.parse_args()
    genre_run(arguments.plan, arguments.model)


if __name__ == "__main__":
    main()
