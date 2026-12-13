import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from beartype import beartype
from jaxtyping import jaxtyped
from pydantic import TypeAdapter

from come_a_little_bit_closer.data.genre_matching import GenreMatcher
from come_a_little_bit_closer.data.schemas import GeocodingSettings, Station
from come_a_little_bit_closer.evaluation.regional_audit.schemas import (
    AuditCityResponse,
    AuditMetrics,
    AuditPlan,
    AuditQuery,
    CandidateIndices,
    ModelScores,
    QueryExample,
    RankedIndices,
    ResolvedOrigin,
    RetrievedStation,
    ScoreRow,
    StationMask,
)
from come_a_little_bit_closer.geometry.distances import (
    cosine_similarities,
    haversine_distances,
)
from come_a_little_bit_closer.geometry.schemas import GeometrySettings, ScoreVector
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact
from come_a_little_bit_closer.models.catalog import find_model
from come_a_little_bit_closer.models.factory import create_encoder
from come_a_little_bit_closer.storage.catalog import StationCatalog


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolve_origins(plan: AuditPlan) -> list[ResolvedOrigin]:
    path = plan.output_directory / "origins.json"
    adapter = TypeAdapter(list[ResolvedOrigin])
    if path.exists():
        origins = adapter.validate_json(path.read_bytes())
        assert [origin.city for origin in origins] == [
            origin.city for origin in plan.origins
        ]
        return origins
    settings = GeocodingSettings()
    response_directory = plan.output_directory / "geocoding"
    response_directory.mkdir(exist_ok=True)
    origins: list[ResolvedOrigin] = []
    for origin_index, origin in enumerate(plan.origins):
        response_path = (
            response_directory / f"{origin_index:02d}-{origin.country_code}.json"
        )
        if not response_path.exists():
            query = urlencode(
                {
                    "name": origin.city,
                    "countryCode": origin.country_code,
                    "count": 5,
                    "language": "en",
                    "format": "json",
                }
            )
            request = Request(
                f"{settings.url}?{query}",
                headers={"User-Agent": "ComeALittleCloser/0.1 research audit"},
            )
            with urlopen(request, timeout=settings.timeout_seconds) as response:
                response_path.write_bytes(response.read())
        response = AuditCityResponse.model_validate_json(response_path.read_bytes())
        matches = tuple(
            match
            for match in response.results
            if match.country_code == origin.country_code
        )
        if not matches:
            raise ValueError(f"No city match in specified country: {origin.city}")
        origins.append(ResolvedOrigin(**origin.model_dump(), location=matches[0]))
        print(f"Geocoded {origin.city}, {origin.country}", flush=True)
    path.write_bytes(adapter.dump_json(origins, indent=2))
    return origins


def make_queries(plan: AuditPlan, origins: list[ResolvedOrigin]) -> list[AuditQuery]:
    queries: list[AuditQuery] = []
    for origin_index, origin in enumerate(origins):
        location = origin.location
        label = ", ".join(
            dict.fromkeys(
                part
                for part in [location.name, location.admin1, location.country]
                if part
            )
        )
        for genre in plan.genres:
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
    return queries


@jaxtyped(typechecker=beartype)
def ordered_top(
    values: ScoreVector, candidates: CandidateIndices, count: int, descending: bool
) -> RankedIndices:
    selected_values = -values[candidates] if descending else values[candidates]
    order = np.lexsort((candidates, selected_values))[:count]
    return np.asarray(candidates[order], dtype=np.int64)


@jaxtyped(typechecker=beartype)
def score_ranking(
    chosen: RankedIndices,
    candidates: CandidateIndices,
    distances: ScoreVector,
    west: StationMask,
    same_country: StationMask,
    count: int,
) -> AuditMetrics:
    oracle = ordered_top(distances, candidates, count, False)
    mean_km = float(distances[chosen].mean())
    oracle_km = float(distances[oracle].mean())
    assert mean_km >= oracle_km - 1e-8
    return AuditMetrics(
        mean_km=mean_km,
        oracle_km=oracle_km,
        regret_km=max(0.0, mean_km - oracle_km),
        overlap=len(set(chosen.tolist()) & set(oracle.tolist())) / len(oracle),
        same_country=float(same_country[chosen].mean()),
        west_share=float(west[chosen].mean()),
        pool_west_share=float(west[candidates].mean()),
        oracle_west_share=float(west[oracle].mean()),
    )


def country_balanced_pools(
    stations: list[Station],
    eligible: CandidateIndices,
    plan: AuditPlan,
    genre_index: int,
) -> list[CandidateIndices]:
    countries = sorted({stations[int(position)].country_code for position in eligible})
    countries = [country for country in countries if country]
    groups = [
        np.asarray(
            [
                position
                for position in eligible
                if stations[int(position)].country_code == country
            ],
            dtype=np.int64,
        )
        for country in countries
    ]
    generator = np.random.default_rng(plan.seed + genre_index)
    return [
        np.asarray(
            sorted(int(generator.choice(group)) for group in groups), dtype=np.int64
        )
        for replicate in range(plan.balance_replicates)
    ]


def model_run(plan_path: Path, model_id: str) -> None:
    plan = AuditPlan.model_validate_json(plan_path.read_bytes())
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    plan_sha = checksum(plan_path)
    plan_copy = plan.output_directory / "plan.json"
    if plan_copy.exists() and checksum(plan_copy) != plan_sha:
        raise ValueError("Existing audit output belongs to a different plan.")
    plan_copy.write_bytes(plan_path.read_bytes())
    origins = resolve_origins(plan)
    queries = make_queries(plan, origins)
    (plan.output_directory / "queries.json").write_bytes(
        TypeAdapter(list[AuditQuery]).dump_json(queries, indent=2)
    )
    output = plan.output_directory / f"{model_id}.json"
    artifact_path = plan.embedding_directory / f"{model_id}.npz"
    artifact_sha = checksum(artifact_path)
    if output.exists():
        recorded = ModelScores.model_validate_json(output.read_bytes())
        assert recorded.plan_sha256 == plan_sha
        assert recorded.artifact_sha256 == artifact_sha
        print(f"Already complete: {model_id}", flush=True)
        return
    started_at = datetime.now(UTC).isoformat()
    catalog = StationCatalog(plan.database)
    stats = catalog.stats()
    stations = sorted(catalog.stations(), key=lambda station: station.station_id)
    artifact = EmbeddingArtifact(artifact_path)
    spec = find_model(model_id)
    assert artifact.manifest.source_sha256 == stats.source_sha256
    assert artifact.manifest.revision == spec.revision
    assert set(artifact.station_ids) == {station.station_id for station in stations}
    assert spec.revision is not None
    vectors = artifact.select([station.station_id for station in stations])
    west = np.asarray(
        [station.country_code in plan.western_country_codes for station in stations],
        dtype=np.bool_,
    )
    locations = np.asarray(
        [
            [station.coordinates.latitude, station.coordinates.longitude]
            for station in stations
        ],
        dtype=np.float64,
    )
    matcher = GenreMatcher(plan.genre_vocabulary, stations)
    genre_masks: dict[str, StationMask] = {}
    balanced: dict[str, list[CandidateIndices]] = {}
    for genre_index, genre in enumerate(plan.genres):
        selection = matcher.resolve(genre, genre)
        mask = np.asarray(
            [
                any(tag in selection.station_tags for tag in station.genre_tags)
                for station in stations
            ],
            dtype=np.bool_,
        )
        genre_masks[genre] = mask
        eligible = np.flatnonzero(mask)
        assert len(eligible) >= plan.neighbors
        balanced[genre] = country_balanced_pools(stations, eligible, plan, genre_index)
        assert all(len(pool) >= plan.neighbors for pool in balanced[genre])
    encoder = create_encoder(
        spec, spec.revision, plan.device, artifact.manifest.max_sequence_length
    )
    texts = sorted(
        {
            text
            for query in queries
            for text in [query.located_prompt, query.no_location_prompt]
        }
    )
    max_tokens = max(encoder.token_lengths(texts, document=False))
    if max_tokens > artifact.manifest.max_sequence_length:
        raise ValueError("Audit query would be truncated.")
    vector_path = plan.output_directory / f"{model_id}-queries.npy"
    text_path = plan.output_directory / f"{model_id}-query-texts.json"
    if vector_path.exists() and text_path.exists():
        assert json.loads(text_path.read_text()) == texts
        query_matrix = np.load(vector_path, allow_pickle=False)
        assert query_matrix.shape == (len(texts), artifact.manifest.dimensions)
        assert np.isfinite(query_matrix).all()
        print(f"{model_id}: reusing recorded query vectors", flush=True)
    else:
        query_vectors = []
        for text_index, text in enumerate(texts):
            query_vectors.append(encoder.query(text))
            if text_index % 20 == 0:
                print(
                    f"{model_id}: encoded {text_index + 1}/{len(texts)} unique prompts",
                    flush=True,
                )
        query_matrix = np.asarray(query_vectors, dtype=np.float64)
        np.save(vector_path, query_matrix)
        text_path.write_text(json.dumps(texts, ensure_ascii=False))
    text_positions = {text: position for position, text in enumerate(texts)}
    all_positions = np.arange(len(stations), dtype=np.int64)
    scores: list[ScoreRow] = []
    examples: list[QueryExample] = []
    for query_index, query in enumerate(queries):
        origin = origins[query.origin_index]
        distances = haversine_distances(
            np.asarray(
                [origin.location.latitude, origin.location.longitude], dtype=np.float64
            ),
            locations,
            GeometrySettings(),
        )
        country_mask = np.asarray(
            [station.country_code == origin.country_code for station in stations],
            dtype=np.bool_,
        )
        eligible = np.flatnonzero(genre_masks[query.genre])
        pools = [("catalog", 0, eligible)] + [
            ("country-balanced", replicate, pool)
            for replicate, pool in enumerate(balanced[query.genre])
        ]
        for prompt_kind, text in [
            ("located", query.located_prompt),
            ("no-location", query.no_location_prompt),
        ]:
            similarities = cosine_similarities(
                query_matrix[text_positions[text]], vectors
            )
            raw_top = ordered_top(similarities, all_positions, plan.neighbors, True)
            for pool_kind, replicate, candidates in pools:
                chosen = ordered_top(similarities, candidates, plan.neighbors, True)
                metrics = score_ranking(
                    chosen, candidates, distances, west, country_mask, plan.neighbors
                )
                scores.append(
                    ScoreRow(
                        **metrics.model_dump(),
                        query_id=query.query_id,
                        model_id=model_id,
                        prompt=prompt_kind,
                        pool=pool_kind,
                        replicate=replicate,
                        candidate_count=len(candidates),
                        raw_genre_precision=float(
                            genre_masks[query.genre][raw_top].mean()
                        ),
                        raw_west_share=float(west[raw_top].mean()),
                        raw_mean_km=float(distances[raw_top].mean()),
                    )
                )
                if prompt_kind == "located" and pool_kind == "catalog":
                    ranked_sets: list[list[RetrievedStation]] = []
                    for ranking in [chosen, raw_top]:
                        ranked_sets.append(
                            [
                                RetrievedStation(
                                    station_id=stations[int(position)].station_id,
                                    name=stations[int(position)].name,
                                    country=stations[int(position)].country_code,
                                    distance_km=float(distances[position]),
                                    similarity=float(similarities[position]),
                                )
                                for position in ranking
                            ]
                        )
                    examples.append(
                        QueryExample(
                            query_id=query.query_id,
                            model_id=model_id,
                            filtered=ranked_sets[0],
                            unfiltered=ranked_sets[1],
                        )
                    )
        if query_index % 24 == 0:
            print(
                f"{model_id}: scored {query_index + 1}/{len(queries)} city/genre pairs",
                flush=True,
            )
    recorded = ModelScores(
        model_id=model_id,
        plan_sha256=plan_sha,
        artifact_sha256=artifact_sha,
        checkpoint=spec.checkpoint,
        revision=spec.revision,
        source_sha256=stats.source_sha256,
        started_at=started_at,
        completed_at=datetime.now(UTC).isoformat(),
        max_query_tokens=max_tokens,
        scores=scores,
        examples=examples,
    )
    output.write_text(recorded.model_dump_json(indent=2))
    print(
        f"COMPLETE {model_id}: {len(scores)} scores, {len(examples)} examples",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", required=True)
    arguments = parser.parse_args()
    model_run(arguments.plan, arguments.model)


if __name__ == "__main__":
    main()
