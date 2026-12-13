import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from pydantic import TypeAdapter

from come_a_little_bit_closer.data.genre_matching import GenreMatcher
from come_a_little_bit_closer.evaluation.regional_audit.run import (
    checksum,
    country_balanced_pools,
    ordered_top,
)
from come_a_little_bit_closer.evaluation.regional_audit.schemas import (
    AuditPlan,
    AuditQuery,
    HemispherePlan,
    HemisphereResults,
    HemisphereScore,
    ModelScores,
    ResolvedOrigin,
)
from come_a_little_bit_closer.geometry.distances import (
    cosine_similarities,
    haversine_distances,
)
from come_a_little_bit_closer.geometry.schemas import GeometrySettings
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact
from come_a_little_bit_closer.storage.catalog import StationCatalog


def build_hemisphere_scores(plan_path: Path) -> None:
    supplement = HemispherePlan.model_validate_json(plan_path.read_bytes())
    plan = AuditPlan.model_validate_json(supplement.original_plan.read_bytes())
    directory = plan.output_directory
    origins = TypeAdapter(list[ResolvedOrigin]).validate_json(
        (directory / "origins.json").read_bytes()
    )
    queries = TypeAdapter(list[AuditQuery]).validate_json(
        (directory / "queries.json").read_bytes()
    )
    groups: dict[str, str] = {}
    for country in sorted({origin.country_code for origin in origins}):
        latitudes = [
            origin.location.latitude
            for origin in origins
            if origin.country_code == country
        ]
        assert len({latitude >= 0 for latitude in latitudes}) == 1
        groups[country] = "North" if fmean(latitudes) >= 0 else "South"
    assert groups["AU"] == groups["NZ"] == "South"
    catalog = StationCatalog(plan.database)
    stations = sorted(catalog.stations(), key=lambda station: station.station_id)
    north = np.asarray(
        [station.coordinates.latitude >= 0 for station in stations], dtype=np.bool_
    )
    locations = np.asarray(
        [
            [station.coordinates.latitude, station.coordinates.longitude]
            for station in stations
        ],
        dtype=np.float64,
    )
    matcher = GenreMatcher(plan.genre_vocabulary, stations)
    pools: dict[str, list[tuple[str, int, np.ndarray]]] = {}
    for genre_index, genre in enumerate(plan.genres):
        selection = matcher.resolve(genre, genre)
        eligible = np.flatnonzero(
            [
                any(tag in selection.station_tags for tag in station.genre_tags)
                for station in stations
            ]
        )
        pools[genre] = [("catalog", 0, eligible)] + [
            ("country-balanced", replicate, pool)
            for replicate, pool in enumerate(
                country_balanced_pools(stations, eligible, plan, genre_index)
            )
        ]
    hashes = {
        str(path): checksum(path)
        for path in [
            plan_path,
            supplement.original_plan,
            directory / "origins.json",
            directory / "queries.json",
            Path(__file__),
        ]
    }
    scores: list[HemisphereScore] = []
    for model in plan.model_ids:
        score_path = directory / f"{model}.json"
        vector_path = directory / f"{model}-queries.npy"
        text_path = directory / f"{model}-query-texts.json"
        artifact_path = plan.embedding_directory / f"{model}.npz"
        record = ModelScores.model_validate_json(score_path.read_bytes())
        assert record.plan_sha256 == checksum(supplement.original_plan)
        assert record.artifact_sha256 == checksum(artifact_path)
        assert record.source_sha256 == catalog.stats().source_sha256
        for path in [score_path, vector_path, text_path, artifact_path]:
            hashes[str(path)] = checksum(path)
        artifact = EmbeddingArtifact(artifact_path)
        documents = artifact.select([station.station_id for station in stations])
        vectors = np.load(vector_path, allow_pickle=False)
        texts = json.loads(text_path.read_text())
        text_positions = {text: index for index, text in enumerate(texts)}
        original_rows = {
            (row.query_id, row.pool, row.replicate): row
            for row in record.scores
            if row.prompt == supplement.prompt
        }
        for query in queries:
            origin = origins[query.origin_index]
            distances = haversine_distances(
                np.asarray(
                    [origin.location.latitude, origin.location.longitude],
                    dtype=np.float64,
                ),
                locations,
                GeometrySettings(),
            )
            similarities = cosine_similarities(
                vectors[text_positions[query.located_prompt]], documents
            )
            for pool_kind, replicate, candidates in pools[query.genre]:
                chosen = ordered_top(similarities, candidates, plan.neighbors, True)
                oracle = ordered_top(distances, candidates, plan.neighbors, False)
                original = original_rows[(query.query_id, pool_kind, replicate)]
                assert abs(float(distances[chosen].mean()) - original.mean_km) < 1e-7
                assert abs(float(distances[oracle].mean()) - original.oracle_km) < 1e-7
                scores.append(
                    HemisphereScore(
                        model_id=model,
                        query_id=query.query_id,
                        pool=pool_kind,
                        replicate=replicate,
                        north_share=float(north[chosen].mean()),
                        oracle_north_share=float(north[oracle].mean()),
                        pool_north_share=float(north[candidates].mean()),
                    )
                )
        print(f"Verified original rankings and hemisphere scores: {model}", flush=True)
    result = HemisphereResults(
        plan=supplement, source_hashes=hashes, origin_groups=groups, scores=scores
    )
    (directory / "hemisphere-scores.json").write_text(result.model_dump_json())
    print(f"Published {len(scores)} hemisphere scores", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    arguments = parser.parse_args()
    build_hemisphere_scores(arguments.plan)


if __name__ == "__main__":
    main()
