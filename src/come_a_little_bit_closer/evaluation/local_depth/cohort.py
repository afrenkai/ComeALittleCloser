import argparse
import csv
import io
import unicodedata
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from come_a_little_bit_closer.data.cities import load_country_names, load_places
from come_a_little_bit_closer.data.schemas import Place
from come_a_little_bit_closer.evaluation.layer_pilot import checksum
from come_a_little_bit_closer.evaluation.local_depth.schemas import (
    CohortEvidence,
    CohortPlan,
    FreshRecord,
)
from come_a_little_bit_closer.evaluation.local_layers.run import atomic_bytes, timestamp
from come_a_little_bit_closer.evaluation.local_layers.schemas import PlaceSample
from come_a_little_bit_closer.geometry.schemas import Coordinates


def name_key(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def read_records(archive_path: Path, country_info: Path) -> list[FreshRecord]:
    names = load_country_names(country_info)
    with zipfile.ZipFile(archive_path) as archive:
        text = archive.read(f"{archive_path.stem}.txt").decode("utf-8")
    rows = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    return [
        FreshRecord(
            place=Place(
                place_id=row[0],
                name=row[1],
                country_code=row[8],
                country_name=names.get(row[8], ""),
                population=int(row[14]),
                coordinates=Coordinates(
                    latitude=float(row[4]), longitude=float(row[5])
                ),
            ),
            modification_date=date.fromisoformat(row[18]),
            feature_class=row[6],
            feature_code=row[7],
        )
        for row in rows
        if row
    ]


def prepare_cohort(path: Path) -> None:
    plan = CohortPlan.model_validate_json(path.read_bytes())
    for source, expected in plan.source_sha256.items():
        if checksum(Path(source)) != expected:
            raise ValueError(f"Source checksum mismatch: {source}")
    destination = plan.output_directory / "cohort.json"
    if destination.exists():
        existing = CohortEvidence.model_validate_json(destination.read_bytes())
        if existing.plan_sha256 != checksum(path):
            raise ValueError("Cohort already belongs to another plan.")
        print(f"Cohort already frozen: {existing.selected_count} places.")
        return
    training = PlaceSample.model_validate_json(plan.training_sample.read_bytes())
    reference = [
        place
        for archive in plan.references
        for place in load_places(archive, plan.country_info)
    ] + training.places
    reference_ids = {place.place_id for place in reference}
    reference_names = {name_key(place.name) for place in reference}
    records = read_records(plan.archive, plan.country_info)
    counts = Counter(name_key(record.place.name) for record in records)
    eligible = sorted(
        [
            record
            for record in records
            if plan.minimum_population
            <= record.place.population
            < plan.maximum_population
            and record.modification_date <= plan.latest_modification
            and record.feature_class == plan.feature_class
            and record.feature_code == plan.feature_code
            and record.place.country_name
            and record.place.place_id not in reference_ids
            and name_key(record.place.name) not in reference_names
            and counts[name_key(record.place.name)] == 1
        ],
        key=lambda record: int(record.place.place_id),
    )
    print(f"Fresh eligibility: {len(eligible)} of {len(records)} records.", flush=True)
    if len(eligible) < plan.sample_size:
        raise ValueError("Eligible cohort is smaller than the frozen sample size.")
    indices = np.sort(
        np.random.default_rng(plan.seed).choice(
            len(eligible),
            plan.sample_size,
            replace=False,
        )
    )
    selected = [eligible[int(index)] for index in indices]
    countries = Counter(record.place.country_code for record in selected)
    evidence = CohortEvidence(
        plan_sha256=checksum(path),
        sources=plan.source_sha256,
        preparation_code_sha256=checksum(Path(__file__)),
        source_count=len(records),
        eligible_count=len(eligible),
        selected_count=len(selected),
        countries=len(countries),
        country_counts=dict(sorted(countries.items())),
        selection_rule=(
            "Ordinary P/PPL settlements, 501-999 residents, modification date at or "
            "before 2026-10-31; exclude IDs and normalized names in the "
            "1000/5000/15000 reference archives and training sample; retain "
            "globally unique names in cities500."
        ),
        freshness_basis=(
            "Previously studied bands began at 1000 residents. Stable pre-experiment "
            "modification dates and nonadministrative PPL codes place these "
            "records outside "
            "those bands and administrative exceptions. This relies on GeoNames' last-"
            "modification field and archive-selection contract; original cluster split "
            "manifests were unavailable. Freshness concerns study exposure, "
            "not model pretraining."
        ),
        records=selected,
    )
    plan.output_directory.mkdir(parents=True, exist_ok=True)
    atomic_bytes(destination, evidence.model_dump_json(indent=2).encode())
    sample = PlaceSample(
        plan_sha256=checksum(plan.extraction_plan),
        source_items=len(records),
        eligible_items=len(eligible),
        countries=len(countries),
        created_at=timestamp(),
        places=[record.place for record in selected],
    )
    atomic_bytes(
        plan.output_directory / "places.json", sample.model_dump_json(indent=2).encode()
    )
    print(
        f"FROZEN {len(selected)} places, {len(countries)} countries; "
        "no model scores read."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan", type=Path, default=Path("experiments/local-cohort-v1.json")
    )
    arguments = parser.parse_args()
    prepare_cohort(arguments.plan)


if __name__ == "__main__":
    main()
