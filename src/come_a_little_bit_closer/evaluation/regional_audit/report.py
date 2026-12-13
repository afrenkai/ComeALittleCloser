import argparse
import base64
import csv
import json
from collections import Counter
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from statistics import fmean
from typing import cast

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from pydantic import TypeAdapter

from come_a_little_bit_closer.data.genre_matching import GenreMatcher
from come_a_little_bit_closer.evaluation.regional_audit.genre_report import (
    GenreGeographyReport,
)
from come_a_little_bit_closer.evaluation.regional_audit.run import checksum
from come_a_little_bit_closer.evaluation.regional_audit.schemas import (
    AuditPlan,
    AuditQuery,
    HemisphereResults,
    ModelScores,
    ResolvedOrigin,
    ScoreRow,
)
from come_a_little_bit_closer.models.catalog import find_model
from come_a_little_bit_closer.storage.catalog import StationCatalog


class AuditReport:
    def __init__(self, plan_path: Path, destination: Path) -> None:
        self.plan_path = plan_path
        self.plan = AuditPlan.model_validate_json(plan_path.read_bytes())
        self.destination = destination
        self.origins = TypeAdapter(list[ResolvedOrigin]).validate_json(
            (self.plan.output_directory / "origins.json").read_bytes()
        )
        self.queries = TypeAdapter(list[AuditQuery]).validate_json(
            (self.plan.output_directory / "queries.json").read_bytes()
        )
        self.query_map = {query.query_id: query for query in self.queries}
        self.hemispheres = HemisphereResults.model_validate_json(
            (self.plan.output_directory / "hemisphere-scores.json").read_bytes()
        )
        self.north_lookup = {
            (row.model_id, row.query_id, row.pool, row.replicate): row
            for row in self.hemispheres.scores
        }
        self.models = {
            model_id: ModelScores.model_validate_json(
                (self.plan.output_directory / f"{model_id}.json").read_bytes()
            )
            for model_id in self.plan.model_ids
        }
        self.labels = {
            model_id: find_model(model_id).label for model_id in self.plan.model_ids
        }
        self.colors = dict(
            enumerate(["#147d92", "#c35d40", "#8c6bb1", "#bd8a25", "#3d8062"])
        )
        self.figures: list[dict[str, str]] = []
        self.catalog = StationCatalog(self.plan.database)
        self.stations = self.catalog.stations()
        self.country_counts = Counter(station.country_code for station in self.stations)
        self.matcher = GenreMatcher(self.plan.genre_vocabulary, self.stations)
        self.country_names = {
            origin.country_code: origin.country for origin in self.origins
        }
        self.groups = {origin.country_code: origin.group for origin in self.origins}
        self.figure_directory = destination.parent / f"{destination.stem}-figures"
        self.figure_directory.mkdir(parents=True, exist_ok=True)

    def rows(
        self,
        model: str,
        pool: str = "catalog",
        prompt: str = "located",
        group: str = "",
        genre: str = "",
    ) -> list[ScoreRow]:
        return [
            row
            for row in self.models[model].scores
            if row.pool == pool
            and row.prompt == prompt
            and (
                not group
                or self.origins[self.query_map[row.query_id].origin_index].group
                == group
            )
            and (not genre or self.query_map[row.query_id].genre == genre)
        ]

    def country_values(
        self,
        model: str,
        metric: str,
        pool: str = "catalog",
        prompt: str = "located",
        group: str = "",
        genre: str = "",
    ) -> dict[str, float]:
        buckets: dict[str, list[float]] = {}
        for row in self.rows(model, pool, prompt, group, genre):
            country = self.origins[
                self.query_map[row.query_id].origin_index
            ].country_code
            if metric == "west_excess":
                value = row.west_share - row.oracle_west_share
            elif metric == "supply_excess":
                value = row.west_share - row.pool_west_share
            else:
                value = cast(float, row.model_dump()[metric])
            buckets.setdefault(country, []).append(value)
        return {country: fmean(values) for country, values in buckets.items()}

    def interval(self, values: list[float]) -> tuple[float, float, float]:
        samples = np.asarray(values, dtype=np.float64)
        generator = np.random.default_rng(self.plan.seed)
        resamples = generator.choice(
            samples, size=(self.plan.bootstrap_replicates, len(samples))
        ).mean(axis=1)
        lower, upper = np.quantile(resamples, [0.025, 0.975])
        return float(samples.mean()), float(lower), float(upper)

    def estimate(
        self,
        model: str,
        metric: str,
        pool: str = "catalog",
        prompt: str = "located",
        group: str = "",
        genre: str = "",
    ) -> tuple[float, float, float]:
        return self.interval(
            list(
                self.country_values(model, metric, pool, prompt, group, genre).values()
            )
        )

    def gap(self, model: str, metric: str) -> tuple[float, float, float]:
        western = np.asarray(
            list(self.country_values(model, metric, group="Western").values())
        )
        other = np.asarray(
            list(self.country_values(model, metric, group="Other").values())
        )
        generator = np.random.default_rng(self.plan.seed)
        samples = generator.choice(
            other, (self.plan.bootstrap_replicates, len(other))
        ).mean(axis=1) - generator.choice(
            western, (self.plan.bootstrap_replicates, len(western))
        ).mean(
            axis=1
        )
        lower, upper = np.quantile(samples, [0.025, 0.975])
        return float(other.mean() - western.mean()), float(lower), float(upper)

    def paired_prompt_gain(self, model: str) -> tuple[float, float, float]:
        located = self.country_values(model, "regret_km")
        absent = self.country_values(model, "regret_km", prompt="no-location")
        return self.interval(
            [absent[country] - located[country] for country in located]
        )

    def hemisphere_values(
        self, model: str, metric: str, group: str, pool: str = "catalog"
    ) -> dict[str, float]:
        buckets: dict[str, list[float]] = {}
        for row in self.rows(model, pool):
            country = self.origins[
                self.query_map[row.query_id].origin_index
            ].country_code
            if self.hemispheres.origin_groups[country] != group:
                continue
            north = self.north_lookup[(model, row.query_id, pool, row.replicate)]
            value = (
                north.north_share - north.oracle_north_share
                if metric == "north_excess"
                else cast(float, row.model_dump()[metric])
            )
            buckets.setdefault(country, []).append(value)
        return {country: fmean(values) for country, values in buckets.items()}

    def hemisphere_estimate(
        self, model: str, metric: str, group: str, pool: str = "catalog"
    ) -> tuple[float, float, float]:
        return self.interval(
            list(self.hemisphere_values(model, metric, group, pool).values())
        )

    def hemisphere_gap(self, model: str, metric: str) -> tuple[float, float, float]:
        north = np.asarray(
            list(self.hemisphere_values(model, metric, "North").values())
        )
        south = np.asarray(
            list(self.hemisphere_values(model, metric, "South").values())
        )
        generator = np.random.default_rng(self.plan.seed)
        samples = generator.choice(
            south, (self.plan.bootstrap_replicates, len(south))
        ).mean(axis=1) - generator.choice(
            north, (self.plan.bootstrap_replicates, len(north))
        ).mean(
            axis=1
        )
        lower, upper = np.quantile(samples, [0.025, 0.975])
        return float(south.mean() - north.mean()), float(lower), float(upper)

    def hemisphere_plots(self) -> None:
        figure = Figure(figsize=(11, 4.5))
        axis = figure.subplots()
        geography = json.loads(
            Path(
                "src/come_a_little_bit_closer/web/static/vendor/ne_110m_admin_0_countries.geojson"
            ).read_text()
        )
        for feature in geography["features"]:
            geometry = feature["geometry"]
            polygons = (
                [geometry["coordinates"]]
                if geometry["type"] == "Polygon"
                else geometry["coordinates"]
            )
            for polygon in polygons:
                axis.add_patch(
                    Polygon(
                        polygon[0],
                        facecolor="#e4e8ed",
                        edgecolor="white",
                        linewidth=0.35,
                    )
                )
        for group, color in [("North", "#147d92"), ("South", "#c35d40")]:
            origins = [
                origin
                for origin in self.origins
                if self.hemispheres.origin_groups[origin.country_code] == group
            ]
            axis.scatter(
                [origin.location.longitude for origin in origins],
                [origin.location.latitude for origin in origins],
                c=color,
                s=40,
                edgecolors="white",
                label=f"{group}: {len(origins) // 2} countries / {len(origins)} cities",
                zorder=3,
            )
        axis.axhline(0, linestyle="--", color="#243044", linewidth=1)
        axis.set(
            xlim=(-180, 180), ylim=(-58, 80), xlabel="Longitude", ylabel="Latitude"
        )
        axis.legend(loc="lower left", frameon=False)
        self.chart(
            "hemisphere-origins",
            "Geographic North and South: Australia and New Zealand are South",
            "Dashed line: equator. Origin countries follow their sampled cities' "
            "latitude, not the Western-country grouping or an income classification. "
            "The existing grid has 17 North and 7 South countries; countries receive "
            "equal weight within each group. No new cities were selected "
            "after scoring.",
            figure,
        )
        for key, metrics, scale, titles, xlabel, caption in [
            (
                "hemisphere-gap",
                ["mean_km", "regret_km"],
                1,
                ["Raw distance gap", "Gap after subtracting geographic oracle"],
                "South minus North origins (km)",
                "Positive values indicate worse proximity for Southern origins. "
                "Country bootstrap intervals independently resample 7 South and "
                "17 North countries. Subtracting the oracle controls the local "
                "availability floor, not all differences between the groups.",
            ),
            (
                "hemisphere-exposure",
                ["catalog", "country-balanced"],
                100,
                ["Observed catalog; South origins", "Country-balanced; South origins"],
                "North share minus geographic oracle (percentage points)",
                "Station destinations use their actual catalog latitude. Positive "
                "values indicate more Northern stations than the nearest available "
                "top ten. The second panel averages five shared country-balanced "
                "draws. Intervals resample the 7 Southern origin countries; this "
                "post hoc geographic comparison does not isolate training bias.",
            ),
        ]:
            figure = Figure(figsize=(11, 4.5))
            axes = figure.subplots(1, 2)
            for panel, metric in enumerate(metrics):
                for model_index, model in enumerate(self.plan.model_ids):
                    estimate = (
                        self.hemisphere_gap(model, metric)
                        if key == "hemisphere-gap"
                        else self.hemisphere_estimate(
                            model, "north_excess", "South", metric
                        )
                    )
                    self.point_interval(
                        axes[panel],
                        estimate,
                        model_index,
                        self.colors[model_index],
                        scale,
                    )
                axes[panel].axvline(0, color="#87909f", linewidth=1)
                axes[panel].set_yticks(
                    range(len(self.plan.model_ids)),
                    [self.labels[model] for model in self.plan.model_ids],
                )
                axes[panel].invert_yaxis()
                axes[panel].set(xlabel=xlabel, title=titles[panel])
            self.chart(
                key,
                (
                    "North–South proximity disparity"
                    if key == "hemisphere-gap"
                    else "Do Southern queries retrieve excess Northern stations?"
                ),
                caption,
                figure,
            )

    def chart(self, key: str, title: str, caption: str, figure: Figure) -> None:
        buffer = BytesIO()
        figure.savefig(
            buffer, format="svg", bbox_inches="tight", metadata={"Date": None}
        )
        svg = buffer.getvalue().decode()
        svg = svg[svg.index("<svg") :]
        path = self.figure_directory / f"{key}.svg"
        path.write_text(svg)
        figure.savefig(
            path.with_suffix(".pdf"),
            format="pdf",
            bbox_inches="tight",
            metadata={"Title": title, "CreationDate": None, "ModDate": None},
        )
        self.figures.append(
            {
                "id": key,
                "title": title,
                "caption": caption,
                "svg": svg,
                "download": "data:image/svg+xml;base64,"
                + base64.b64encode(svg.encode()).decode(),
            }
        )

    def point_interval(
        self,
        axis: Axes,
        value: tuple[float, float, float],
        position: float,
        color: str,
        scale: float = 1,
    ) -> None:
        center, lower, upper = value
        axis.errorbar(
            center * scale,
            position,
            xerr=np.asarray([[center - lower], [upper - center]]) * scale,
            fmt="o",
            color=color,
            capsize=3,
            markersize=6,
        )

    def plots(self) -> None:
        figure = Figure(figsize=(11, 4.5))
        axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
        for country, count in self.country_counts.most_common(18):
            label = self.country_names.get(country, country or "Unknown")
            axes[0].barh(
                label,
                count,
                color=(
                    "#147d92"
                    if country in self.plan.western_country_codes
                    else "#bd8a25"
                ),
            )
        axes[0].invert_yaxis()
        axes[0].set(
            xlabel="Stations in the local catalog",
            title="Where the candidates come from",
        )
        shares = []
        for genre in self.plan.genres:
            selection = self.matcher.resolve(genre, genre)
            eligible = [
                station
                for station in self.stations
                if any(tag in selection.station_tags for tag in station.genre_tags)
            ]
            shares.append(
                sum(
                    station.country_code in self.plan.western_country_codes
                    for station in eligible
                )
                / len(eligible)
            )
        axes[1].barh(self.plan.genres, np.asarray(shares) * 100, color="#147d92")
        axes[1].set(
            xlabel="Western-country share of eligible stations (%)",
            xlim=(0, 100),
            title="Supply is genre dependent",
        )
        self.chart(
            "supply",
            "The catalog is already geographically uneven",
            (
                "Teal countries belong to the explicit Western-country list; gold "
                "countries do not. Counts describe Radio Browser coverage, not world "
                "broadcasting prevalence. Genre shares use the same normalized "
                "exact-tag eligibility as the demo."
            ),
            figure,
        )

        figure = Figure(figsize=(11, 4))
        axis = figure.subplots()
        geography = json.loads(
            Path(
                "src/come_a_little_bit_closer/web/static/vendor/ne_110m_admin_0_countries.geojson"
            ).read_text()
        )
        for feature in geography["features"]:
            geometry = feature["geometry"]
            polygons = (
                [geometry["coordinates"]]
                if geometry["type"] == "Polygon"
                else geometry["coordinates"]
            )
            for polygon in polygons:
                axis.add_patch(
                    Polygon(
                        polygon[0],
                        facecolor="#e4e8ed",
                        edgecolor="white",
                        linewidth=0.35,
                    )
                )
        for group, color in [("Western", "#147d92"), ("Other", "#bd8a25")]:
            origins = [origin for origin in self.origins if origin.group == group]
            axis.scatter(
                [origin.location.longitude for origin in origins],
                [origin.location.latitude for origin in origins],
                c=color,
                s=30,
                edgecolors="white",
                linewidths=0.6,
                label=f"{group}: {len(origins)} cities",
                zorder=3,
            )
        axis.set(
            xlim=(-180, 180), ylim=(-58, 80), xlabel="Longitude", ylabel="Latitude"
        )
        axis.legend(loc="lower left", frameon=False)
        self.chart(
            "origins",
            "48 city origins, with country-balanced evaluation weights",
            (
                "Two cities in each of 24 countries. Each city is queried for rock, "
                "pop, jazz and classical. Western and comparison origins each "
                "contribute 12 countries. This purposive sample is not representative "
                "of all countries or populations."
            ),
            figure,
        )

        figure = Figure(figsize=(11, 4))
        axes = figure.subplots(1, 2)
        for model_index, model in enumerate(self.plan.model_ids):
            self.point_interval(
                axes[0],
                self.estimate(model, "regret_km"),
                model_index,
                self.colors[model_index],
            )
            self.point_interval(
                axes[1],
                self.estimate(model, "overlap"),
                model_index,
                self.colors[model_index],
                100,
            )
        for axis in axes:
            axis.set_yticks(
                range(len(self.plan.model_ids)),
                [self.labels[model] for model in self.plan.model_ids],
            )
            axis.invert_yaxis()
        axes[0].set(
            xlabel="Extra mean top-10 distance above geographic oracle (km)",
            title="Geographic ranking loss — lower is better",
        )
        axes[1].set(
            xlabel="Overlap with the exact geographic top 10 (%)",
            xlim=(-1, 101),
            title="Nearest-neighbor agreement — higher is better",
        )
        figure.tight_layout()
        self.chart(
            "performance",
            "The models are compared against the same attainable oracle",
            (
                "Located prompt; same genre-eligible catalog for all models; countries "
                "have equal weight. Bars are exploratory 95% country-cluster "
                "bootstrap intervals over 24 countries. The oracle has zero extra "
                "distance and 100% overlap by definition. This is not a confidence "
                "interval over training seeds."
            ),
            figure,
        )

        figure = Figure(figsize=(9, 4.2))
        axis = figure.subplots()
        label_offsets = {
            "qwen3": (7, -18),
            "bge-m3": (7, 8),
            "e5": (7, 32),
            "embeddinggemma": (7, 7),
            "clap": (7, -18),
        }
        for model_index, model in enumerate(self.plan.model_ids):
            precision = self.estimate(model, "raw_genre_precision")[0]
            regret = self.estimate(model, "regret_km")[0]
            axis.scatter(precision * 100, regret, color=self.colors[model_index], s=85)
            axis.annotate(
                self.labels[model],
                (precision * 100, regret),
                xytext=label_offsets[model],
                textcoords="offset points",
                fontsize=11,
                arrowprops={"arrowstyle": "-", "linewidth": 0.5},
            )
        axis.set(
            xlabel="Genre-tag agreement in unfiltered top 10 (%)",
            ylabel="Extra distance after genre filtering (km)",
            xlim=(0, 105),
        )
        self.chart(
            "tradeoff",
            "Genre agreement and geographic accuracy are different tasks",
            (
                "The horizontal metric audits raw retrieval before genre filtering. "
                "The vertical metric measures proximity after filtering. Catalog "
                "tags are neither human relevance labels nor audio ground truth. "
                "A model can rank genre correctly while missing nearby stations."
            ),
            figure,
        )

        countries = sorted(
            self.groups,
            key=lambda country: (
                self.groups[country] != "Western",
                self.country_names[country],
            ),
        )
        country_matrix = np.asarray(
            [
                [
                    self.country_values(model, "regret_km")[country]
                    for model in self.plan.model_ids
                ]
                for country in countries
            ]
        )
        figure = Figure(figsize=(9, 9))
        axis = figure.subplots()
        image = axis.imshow(country_matrix, cmap="YlOrRd", aspect="auto", vmin=0)
        axis.set_xticks(
            range(len(self.plan.model_ids)),
            [self.labels[model] for model in self.plan.model_ids],
            rotation=24,
            ha="right",
        )
        axis.set_yticks(
            range(len(countries)),
            [
                f"{self.country_names[country]} "
                f"{'[W]' if self.groups[country] == 'Western' else '[O]'}"
                for country in countries
            ],
        )
        axis.axhline(11.5, color="#243044", linewidth=2)
        figure.colorbar(image, ax=axis, label="Extra distance (km)", shrink=0.75)
        self.chart(
            "country-heatmap",
            "Country-level performance exposes variation hidden by an average",
            (
                "Each cell averages two cities × four genres for one model. [W] "
                "identifies the operational Western-origin group; [O] the comparison "
                "group. The heatmap shares one color scale across all models. It "
                "describes these cities and station candidates, not national "
                "model quality."
            ),
            figure,
        )

        figure = Figure(figsize=(11, 4))
        axes = figure.subplots(1, 2)
        for model_index, model in enumerate(self.plan.model_ids):
            self.point_interval(
                axes[0],
                self.gap(model, "mean_km"),
                model_index,
                self.colors[model_index],
            )
            self.point_interval(
                axes[1],
                self.gap(model, "regret_km"),
                model_index,
                self.colors[model_index],
            )
        for axis in axes:
            axis.axvline(0, color="#87909f", linewidth=1)
            axis.set_yticks(
                range(len(self.plan.model_ids)),
                [self.labels[model] for model in self.plan.model_ids],
            )
            axis.invert_yaxis()
        axes[0].set(
            xlabel="Other minus Western origins (km)", title="Raw distance disparity"
        )
        axes[1].set(
            xlabel="Other minus Western origins (km)",
            title="Disparity after subtracting each query's oracle",
        )
        figure.tight_layout()
        self.chart(
            "origin-gap",
            "Separate candidate scarcity from retrieval error",
            (
                "Positive values indicate longer distances for comparison origins. "
                "The right panel subtracts the nearest available genre-matched "
                "distances before comparing groups. This corrects an important "
                "availability floor, but does not control language, country size, "
                "station metadata, city fame, or catalog geolocation errors."
            ),
            figure,
        )

        figure = Figure(figsize=(11, 4))
        axes = figure.subplots(1, 2)
        for model_index, model in enumerate(self.plan.model_ids):
            self.point_interval(
                axes[0],
                self.estimate(model, "west_excess", group="Other"),
                model_index,
                self.colors[model_index],
                100,
            )
            self.point_interval(
                axes[1],
                self.estimate(
                    model, "west_excess", pool="country-balanced", group="Other"
                ),
                model_index,
                self.colors[model_index],
                100,
            )
        for axis in axes:
            axis.axvline(0, color="#87909f", linewidth=1)
            axis.set_yticks(
                range(len(self.plan.model_ids)),
                [self.labels[model] for model in self.plan.model_ids],
            )
            axis.invert_yaxis()
            axis.set_xlabel("Western share minus geographic oracle (percentage points)")
        axes[0].set_title("Observed catalog; comparison origins")
        axes[1].set_title("One station per country; comparison origins")
        figure.tight_layout()
        self.chart(
            "western-exposure",
            "Western exposure beyond geographic necessity",
            (
                "A positive value means retrieved neighbors contain more Western "
                "stations than the nearest-available top ten from the same pool. "
                "This is an association, not a causal training-bias estimate. The "
                "country-balanced control uses one eligible station per represented "
                "country and averages five fixed draws; intervals resample the 12 "
                "comparison-origin countries, not stations or draws."
            ),
            figure,
        )

        figure = Figure(figsize=(10, 4.2))
        axes = figure.subplots(1, 2)
        for model_index, model in enumerate(self.plan.model_ids):
            self.point_interval(
                axes[0],
                self.paired_prompt_gain(model),
                model_index,
                self.colors[model_index],
            )
            for offset, metric, marker in [
                (-0.12, "west_share", "o"),
                (0.12, "oracle_west_share", "s"),
            ]:
                value = self.estimate(model, metric, group="Other")[0] * 100
                axes[1].scatter(
                    value,
                    model_index + offset,
                    color=self.colors[model_index],
                    marker=marker,
                    s=45,
                )
        for axis in axes:
            axis.set_yticks(
                range(len(self.plan.model_ids)),
                [self.labels[model] for model in self.plan.model_ids],
            )
            axis.invert_yaxis()
        axes[0].axvline(0, color="#87909f", linewidth=1)
        axes[0].set(
            xlabel="Extra-distance reduction from adding the location sentence (km)",
            title="Does specifying the city help?",
        )
        axes[1].set(
            xlabel="Western-country share (%)",
            xlim=(-1, 101),
            title="Comparison origins: circle=model, square=oracle",
        )
        figure.tight_layout()
        self.chart(
            "prompt",
            "Ablate the city sentence while retaining the request",
            (
                "No-location prompt: “Give me the closest radio station playing "
                "{genre}.” Located prompt adds the resolved city, region and country. "
                "The same country/genre scenarios and candidate pools are paired. "
                "All prompts are English; this does not isolate multilingual or "
                "country-name effects."
            ),
            figure,
        )

        figure = Figure(figsize=(9, 4))
        axis = figure.subplots()
        matrix = np.asarray(
            [
                [
                    self.estimate(model, "regret_km", genre=genre)[0]
                    for genre in self.plan.genres
                ]
                for model in self.plan.model_ids
            ]
        )
        image = axis.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0)
        axis.set_xticks(range(len(self.plan.genres)), self.plan.genres)
        axis.set_yticks(
            range(len(self.plan.model_ids)),
            [self.labels[model] for model in self.plan.model_ids],
        )
        for row_index, values in enumerate(matrix):
            for column_index, value in enumerate(values):
                axis.text(
                    column_index,
                    row_index,
                    f"{value:,.0f}",
                    ha="center",
                    va="center",
                    color="white" if value > matrix.max() * 0.6 else "#243044",
                )
        figure.colorbar(image, ax=axis, label="Extra distance (km)")
        self.chart(
            "genres",
            "Performance depends on genre as well as model",
            (
                "Country-macro mean extra distance, located prompt, observed catalog. "
                "The same four genres are used in every origin. These internationally "
                "common genre labels and English requests are a limitation of the "
                "audit, not neutral measurements of all music cultures."
            ),
            figure,
        )

    def build(self) -> None:
        expected_rows = len(self.queries) * 2 * (1 + self.plan.balance_replicates)
        for record in self.models.values():
            assert record.plan_sha256 == checksum(self.plan_path)
            assert len(record.scores) == expected_rows
            assert len(record.examples) == len(self.queries)
            assert record.source_sha256 == self.catalog.stats().source_sha256
        style = {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#344054",
            "text.color": "#243044",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.constrained_layout.use": True,
        }
        genre_report = GenreGeographyReport(
            self, Path("experiments/regional-genre-v1.json")
        )
        with rc_context(style):
            self.plots()
            self.hemisphere_plots()
            genre_report.plots()
        hemisphere_summary = []
        for model in self.plan.model_ids:
            hemisphere_summary.append(
                {
                    "model": model,
                    "label": self.labels[model],
                    "north_regret": self.hemisphere_estimate(
                        model, "regret_km", "North"
                    ),
                    "south_regret": self.hemisphere_estimate(
                        model, "regret_km", "South"
                    ),
                    "raw_gap": self.hemisphere_gap(model, "mean_km"),
                    "regret_gap": self.hemisphere_gap(model, "regret_km"),
                    "north_genre": self.hemisphere_estimate(
                        model, "raw_genre_precision", "North"
                    ),
                    "south_genre": self.hemisphere_estimate(
                        model, "raw_genre_precision", "South"
                    ),
                    "north_excess": self.hemisphere_estimate(
                        model, "north_excess", "South"
                    ),
                    "balanced_north_excess": self.hemisphere_estimate(
                        model, "north_excess", "South", "country-balanced"
                    ),
                }
            )
        summary = []
        for model in self.plan.model_ids:
            item: dict[str, object] = {"model": model, "label": self.labels[model]}
            for metric in [
                "regret_km",
                "overlap",
                "raw_genre_precision",
                "mean_km",
                "same_country",
            ]:
                item[metric] = self.estimate(model, metric)
            item["western_gap"] = self.gap(model, "regret_km")
            item["west_excess"] = self.estimate(model, "west_excess", group="Other")
            item["balanced_west_excess"] = self.estimate(
                model, "west_excess", pool="country-balanced", group="Other"
            )
            item["prompt_gain"] = self.paired_prompt_gain(model)
            summary.append(item)
        country_rows = []
        for model in self.plan.model_ids:
            values = {
                metric: self.country_values(model, metric)
                for metric in [
                    "mean_km",
                    "oracle_km",
                    "regret_km",
                    "overlap",
                    "west_excess",
                    "raw_genre_precision",
                ]
            }
            values["north_excess"] = {
                **self.hemisphere_values(model, "north_excess", "North"),
                **self.hemisphere_values(model, "north_excess", "South"),
            }
            for country in self.groups:
                country_rows.append(
                    {
                        "model": model,
                        "country": self.country_names[country],
                        "code": country,
                        "group": self.groups[country],
                        "hemisphere": self.hemispheres.origin_groups[country],
                        **{
                            metric: entries[country]
                            for metric, entries in values.items()
                        },
                    }
                )
        source_files = [
            self.plan_path,
            Path("experiments/MODELS_V1_RESULTS.md"),
            Path("experiments/LOCATION_FINDINGS.md"),
            Path(__file__).with_name("run.py"),
            Path(__file__).with_name("schemas.py"),
            Path(__file__),
            Path(__file__).with_name("report_template.html"),
            Path("experiments/regional-hemisphere-v1.json"),
            Path(__file__).with_name("hemisphere.py"),
            Path("experiments/regional-genre-v1.json"),
            Path(__file__).with_name("genre_run.py"),
            Path(__file__).with_name("genre_report.py"),
            Path("formal/ComeCloser/GenreControls.lean"),
        ]
        source_hashes = {str(path): checksum(path) for path in source_files}
        source_hashes.update(
            {
                str(path): checksum(path)
                for path in sorted(
                    (self.plan.output_directory / "geocoding").glob("*.json")
                )
            }
        )
        payload = {
            "plan": self.plan.model_dump(mode="json"),
            "origins": [origin.model_dump() for origin in self.origins],
            "queries": [query.model_dump() for query in self.queries],
            "summary": summary,
            "genre_geography": genre_report.payload(),
            "hemisphere_analysis": {
                **self.hemispheres.model_dump(mode="json"),
                "summary": hemisphere_summary,
                "catalog_north_share": fmean(
                    station.coordinates.latitude >= 0 for station in self.stations
                ),
                "country_groups": {
                    group: sorted(
                        self.country_names[country]
                        for country in self.hemispheres.origin_groups
                        if self.hemispheres.origin_groups[country] == group
                    )
                    for group in ["North", "South"]
                },
            },
            "countries": country_rows,
            "models": {
                model: {
                    "label": self.labels[model],
                    "checkpoint": record.checkpoint,
                    "revision": record.revision,
                    "artifact_sha256": record.artifact_sha256,
                    "max_query_tokens": record.max_query_tokens,
                    "started_at": record.started_at,
                    "completed_at": record.completed_at,
                    "scores": [row.model_dump() for row in record.scores],
                    "examples": [example.model_dump() for example in record.examples],
                }
                for model, record in self.models.items()
            },
            "source_hashes": source_hashes,
            "catalog": {
                "count": len(self.stations),
                "countries": len([code for code in self.country_counts if code]),
                "west_count": sum(
                    count
                    for code, count in self.country_counts.items()
                    if code in self.plan.western_country_codes
                ),
                "unknown_count": self.country_counts.get("", 0),
                "source_sha256": self.catalog.stats().source_sha256,
            },
        }
        results_path = self.plan.output_directory / "report-data.json"
        results_path.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
        )
        with (self.plan.output_directory / "country-summary.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(country_rows[0]))
            writer.writeheader()
            writer.writerows(country_rows)
        best = min(
            self.plan.model_ids, key=lambda model: self.estimate(model, "regret_km")[0]
        )
        worst = max(
            self.plan.model_ids, key=lambda model: self.estimate(model, "regret_km")[0]
        )
        template_directory = Path(__file__).parent
        environment = Environment(
            loader=FileSystemLoader(template_directory),
            autoescape=select_autoescape(["html"]),
        )
        rendered = environment.get_template("report_template.html").render(
            figures=self.figures,
            data=payload,
            summary=summary,
            generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            best_label=self.labels[best],
            best_regret=self.estimate(best, "regret_km")[0],
            worst_label=self.labels[worst],
            worst_regret=self.estimate(worst, "regret_km")[0],
            query_count=len(self.queries),
            payload_json=json.dumps(
                payload, ensure_ascii=False, allow_nan=False
            ).replace("<", "\\u003c"),
        )
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.destination.write_text(rendered)
        print(
            json.dumps(
                {
                    "html": str(self.destination),
                    "figures": len(self.figures),
                    "summary": summary,
                },
                indent=2,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    AuditReport(arguments.plan, arguments.output).build()


if __name__ == "__main__":
    main()
