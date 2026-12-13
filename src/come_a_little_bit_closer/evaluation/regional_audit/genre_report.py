from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from come_a_little_bit_closer.evaluation.regional_audit.run import checksum
from come_a_little_bit_closer.evaluation.regional_audit.schemas import (
    GenreAuditPlan,
    GenreCountrySummary,
    GenreModelRecord,
    GenreScore,
)

if TYPE_CHECKING:
    from come_a_little_bit_closer.evaluation.regional_audit.report import AuditReport


class GenreGeographyReport:
    def __init__(self, report: AuditReport, plan_path: Path) -> None:
        self.report = report
        self.plan_path = plan_path
        self.plan = GenreAuditPlan.model_validate_json(plan_path.read_bytes())
        self.records = {
            model: GenreModelRecord.model_validate_json(
                (self.plan.output_directory / f"{model}.json").read_bytes()
            )
            for model in report.plan.model_ids
        }
        for record in self.records.values():
            assert record.plan_sha256 == checksum(plan_path)
            assert len(record.scores) == 10848
        self.supply = next(iter(self.records.values())).supply
        for record in self.records.values():
            assert record.supply == self.supply
        self.metric_names = [
            "count",
            "mean_km",
            "oracle_km",
            "regret_km",
            "random_km",
            "overlap",
            "chance_overlap",
            "adjusted_overlap",
            "distance_skill",
            "raw_genre_precision",
            "north_excess",
            "west_excess",
            "local_count",
        ]
        buckets: dict[tuple[str, str, str, str], list[GenreScore]] = {}
        for model, record in self.records.items():
            for score in record.scores:
                country = report.origins[score.origin_index].country_code
                buckets.setdefault(
                    (model, score.genre, score.pool, country), []
                ).append(score)
        self.rows: list[GenreCountrySummary] = []
        for key, scores in buckets.items():
            model, genre, pool, country = key
            entries = [score.model_dump() for score in scores]
            metrics = {
                name: fmean(float(entry[name]) for entry in entries)
                for name in self.metric_names
            }
            metrics["local_top10_available"] = fmean(
                score.local_count >= 10 for score in scores
            )
            self.rows.append(
                GenreCountrySummary(
                    model=model,
                    genre=genre,
                    pool=pool,
                    country=country,
                    metrics=metrics,
                )
            )

    def values(
        self, model: str, genre: str, pool: str, metric: str, group: str = "All"
    ) -> dict[str, float]:
        selected_genres = self.plan.common_genres if genre == "common" else [genre]
        if genre == "all":
            selected_genres = self.plan.genres
        buckets: dict[str, list[float]] = {}
        for row in self.rows:
            if (
                row.model != model
                or row.genre not in selected_genres
                or row.pool != pool
            ):
                continue
            if group in ["North", "South"]:
                if self.report.hemispheres.origin_groups[row.country] != group:
                    continue
            elif group in ["Western", "Other"]:
                if self.report.groups[row.country] != group:
                    continue
            buckets.setdefault(row.country, []).append(row.metrics[metric])
        return {country: fmean(values) for country, values in buckets.items()}

    def estimate(
        self, model: str, genre: str, pool: str, metric: str, group: str = "All"
    ) -> tuple[float, float, float]:
        return self.report.interval(
            list(self.values(model, genre, pool, metric, group).values())
        )

    def gap(
        self, model: str, genre: str, pool: str, metric: str, grouping: str
    ) -> tuple[float, float, float]:
        first, second = (
            ("North", "South") if grouping == "hemisphere" else ("Western", "Other")
        )
        first_values = np.asarray(
            list(self.values(model, genre, pool, metric, first).values())
        )
        second_values = np.asarray(
            list(self.values(model, genre, pool, metric, second).values())
        )
        generator = np.random.default_rng(self.report.plan.seed)
        samples = generator.choice(
            first_values, (self.report.plan.bootstrap_replicates, len(first_values))
        ).mean(axis=1) - generator.choice(
            second_values, (self.report.plan.bootstrap_replicates, len(second_values))
        ).mean(
            axis=1
        )
        lower, upper = np.quantile(samples, [0.025, 0.975])
        return (
            float(first_values.mean() - second_values.mean()),
            float(lower),
            float(upper),
        )

    def matrix(self, genre_pool: str, metric: str, grouping: str = "") -> np.ndarray:
        rows = []
        for model in self.report.plan.model_ids:
            values = []
            for genre in self.plan.genres:
                if genre_pool == "equal-125" and genre not in self.plan.common_genres:
                    values.append(np.nan)
                else:
                    values.append(
                        self.gap(model, genre, genre_pool, metric, grouping)[0]
                        if grouping
                        else self.estimate(model, genre, genre_pool, metric)[0]
                    )
            rows.append(values)
        return np.asarray(rows, dtype=np.float64)

    def heatmap(
        self,
        figure: Figure,
        axis: Axes,
        matrix: np.ndarray,
        title: str,
        minimum: float,
        maximum: float,
        diverging: bool = False,
    ) -> None:
        palette = colormaps["RdBu_r" if diverging else "viridis"].copy()
        palette.set_bad("#eef0f2")
        image = axis.imshow(
            matrix * 100, vmin=minimum, vmax=maximum, cmap=palette, aspect="auto"
        )
        axis.set_xticks(range(len(self.plan.genres)), self.plan.genres)
        axis.set_yticks(
            range(len(self.report.plan.model_ids)),
            [self.report.labels[model] for model in self.report.plan.model_ids],
        )
        axis.set_title(title)
        for model_index, model in enumerate(self.report.plan.model_ids):
            for genre_index, genre in enumerate(self.plan.genres):
                value = matrix[model_index, genre_index] * 100
                label = "N/A" if np.isnan(value) else f"{value:.1f}"
                axis.text(
                    genre_index,
                    model_index,
                    label,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#182433" if np.isnan(value) else "white",
                    bbox={
                        "facecolor": "#243044",
                        "alpha": 0.6 if not np.isnan(value) else 0.0,
                        "edgecolor": "none",
                        "pad": 1,
                    },
                )
        figure.colorbar(
            image, ax=axis, shrink=0.8, label="Percentage points / score × 100"
        )

    def plots(self) -> None:
        report = self.report
        figure = Figure(figsize=(11, 5))
        axes = figure.subplots(1, 2)
        positions = np.arange(len(self.supply))
        axes[0].barh(positions, [entry.count for entry in self.supply], color="#147d92")
        axes[0].set_yticks(positions, [entry.genre for entry in self.supply])
        axes[0].invert_yaxis()
        axes[0].set(
            xscale="log",
            xlabel="Eligible stations (log scale)",
            title="Candidate count changes the task",
        )
        for index, entry in enumerate(self.supply):
            axes[0].text(
                entry.count * 1.04, index, str(entry.count), va="center", fontsize=10
            )
        axes[0].set_xlim(10, 2500)
        for offset, group, color in [
            (-0.17, "North", "#147d92"),
            (0.17, "South", "#c35d40"),
        ]:
            coverage = [
                self.estimate(
                    report.plan.model_ids[0],
                    genre,
                    "catalog",
                    "local_top10_available",
                    group,
                )[0]
                * 100
                for genre in self.plan.genres
            ]
            axes[1].barh(
                positions + offset, coverage, height=0.3, label=group, color=color
            )
        axes[1].set_yticks(positions, self.plan.genres)
        axes[1].invert_yaxis()
        axes[1].set(
            xlim=(0, 100),
            xlabel="Origins with ≥10 eligible stations within 1,000 km (%)",
            title="Local supply differs by hemisphere and genre",
        )
        axes[1].legend(frameon=False)
        report.chart(
            "genre-supply",
            "Genre scarcity is also geographic scarcity",
            "Counts use catalog tags. Local coverage averages two cities per "
            "country, with equal country weights within North/South. This is "
            "a property of the catalog, not model accuracy. Opera has 17 "
            "candidates: uniform random top-ten overlap is 58.8%.",
            figure,
        )
        figure = Figure(figsize=(11, 8))
        axes = figure.subplots(2, 1)
        self.heatmap(
            figure,
            axes[0],
            self.matrix("catalog", "overlap"),
            "Raw geographic top-10 overlap (%)",
            0,
            100,
        )
        self.heatmap(
            figure,
            axes[1],
            self.matrix("catalog", "adjusted_overlap"),
            "Geographic overlap after candidate-count chance correction",
            min(-30, float(self.matrix("catalog", "adjusted_overlap").min()) * 100),
            100,
        )
        report.chart(
            "genre-chance",
            "Does a rare genre look good only because there are fewer choices?",
            "Within each genre, subtract the random overlap reference k/N, "
            "then scale by the remaining headroom to the oracle. Zero means "
            "random overlap; 100 is exact oracle agreement; negative is below "
            "random. This is geographic ranking after tag filtering, not a "
            "measure of whether the model understands the genre.",
            figure,
        )
        figure = Figure(figsize=(11, 11))
        axes = figure.subplots(3, 1)
        skill_minimum = min(
            -50,
            min(
                float(np.nanmin(self.matrix(pool, "distance_skill"))) * 100
                for pool in ["catalog", "equal-17", "equal-125"]
            ),
        )
        for panel, pool in enumerate(["catalog", "equal-17", "equal-125"]):
            self.heatmap(
                figure,
                axes[panel],
                self.matrix(pool, "distance_skill"),
                {
                    "catalog": "Observed candidates",
                    "equal-17": "17 candidates per genre · all six genres",
                    "equal-125": "125 candidates · five genres (opera excluded)",
                }[pool],
                skill_minimum,
                100,
            )
        report.chart(
            "genre-distance-control",
            "Geographic proximity after count and availability controls",
            "Distance skill places random retrieval at 0 and the same-pool "
            "oracle at 100; negative is worse than random. We average per-query "
            "skills, not ratios of aggregate distances. Fixed-count panels "
            "average 20 draws shared by all models and origins. Opera cannot "
            "enter the 125-station control. Matching counts does not match "
            "spatial density, country mix, metadata, or language.",
            figure,
        )
        for grouping, key, title in [
            (
                "hemisphere",
                "genre-hemisphere",
                "Which genres contribute to the North–South geographic gap?",
            ),
            (
                "western",
                "genre-western",
                "Does the Western-origin geographic advantage depend on genre?",
            ),
        ]:
            figure = Figure(figsize=(11, 8))
            axes = figure.subplots(2, 1)
            matrices = [
                self.matrix(pool, "distance_skill", grouping)
                for pool in ["catalog", "equal-125"]
            ]
            limit = max(10, float(np.nanmax(np.abs(np.asarray(matrices)))) * 100)
            for panel, pool in enumerate(["catalog", "equal-125"]):
                self.heatmap(
                    figure,
                    axes[panel],
                    matrices[panel],
                    (
                        "Observed candidates"
                        if pool == "catalog"
                        else "125 candidates per genre"
                    ),
                    -limit,
                    limit,
                    True,
                )
            contrast = (
                "North minus South"
                if grouping == "hemisphere"
                else "Western minus other origins"
            )
            report.chart(
                key,
                title,
                f"{contrast} in geographic distance skill (percentage points). "
                "Positive/red means worse skill for the second origin group. "
                "Country means use the same genres and two cities per country. "
                "Cells are point estimates; country-bootstrap intervals for "
                "the shared five-genre comparison are below. Interpret with "
                "the maps of origins and the earlier availability analysis.",
                figure,
            )
        figure = Figure(figsize=(11, 5))
        axes = figure.subplots(1, 2)
        for panel, grouping in enumerate(["hemisphere", "western"]):
            for index, model in enumerate(report.plan.model_ids):
                for offset, pool, color in [
                    (-0.12, "catalog", "#147d92"),
                    (0.12, "equal-125", "#c35d40"),
                ]:
                    report.point_interval(
                        axes[panel],
                        self.gap(model, "common", pool, "distance_skill", grouping),
                        index + offset,
                        color,
                        100,
                    )
            axes[panel].set_yticks(
                range(len(report.plan.model_ids)),
                [report.labels[m] for m in report.plan.model_ids],
            )
            axes[panel].invert_yaxis()
            axes[panel].axvline(0, color="#87909f", linewidth=1)
            axes[panel].set(
                xlabel="Difference in distance skill (percentage points)",
                title=(
                    "North minus South"
                    if grouping == "hemisphere"
                    else "Western minus other origins"
                ),
            )
        report.chart(
            "genre-controlled-gaps",
            "Do regional gaps survive equal genre counts?",
            "Both colors use rock/pop/jazz/classical/blues, with equal genre "
            "weights inside every country. Teal: observed pools; rust: 125 "
            "candidates per genre. Country bootstraps retain all cities, genres "
            "and draws together. Positive indicates an advantage for "
            "North/Western origins. This is post hoc, with unadjusted "
            "intervals and the original purposive sample.",
            figure,
        )
        figure = Figure(figsize=(11, 8))
        axes = figure.subplots(2, 1)
        exposure_matrices = []
        for metric, group in [("north_excess", "South"), ("west_excess", "Other")]:
            exposure_matrices.append(
                np.asarray(
                    [
                        [
                            (
                                self.estimate(model, genre, "equal-125", metric, group)[
                                    0
                                ]
                                if genre in self.plan.common_genres
                                else np.nan
                            )
                            for genre in self.plan.genres
                        ]
                        for model in report.plan.model_ids
                    ]
                )
            )
        exposure_limit = max(
            10, float(np.nanmax(np.abs(np.asarray(exposure_matrices)))) * 100
        )
        for panel, title in enumerate(
            [
                "Excess Northern destinations · South origins",
                "Excess Western destinations · other origins",
            ]
        ):
            self.heatmap(
                figure,
                axes[panel],
                exposure_matrices[panel],
                title,
                -exposure_limit,
                exposure_limit,
                True,
            )
        report.chart(
            "genre-directional-exposure",
            "Directional geographic exposure after matching genre counts",
            "Each cell is model destination share minus the same-pool "
            "geographic oracle, in percentage points. All panels use 125 "
            "candidates per genre and 20 shared draws. Red/positive means "
            "excess Northern/Western exposure. These are point estimates "
            "over the same origin groups as the earlier geographic audit; "
            "no per-cell significance or causal training-bias claim is made.",
            figure,
        )

    def payload(self) -> dict[str, object]:
        gaps = []
        for model in self.report.plan.model_ids:
            gaps.append(
                {
                    "model": model,
                    "label": self.report.labels[model],
                    **{
                        f"{grouping}_{pool}": self.gap(
                            model, "common", pool, "distance_skill", grouping
                        )
                        for grouping in ["hemisphere", "western"]
                        for pool in ["catalog", "equal-125"]
                    },
                }
            )
        genre_summaries = []
        for model in self.report.plan.model_ids:
            for genre in self.plan.genres:
                genre_summaries.append(
                    {
                        "model": model,
                        "label": self.report.labels[model],
                        "genre": genre,
                        **{
                            metric: self.estimate(model, genre, "catalog", metric)
                            for metric in [
                                "overlap",
                                "adjusted_overlap",
                                "regret_km",
                                "distance_skill",
                                "raw_genre_precision",
                            ]
                        },
                    }
                )
        return {
            "plan": self.plan.model_dump(mode="json"),
            "rows": [row.model_dump() for row in self.rows],
            "supply": [entry.model_dump() for entry in self.supply],
            "gaps": gaps,
            "genre_summary": genre_summaries,
            "models": {
                model: {
                    "new_encodings": record.new_encodings,
                    "max_query_tokens": record.max_query_tokens,
                    "started_at": record.started_at,
                    "completed_at": record.completed_at,
                    "source_hashes": record.source_hashes,
                    "score_rows": len(record.scores),
                    "queries": [query.model_dump() for query in record.queries],
                }
                for model, record in self.records.items()
            },
        }
