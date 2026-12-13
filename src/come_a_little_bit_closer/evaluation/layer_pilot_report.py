import argparse
import csv
import html
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from come_a_little_bit_closer.evaluation.layer_pilot_schemas import LayerPilotResult
from come_a_little_bit_closer.models.catalog import find_model


def svg(figure: Figure) -> str:
    buffer = BytesIO()
    figure.savefig(buffer, format="svg", bbox_inches="tight", metadata={"Date": None})
    value = buffer.getvalue().decode()
    return value[value.index("<svg") :]


def build_report(output_path: Path) -> None:
    models = ["qwen3", "e5", "bge-m3"]
    small = {
        model: LayerPilotResult.model_validate_json(
            (Path("outputs/local-layer-pilot-v1") / f"{model}.json").read_bytes()
        )
        for model in models
    }
    large = {
        model: LayerPilotResult.model_validate_json(
            (Path("outputs/local-layer-pilot-scale-v1") / f"{model}.json").read_bytes()
        )
        for model in models
    }
    assert all(
        record.native_parity_passed for record in [*small.values(), *large.values()]
    )
    labels = [find_model(model).label for model in models]
    charts = []
    summaries = []
    with rc_context(
        {
            "font.size": 11,
            "svg.fonttype": "none",
            "figure.constrained_layout.use": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        figure = Figure(figsize=(10, 4))
        axis = figure.subplots()
        positions = np.arange(len(models))
        for offset, records, label, color in [
            (-0.16, small, "96 distinct short strings", "#147d92"),
            (0.16, large, "1,536 repeated-input rows", "#bd8a25"),
        ]:
            values = [
                next(
                    timing.items_per_second
                    for timing in records[model].timings
                    if timing.batch_size == 32
                )
                for model in models
            ]
            axis.barh(positions + offset, values, height=0.3, label=label, color=color)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel(
            "Input strings per second · batch 32 · all layer states pooled/copied"
        )
        axis.legend(frameon=False)
        charts.append(("Native extraction throughput", svg(figure)))
        figure = Figure(figsize=(10, 4))
        axis = figure.subplots()
        for offset, values, label, color in [
            (
                -0.16,
                [
                    record.memory.sampled_peak_mps_driver_bytes / 2**30
                    for record in large.values()
                ],
                "Sampled MPS driver allocation",
                "#147d92",
            ),
            (
                0.16,
                [
                    record.memory.process_peak_rss_bytes / 2**30
                    for record in large.values()
                ],
                "Process RSS high-water mark",
                "#bd8a25",
            ),
        ]:
            axis.barh(positions + offset, values, height=0.3, label=label, color=color)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel(
            "GiB · entire pilot process, including legacy/CPU parity checks"
        )
        axis.legend(frameon=False)
        charts.append(("Observed memory use", svg(figure)))
        figure = Figure(figsize=(10, 4))
        axis = figure.subplots()
        legacy_rows = [
            (find_model(model).label + " / research " + pooling, parity.mean_cosine)
            for model, record in large.items()
            for pooling, parity in record.legacy_pooling_parity.items()
        ]
        axis.barh(
            [row[0] for row in legacy_rows],
            [row[1] for row in legacy_rows],
            color="#147d92",
        )
        axis.set(
            xlim=(0, 1.02), xlabel="Mean cosine agreement with native retrieval vector"
        )
        axis.invert_yaxis()
        charts.append(("Pooling choices change the vector being measured", svg(figure)))
    rows = []
    for model in models:
        record = large[model]
        timing = record.timings[0]
        summary = {
            "model": model,
            "pooling": record.native_pooling,
            "layers_including_input": record.layers_including_input,
            "strings_per_second": timing.items_per_second,
            "mps_driver_GiB": record.memory.sampled_peak_mps_driver_bytes / 2**30,
            "process_rss_GiB": record.memory.process_peak_rss_bytes / 2**30,
            "minimum_native_cosine": record.native_pipeline_parity.minimum_cosine,
            "minimum_cpu_mps_cosine": record.cpu_mps_parity.minimum_cosine,
            "extraction_seconds_10000_strings": record.projected_extraction_seconds[
                10000
            ],
            "float16_GiB_10000_strings": record.projected_float16_bytes[10000] / 2**30,
        }
        summaries.append(summary)
        rows.append(
            f"<tr><td>{html.escape(find_model(model).label)}</td><td>{record.native_pooling}</td>"
            f"<td>{record.layers_including_input}</td><td>{timing.items_per_second:,.0f}</td>"
            f"<td>{summary['mps_driver_GiB']:.2f}</td><td>{summary['process_rss_GiB']:.2f}</td>"
            f"<td>{summary['minimum_native_cosine']:.10f}</td>"
            f"<td>{summary['extraction_seconds_10000_strings']:.1f}</td></tr>"
        )
    figures = "".join(
        f"<figure><h2>{title}</h2>{graphic}</figure>" for title, graphic in charts
    )
    payload = {
        "small": {
            model: record.model_dump(mode="json") for model, record in small.items()
        },
        "scaling": {
            model: record.model_dump(mode="json") for model, record in large.items()
        },
        "summary": summaries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, allow_nan=False)
    )
    with output_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = Path(__file__).with_name("layer_pilot_template.html").read_text()
    output_path.write_text(
        report.replace("ROWS", "".join(rows)).replace("FIGURES", figures)
    )
    print(json.dumps(summaries, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("reports/local-layer-pilot.html")
    )
    arguments = parser.parse_args()
    build_report(arguments.output)


if __name__ == "__main__":
    main()
