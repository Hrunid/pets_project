"""Build the final cross-meeting comparison table and figure."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NORMALIZED_RESULTS = ROOT / "meeting5_test_results.json"
NORMALIZED_VALIDATION_RESULTS = ROOT / "meeting5_validation_results.json"
OUTPUT_CSV = ROOT / "final_comparison.csv"
OUTPUT_COSTS_CSV = ROOT / "generation_costs.csv"
OUTPUT_PLOT = ROOT / "final_comparison.png"

SELECTED_CONDITIONS = (
    ("meeting1", "baseline"),
    ("meeting1", "oversampling"),
    ("meeting1", "augmentation"),
    ("meeting2", "m2-guidance-2"),
    ("meeting3", "m3-img2img-strength-0.3"),
    ("meeting3", "m3-ip-adapter-scale-0.7"),
    ("meeting4", "m4-inpaint-multiple"),
    ("meeting4", "m4-outpaint-2.0"),
)

LABELS = {
    ("meeting1", "baseline"): "M1: real-only baseline",
    ("meeting1", "oversampling"): "M1: oversampling",
    ("meeting1", "augmentation"): "M1: augmentation",
    ("meeting2", "baseline"): "M2: matched baseline",
    ("meeting2", "m2-guidance-2"): "M2: text-to-image, guidance 2",
    ("meeting3", "baseline"): "M3: matched baseline",
    ("meeting3", "m2-guidance-2"): "M2 pool, M3 protocol",
    ("meeting3", "m3-img2img-strength-0.3"): "M3: img2img strength 0.3",
    ("meeting3", "m3-ip-adapter-scale-0.7"): "M3: IP-Adapter scale 0.7",
    ("meeting4", "baseline"): "M4: matched baseline",
    ("meeting4", "m2-guidance-2"): "M2 pool, M4 protocol",
    ("meeting4", "m3-img2img-strength-0.3"): "M3 img2img pool, M4 protocol",
    ("meeting4", "m3-ip-adapter-scale-0.7"): "M3 IP-Adapter pool, M4 protocol",
    ("meeting4", "m4-inpaint-multiple"): "M4: inpaint, multiple prompts",
    ("meeting4", "m4-outpaint-2.0"): "M4: outpaint scale 2.0",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def import_local_results() -> list[dict]:
    """Import available run files and the preserved M3/M4 user results."""
    records = []
    with (ROOT / "results" / "metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            records.append(
                {
                    "study": "meeting1",
                    "condition": row["condition"],
                    "seed": int(row["seed"]),
                    "mau_recall": float(row["mau_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                }
            )

    m2 = read_json(ROOT / "results" / "meeting2" / "test-results.json")
    for condition, source_key in (
        ("baseline", "baseline"),
        ("m2-guidance-2", "seeds"),
    ):
        for row in m2[source_key]:
            records.append(
                {
                    "study": "meeting2",
                    "condition": condition,
                    "seed": int(row["seed"]),
                    "mau_recall": float(row["mau_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                }
            )

    for study in ("meeting3", "meeting4"):
        path = ROOT / "results" / study / "test" / "test_metrics.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                records.append(
                    {
                        "study": study,
                        "condition": row["condition"],
                        "seed": int(row["seed"]),
                        "mau_recall": float(row["mau_recall"]),
                        "macro_f1": float(row["macro_f1"]),
                    }
                )
    return records


def import_local_validation_results() -> list[dict]:
    records = []
    with (ROOT / "results" / "metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                continue
            records.append(
                {
                    "study": "meeting1",
                    "condition": row["condition"],
                    "seed": int(row["seed"]),
                    "mau_recall": float(row["mau_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                    "accuracy": float(row["accuracy"]),
                    "n_train": int(row["n_train"]),
                }
            )

    validation_files = (
        ("meeting2", ROOT / "results" / "meeting2" / "validation_metrics.csv"),
        (
            "meeting3",
            ROOT / "results" / "meeting3" / "validation" / "validation_metrics.csv",
        ),
        (
            "meeting4",
            ROOT / "results" / "meeting4" / "validation" / "validation_metrics.csv",
        ),
    )
    for study, path in validation_files:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                record = {
                    "study": study,
                    "condition": row["condition"],
                    "seed": int(row["seed"]),
                    "mau_recall": float(row["mau_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                    "accuracy": float(row["accuracy"]),
                }
                if row.get("n_train"):
                    record["n_train"] = int(row["n_train"])
                records.append(record)
    return records


def load_records() -> list[dict]:
    data = read_json(NORMALIZED_RESULTS)
    if data.get("format_version") != 1 or not isinstance(data.get("records"), list):
        raise ValueError(f"Unsupported or invalid test data file: {NORMALIZED_RESULTS}")
    records = data["records"]
    required = {"study", "condition", "seed", "mau_recall", "macro_f1"}
    for row in records:
        if not required.issubset(row):
            raise ValueError("A normalized test result is missing required fields.")
    return records


def write_normalized_results(records: list[dict]) -> None:
    data = {
        "format_version": 1,
        "provenance": {
            "meeting1": "Imported from results/metrics.csv test rows.",
            "meeting2": "Imported from results/meeting2/test-results.json.",
            "meeting3": "Imported from results/meeting3/test/test_metrics.csv.",
            "meeting4": "Imported from results/meeting4/test/test_metrics.csv.",
        },
        "records": records,
    }
    NORMALIZED_RESULTS.write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


def write_normalized_validation(records: list[dict]) -> None:
    data = {
        "format_version": 1,
        "provenance": "Imported from the existing per-seed validation outputs for Meetings 1–4.",
        "records": records,
    }
    NORMALIZED_VALIDATION_RESULTS.write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


def mean_sample_std(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty metric series.")
    return statistics.mean(values), (
        statistics.stdev(values) if len(values) > 1 else 0.0
    )


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        groups.setdefault((record["study"], record["condition"]), []).append(record)

    m1_os_recall = statistics.mean(
        row["mau_recall"]
        for row in groups[("meeting1", "oversampling")]
    )
    m1_os_f1 = statistics.mean(
        row["macro_f1"] for row in groups[("meeting1", "oversampling")]
    )
    m1_aug_recall = statistics.mean(
        row["mau_recall"] for row in groups[("meeting1", "augmentation")]
    )
    m1_aug_f1 = statistics.mean(
        row["macro_f1"] for row in groups[("meeting1", "augmentation")]
    )
    summaries = []
    for (study, condition), rows in groups.items():
        recalls = [row["mau_recall"] for row in rows]
        f1_values = [row["macro_f1"] for row in rows]
        recall_mean, recall_std = mean_sample_std(recalls)
        f1_mean, f1_std = mean_sample_std(f1_values)
        baseline_rows = groups.get((study, "baseline"))
        if condition == "baseline" or baseline_rows is None:
            baseline_recall_delta = None
            baseline_f1_delta = None
        else:
            baseline_by_seed = {row["seed"]: row for row in baseline_rows}
            paired = [
                (row, baseline_by_seed[row["seed"]])
                for row in rows
                if row["seed"] in baseline_by_seed
            ]
            baseline_recall_delta = statistics.mean(
                current["mau_recall"] - baseline["mau_recall"]
                for current, baseline in paired
            ) * 100
            baseline_f1_delta = statistics.mean(
                current["macro_f1"] - baseline["macro_f1"]
                for current, baseline in paired
            ) * 100

        summaries.append(
            {
                "study": study,
                "condition": condition,
                "label": LABELS[(study, condition)],
                "n_seeds": len(rows),
                "mau_recall_mean_pct": recall_mean * 100,
                "mau_recall_sample_std_pct": recall_std * 100,
                "macro_f1_mean_pct": f1_mean * 100,
                "macro_f1_sample_std_pct": f1_std * 100,
                "delta_recall_vs_study_baseline_pp": baseline_recall_delta,
                "delta_macro_f1_vs_study_baseline_pp": baseline_f1_delta,
                "delta_recall_vs_m1_oversampling_pp": (recall_mean - m1_os_recall)
                * 100,
                "delta_macro_f1_vs_m1_oversampling_pp": (f1_mean - m1_os_f1) * 100,
                "delta_recall_vs_m1_augmentation_pp": (recall_mean - m1_aug_recall)
                * 100,
                "delta_macro_f1_vs_m1_augmentation_pp": (f1_mean - m1_aug_f1)
                * 100,
                "cross_study_deltas_are_unpaired": study != "meeting1",
            }
        )
    return summaries


def write_comparison_csv(rows: list[dict]) -> None:
    fieldnames = list(rows[0])
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generation_costs() -> list[dict]:
    pools = (
        ("Meeting 2", "m2-guidance-2"),
        ("Meeting 3", "m3-img2img-strength-0.3"),
        ("Meeting 4", "m4-inpaint-multiple"),
        ("Meeting 4", "m4-outpaint-2.0"),
    )
    rows = [
        {
            "meeting": "Meeting 1",
            "pool": "augmentation",
            "attempts": 150,
            "usable": 150,
            "safety_blocked": 0,
            "generation_errors": 0,
            "generation_seconds": "",
            "generation_minutes": "",
            "time_note": "Offline transforms; elapsed time not recorded.",
        },
        {
            "meeting": "Meeting 1",
            "pool": "oversampling",
            "attempts": 0,
            "usable": 0,
            "safety_blocked": 0,
            "generation_errors": 0,
            "generation_seconds": 0,
            "generation_minutes": 0,
            "time_note": "No image generation; repeats existing examples.",
        },
    ]
    for meeting, pool_name in pools:
        manifest_path = ROOT / "data" / "pools" / pool_name / "manifest.jsonl"
        manifest = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        statuses: dict[str, int] = {}
        for item in manifest:
            status = item.get("status", "unknown")
            statuses[status] = statuses.get(status, 0) + 1
        seconds = [
            float(item["seconds"])
            for item in manifest
            if isinstance(item.get("seconds"), (int, float))
        ]
        if len(seconds) != len(manifest):
            raise ValueError(f"Missing generation time in {manifest_path}.")
        rows.append(
            {
                "meeting": meeting,
                "pool": pool_name,
                "attempts": len(manifest),
                "usable": statuses.get("ok", 0),
                "safety_blocked": statuses.get("safety_blocked", 0),
                "generation_errors": sum(
                    count
                    for status, count in statuses.items()
                    if status not in {"ok", "safety_blocked"}
                ),
                "generation_seconds": round(sum(seconds), 2),
                "generation_minutes": round(sum(seconds) / 60, 2),
                "time_note": "Sum of per-image generation times; excludes model load/download and review.",
            }
        )
    return rows


def write_costs_csv(rows: list[dict]) -> None:
    with OUTPUT_COSTS_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(summaries: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = []
    by_condition = {
        (row["study"], row["condition"]): row for row in summaries
    }
    for key in SELECTED_CONDITIONS:
        selected.append(by_condition[key])

    labels = [row["label"] for row in selected]
    positions = list(range(len(selected)))
    colors = [
        "#777777",
        "#4C78A8",
        "#59A14F",
        "#E3A018",
        "#F28E2B",
        "#B07AA1",
        "#76B7B2",
        "#E15759",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    metrics = (
        ("mau_recall_mean_pct", "mau_recall_sample_std_pct", "Egyptian Mau recall"),
        ("macro_f1_mean_pct", "macro_f1_sample_std_pct", "Macro-F1"),
    )
    for axis, (mean_key, std_key, title) in zip(axes, metrics, strict=True):
        for position, row, color in zip(positions, selected, colors, strict=True):
            axis.errorbar(
                row[mean_key],
                position,
                xerr=row[std_key],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=3,
                markersize=7,
            )
        axis.set_title(title)
        axis.set_xlabel("Percent (mean ± sample SD)")
        axis.set_xlim(0, 100)
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Selected methods across Meetings 1–4\n"
        "Test means; n=3 data splits for Meeting 1 and n=5 for Meetings 2–4"
    )
    fig.text(
        0.5,
        0.01,
        "Each split has 30 Egyptian Mau test images. Cross-meeting differences are descriptive: "
        "protocols and test splits are not identical.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    fig.savefig(OUTPUT_PLOT, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize selected Meeting 1–4 test results and generation costs."
    )
    parser.add_argument(
        "--refresh-local-results",
        action="store_true",
        help="Re-import per-seed validation and test result files from results/.",
    )
    args = parser.parse_args()
    if args.refresh_local_results:
        write_normalized_results(import_local_results())
        write_normalized_validation(import_local_validation_results())
    records = load_records()
    summaries = summarize(records)
    write_comparison_csv(summaries)
    write_costs_csv(generation_costs())
    write_plot(summaries)
    print(f"Comparison table: {OUTPUT_CSV}")
    print(f"Generation costs: {OUTPUT_COSTS_CSV}")
    print(f"Comparison figure: {OUTPUT_PLOT}")
    for row in summaries:
        if (row["study"], row["condition"]) in SELECTED_CONDITIONS:
            print(
                f"{row['label']}: Mau recall={row['mau_recall_mean_pct']:.2f}"
                f" +/- {row['mau_recall_sample_std_pct']:.2f}%, "
                f"macro-F1={row['macro_f1_mean_pct']:.2f}"
                f" +/- {row['macro_f1_sample_std_pct']:.2f}% "
                f"(n={row['n_seeds']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
