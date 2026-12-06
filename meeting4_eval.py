"""Leakage-aware validation and test evaluation for Meeting 4 pools."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

import meeting2
import meeting3_eval
import meeting4_colab

ROOT = Path(__file__).resolve().parent
DEFAULT_POOLS_DIR = ROOT / "data" / "pools"
RESULTS_DIR = ROOT / "results" / "meeting4"
FEATURE_CACHE = ROOT / "cache" / "meeting4_features.npz"
SEEDS = meeting3_eval.SEEDS
SYNTHETIC_BUDGET = meeting2.SYNTHETIC_BUDGET
M2_POOL = meeting3_eval.M2_POOL
M3_SELECTED = (
    "m3-img2img-strength-0.3",
    "m3-ip-adapter-scale-0.7",
)
INPAINT_POOLS = ("m4-inpaint-single", "m4-inpaint-multiple")
OUTPAINT_POOLS = ("m4-outpaint-1.5", "m4-outpaint-2.0")
M4_POOLS = (*INPAINT_POOLS, *OUTPAINT_POOLS)
CONDITIONS = ["baseline", M2_POOL, *M3_SELECTED, *M4_POOLS]
METRICS = meeting2.METRIC_NAMES[:3]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: object) -> None:
    meeting2.write_json(path, value)


def write_csv(path: Path, rows: list[dict]) -> None:
    meeting2.write_csv(path, rows)


def safe_m4_file(pool_dir: Path, name: str) -> Path:
    return meeting3_eval.safe_pool_file(pool_dir, name)


def load_m4_pools(
    pools_dir: Path,
    source_ids: list[str],
    selected_by_source: dict[str, dict],
    source_states: dict[str, dict],
) -> tuple[dict[str, list[dict]], list[str], dict[str, dict]]:
    records_by_pool = {}
    image_paths = []
    settings_by_pool = {}

    for name in M4_POOLS:
        pool_dir = pools_dir / name
        settings_path = pool_dir / "settings.json"
        manifest_path = pool_dir / "manifest.jsonl"
        if not settings_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Incomplete Meeting 4 pool: {pool_dir}")
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if settings.get("name") != name:
            raise ValueError(f"Pool settings name does not match {name!r}.")
        mode = "inpaint" if name in INPAINT_POOLS else "outpaint"
        if settings.get("mode") != mode:
            raise ValueError(f"{name} has unexpected mode {settings.get('mode')!r}.")

        used_source_ids = settings.get("source_ids")
        source_hashes = settings.get("source_sha256")
        count_per_source = settings.get("count_per_source")
        if (
            not isinstance(used_source_ids, list)
            or not used_source_ids
            or len(set(used_source_ids)) != len(used_source_ids)
            or not isinstance(source_hashes, dict)
            or set(source_hashes) != set(used_source_ids)
            or not set(used_source_ids).issubset(source_ids)
            or not isinstance(count_per_source, int)
            or count_per_source < 1
        ):
            raise ValueError(f"{name} has invalid source IDs or source hashes.")
        for source_id in used_source_ids:
            selected = selected_by_source.get(source_id)
            if selected is None or selected["sha256"] != source_hashes[source_id]:
                raise ValueError(f"{name} source hash differs from the selected original.")
        if mode == "outpaint" and used_source_ids != source_ids:
            raise ValueError(f"{name} must use every fixed Meeting 3 source photo.")
        if mode == "inpaint":
            trimap_hashes = settings.get("trimap_sha256")
            if not isinstance(trimap_hashes, dict) or set(trimap_hashes) != set(
                used_source_ids
            ):
                raise ValueError(f"{name} is missing the trimap hashes it used.")
            skipped_ids = {
                item.get("source_id")
                for item in settings.get("skipped_sources", [])
                if isinstance(item, dict)
            }
            if set(used_source_ids) | skipped_ids != set(source_ids) or (
                set(used_source_ids) & skipped_ids
            ):
                raise ValueError(f"{name} does not account for every fixed source.")
            if [
                source_id for source_id in source_ids if source_id in set(used_source_ids)
            ] != used_source_ids:
                raise ValueError(f"{name} changed the fixed source order.")
            if any(
                source_states[source_id]["edit_mask"] is None
                for source_id in used_source_ids
            ):
                raise ValueError(f"{name} includes a source with no annotated pet mask.")
            if any(
                source_states[source_id]["edit_mask"] is not None
                for source_id in skipped_ids
            ):
                raise ValueError(f"{name} skipped a source that has a pet mask.")
            if any(
                source_states[source_id]["trimap_sha256"] != trimap_hashes[source_id]
                for source_id in used_source_ids
            ):
                raise ValueError(f"{name} trimap hashes differ from the source annotations.")
        else:
            expected_scale = float(name.rsplit("-", 1)[1])
            if float(settings.get("outpaint_scale", -1)) != expected_scale:
                raise ValueError(f"{name} has an unexpected outpaint scale.")

        raw_records = meeting2.read_jsonl(manifest_path)
        prompts = settings.get("prompts")
        if not isinstance(prompts, list) or not prompts or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
        ):
            raise ValueError(f"{name} has invalid prompt settings.")
        expected_attempts = len(used_source_ids) * count_per_source
        indices = [int(record["index"]) for record in raw_records]
        if (
            expected_attempts < SYNTHETIC_BUDGET
            or len(raw_records) != expected_attempts
            or len(set(indices)) != len(indices)
            or set(indices) != set(range(expected_attempts))
        ):
            raise ValueError(f"{name} manifest does not contain every expected attempt.")

        usable = []
        for record in sorted(raw_records, key=lambda item: int(item["index"])):
            index = int(record["index"])
            source_index = index % len(used_source_ids)
            replicate = index // len(used_source_ids)
            expected_source = used_source_ids[source_index]
            if record.get("source_id") != expected_source:
                raise ValueError(
                    f"{name} attempt {index} does not match its source schedule."
                )
            expected_prompt = prompts[(source_index + replicate) % len(prompts)]
            if record.get("prompt") != expected_prompt:
                raise ValueError(f"{name} attempt {index} has an unexpected prompt.")
            if record.get("seed") != int(settings.get("seed", -1)) + index:
                raise ValueError(f"{name} attempt {index} has an unexpected seed.")
            if record.get("status") != "ok" or not record.get("file"):
                continue
            if record.get("preservation_verified") is not True:
                raise ValueError(f"{name} attempt {index} lacks a pixel-preservation check.")
            if record.get("source_sha256") != source_hashes[expected_source]:
                raise ValueError(f"{name} attempt {index} source hash differs from settings.")
            path = safe_m4_file(pool_dir, record["file"])
            actual_hash = meeting3_eval.sha256_file(path)
            if actual_hash != record.get("sha256"):
                raise ValueError(f"Generated image hash mismatch: {path}")
            scale = (
                float(settings["outpaint_scale"])
                if mode == "outpaint"
                else 1.0
            )
            source_state = source_states[expected_source]
            with Image.open(path) as output_image:
                output = output_image.convert("RGB")
            preserved_hash = meeting4_colab.verify_pixel_preservation(
                output, source_state, mode, scale
            )
            if preserved_hash != record.get("preserved_region_sha256"):
                raise ValueError(f"{name} attempt {index} changed preserved source pixels.")
            usable_record = {
                **record,
                "sample_id": f"{name}-{index:04d}",
                "sha256": actual_hash,
                "path": path.relative_to(ROOT).as_posix(),
            }
            usable.append(usable_record)
            image_paths.append(usable_record["path"])
        if len(usable) < SYNTHETIC_BUDGET:
            raise ValueError(
                f"{name} has {len(usable)} usable images; "
                f"{SYNTHETIC_BUDGET} are required."
            )
        records_by_pool[name] = usable
        settings_by_pool[name] = settings

    return records_by_pool, image_paths, settings_by_pool


def validate_experiment(pools_dir: Path) -> dict:
    prior = meeting3_eval.validate_experiment(pools_dir)
    annotation_sources = meeting4_colab.load_sources(pools_dir, None)
    trimap_paths = meeting4_colab.ensure_trimaps(
        [source["source_id"] for source in annotation_sources]
    )
    source_states, skipped_sources = meeting4_colab.load_source_states(
        annotation_sources, trimap_paths
    )
    if [source["source_id"] for source in annotation_sources] != prior["source_ids"]:
        raise ValueError("Meeting 4 sources do not match the leakage-safe split sources.")
    m4_records, m4_paths, m4_settings = load_m4_pools(
        pools_dir,
        prior["source_ids"],
        prior["selected_by_source"],
        source_states,
    )
    prompt_distribution = {}
    for name, records in m4_records.items():
        counts = {}
        for record in records:
            prompt = record["prompt"]
            counts[prompt] = counts.get(prompt, 0) + 1
        prompt_distribution[name] = counts
    split_sizes = prior["split_sizes"]
    write_json(
        RESULTS_DIR / "validation" / "input_validation.json",
        {
            "fixed_training_source_ids": prior["source_ids"],
            "split_sizes": split_sizes,
            "usable_images_per_pool": {
                name: len(records) for name, records in m4_records.items()
            },
            "prompt_distribution": prompt_distribution,
            "pixel_preservation_required": True,
            "sources_without_pet_masks": [
                item["source_id"] for item in skipped_sources
            ],
        },
    )
    return {
        **prior,
        "m4_records": m4_records,
        "m4_image_paths": m4_paths,
        "m4_settings": m4_settings,
        "prompt_distribution": prompt_distribution,
    }


def command_validate(args: argparse.Namespace) -> None:
    data = validate_experiment(args.pools_dir.resolve())
    counts = ", ".join(
        f"{name}={len(records)}" for name, records in data["m4_records"].items()
    )
    print(
        f"Validated {len(data['rows'])} originals, four Meeting 4 pools "
        f"({counts}), and five leakage-safe splits."
    )
    print(
        "The 15 generation sources remain in training; "
        f"metadata saved under {RESULTS_DIR / 'validation'}."
    )


def load_m4_features(
    data: dict,
    device: str,
    batch_size: int,
    threads: int,
    allow_cpu: bool,
) -> dict[str, np.ndarray]:
    records_by_path = {
        record["path"]: record
        for records in data["m4_records"].values()
        for record in records
    }
    paths = list(data["m4_image_paths"])
    hashes = [records_by_path[path]["sha256"] for path in paths]
    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    cached = None
    if FEATURE_CACHE.is_file():
        with np.load(FEATURE_CACHE) as archive:
            cached_paths = [str(value) for value in archive["paths"].tolist()]
            cached_hashes = [str(value) for value in archive["sha256"].tolist()]
            if cached_paths == paths and cached_hashes == hashes:
                cached = archive["X"].copy()
    if cached is None:
        cached, environment = meeting3_eval.extract_pool_features(
            paths, hashes, device, batch_size, threads, allow_cpu
        )
        np.savez_compressed(FEATURE_CACHE, paths=paths, sha256=hashes, X=cached)
        write_json(RESULTS_DIR / "feature_environment.json", environment)
    return {path: cached[index] for index, path in enumerate(paths)}


def selected_training_records(records: list[dict], seed: int) -> list[dict]:
    return random.Random(seed + 100_000).sample(records, SYNTHETIC_BUDGET)


def condition_metadata(name: str) -> tuple[str, str]:
    if name == "baseline":
        return "real-only", ""
    if name == M2_POOL:
        return "meeting2-selected", "guidance=2"
    if name in M3_SELECTED:
        return "meeting3-selected", name.removeprefix("m3-")
    if name in INPAINT_POOLS:
        settings = name.removeprefix("m4-inpaint-")
        return "inpaint", settings
    return "outpaint", name.removeprefix("m4-outpaint-")


def train_condition(
    condition: str,
    seed: int,
    split: list[dict],
    original_features: dict[str, np.ndarray],
    pool_features: dict[str, np.ndarray],
    pool_records: list[dict] | None,
    output_root: Path,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train_rows = [row for row in split if row["split"] == "train"]
    val_rows = [row for row in split if row["split"] == "val"]
    scaler = StandardScaler().fit(
        np.stack([original_features[row["path"]] for row in train_rows])
    )
    features = [original_features[row["path"]] for row in train_rows]
    labels = [row["label"] for row in train_rows]
    observations = [
        {"path": row["path"], "label": row["label"], "sample_id": "", "prompt": ""}
        for row in train_rows
    ]
    selected = []
    if pool_records is not None:
        selected = selected_training_records(pool_records, seed)
        features.extend(pool_features[record["path"]] for record in selected)
        labels.extend([4] * len(selected))
        observations.extend(
            {
                "path": record["path"],
                "label": 4,
                "sample_id": record["sample_id"],
                "prompt": record.get("prompt", ""),
            }
            for record in selected
        )

    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, tol=1e-7)
    model.fit(scaler.transform(np.stack(features)), labels)
    probabilities = meeting2.predict(
        model,
        scaler,
        np.stack([original_features[row["path"]] for row in val_rows]),
    )
    metrics, _ = meeting2.score_predictions(
        [row["label"] for row in val_rows], probabilities
    )
    mode, setting = condition_metadata(condition)
    result = {
        "condition": condition,
        "mode": mode,
        "setting": setting,
        "seed": seed,
        "n_train": len(observations),
        **metrics,
    }
    folder = output_root / condition / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "classifier.npz",
        coef=model.coef_,
        intercept=model.intercept_,
        classes=model.classes_,
        mean=scaler.mean_,
        scale=scaler.scale_,
    )
    write_csv(
        folder / "train_observations.csv",
        [
            {"observation": index, **observation}
            for index, observation in enumerate(observations)
        ],
    )
    meeting2.save_predictions(folder / "val_predictions.csv", val_rows, probabilities)
    write_json(folder / "val_metrics.json", result)
    return result


def evaluate_test_condition(
    condition: str,
    seed: int,
    split: list[dict],
    original_features: dict[str, np.ndarray],
    pool_features: dict[str, np.ndarray],
    pool_records: list[dict] | None,
    output_root: Path,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train_rows = [row for row in split if row["split"] == "train"]
    test_rows = [row for row in split if row["split"] == "test"]
    scaler = StandardScaler().fit(
        np.stack([original_features[row["path"]] for row in train_rows])
    )
    features = [original_features[row["path"]] for row in train_rows]
    labels = [row["label"] for row in train_rows]
    if pool_records is not None:
        selected = selected_training_records(pool_records, seed)
        features.extend(pool_features[record["path"]] for record in selected)
        labels.extend([4] * len(selected))
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, tol=1e-7)
    model.fit(scaler.transform(np.stack(features)), labels)
    probabilities = meeting2.predict(
        model,
        scaler,
        np.stack([original_features[row["path"]] for row in test_rows]),
    )
    metrics, _ = meeting2.score_predictions(
        [row["label"] for row in test_rows], probabilities
    )
    mode, setting = condition_metadata(condition)
    result = {
        "condition": condition,
        "mode": mode,
        "setting": setting,
        "seed": seed,
        "n_train": len(features),
        **metrics,
    }
    folder = output_root / condition / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    meeting2.save_predictions(folder / "test_predictions.csv", test_rows, probabilities)
    write_json(folder / "test_metrics.json", result)
    return result


def summarize_rows(rows: list[dict], conditions: list[str]) -> list[dict]:
    summary = []
    for condition in conditions:
        values = [row for row in rows if row["condition"] == condition]
        if not values:
            continue
        mode, setting = condition_metadata(condition)
        item = {"condition": condition, "mode": mode, "setting": setting}
        for metric in METRICS:
            values_for_metric = np.asarray([row[metric] for row in values], dtype=float)
            item[f"{metric}_mean"] = float(values_for_metric.mean())
            item[f"{metric}_std"] = float(values_for_metric.std(ddof=1))
        summary.append(item)
    return summary


def plot_results(summary: list[dict], destination: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["condition"].removeprefix("m4-") for row in summary]
    x = np.arange(len(summary))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, metric, ylabel in zip(
        axes,
        ("mau_recall", "macro_f1"),
        ("Egyptian Mau recall (%)", "Macro-F1 (%)"),
        strict=True,
    ):
        means = [row[f"{metric}_mean"] * 100 for row in summary]
        deviations = [row[f"{metric}_std"] * 100 for row in summary]
        axis.bar(x, means, yerr=deviations, capsize=3)
        axis.set_xticks(x, labels, rotation=45, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def load_feature_lookups(
    data: dict,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    old_features = meeting3_eval.load_pool_features(
        data, args.device, args.batch_size, args.threads, args.allow_cpu
    )
    m4_features = load_m4_features(
        data, args.device, args.batch_size, args.threads, args.allow_cpu
    )
    return {**old_features, **m4_features}, m4_features


def run_validation(args: argparse.Namespace) -> None:
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    warnings.filterwarnings("error", category=ConvergenceWarning)
    data = validate_experiment(args.pools_dir.resolve())
    feature_lookup, _ = load_feature_lookups(data, args)
    pool_records = {
        M2_POOL: data["m2_records"],
        M3_SELECTED[0]: data["m3_records"][M3_SELECTED[0]],
        M3_SELECTED[1]: data["m3_records"][M3_SELECTED[1]],
        **data["m4_records"],
    }
    output_root = RESULTS_DIR / "validation"
    results = []
    for seed, split in zip(SEEDS, data["manifests"], strict=True):
        for condition in CONDITIONS:
            records = None if condition == "baseline" else pool_records[condition]
            result = train_condition(
                condition,
                seed,
                split,
                data["original_features"],
                feature_lookup,
                records,
                output_root,
            )
            results.append(result)
            print(
                f"{condition} seed={seed}: Mau recall={result['mau_recall']:.3f}, "
                f"macro-F1={result['macro_f1']:.3f}",
                flush=True,
            )
    summary = summarize_rows(results, CONDITIONS)
    write_csv(output_root / "validation_metrics.csv", results)
    write_csv(output_root / "validation_summary.csv", summary)
    write_json(
        output_root / "validation.json",
        {
            "seeds": list(SEEDS),
            "synthetic_budget_per_split": SYNTHETIC_BUDGET,
            "fixed_training_source_ids": data["source_ids"],
            "split_sizes": data["split_sizes"],
            "conditions": CONDITIONS,
            "prompt_distribution": data["prompt_distribution"],
            "summary": summary,
        },
    )
    plot_results(summary, output_root / "validation_comparison.png", "Meeting 4 validation")
    print(f"Validation results saved under {output_root}", flush=True)


def run_test(args: argparse.Namespace) -> None:
    validation_dir = RESULTS_DIR / "validation"
    summary_path = validation_dir / "validation_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError("Run Meeting 4 validation before choosing test pools.")
    validation = {row["condition"]: row for row in read_csv(summary_path)}
    for name in (args.inpaint_pool, args.outpaint_pool):
        if name not in validation:
            raise ValueError(f"{name} has no saved validation results.")

    selection = {
        "inpaint_pool": args.inpaint_pool,
        "outpaint_pool": args.outpaint_pool,
        "reason_inpaint": args.reason_inpaint,
        "reason_outpaint": args.reason_outpaint,
        "validation": {
            args.inpaint_pool: validation[args.inpaint_pool],
            args.outpaint_pool: validation[args.outpaint_pool],
        },
    }
    test_root = RESULTS_DIR / "test"
    test_root.mkdir(parents=True, exist_ok=True)
    selection_path = test_root / "selection.json"
    if selection_path.is_file():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if previous != selection:
            raise ValueError(
                "A different Meeting 4 test selection is already recorded; "
                "do not use test results to change the selection."
            )
    else:
        write_json(selection_path, selection)
    if (test_root / "test_metrics.csv").is_file():
        raise FileExistsError(
            f"Test results already exist under {test_root}; refusing to rerun."
        )

    data = validate_experiment(args.pools_dir.resolve())
    feature_lookup, _ = load_feature_lookups(data, args)
    all_records = {
        M2_POOL: data["m2_records"],
        M3_SELECTED[0]: data["m3_records"][M3_SELECTED[0]],
        M3_SELECTED[1]: data["m3_records"][M3_SELECTED[1]],
        **data["m4_records"],
    }
    chosen = [
        "baseline",
        M2_POOL,
        *M3_SELECTED,
        args.inpaint_pool,
        args.outpaint_pool,
    ]
    results = []
    for seed, split in zip(SEEDS, data["manifests"], strict=True):
        for condition in chosen:
            records = None if condition == "baseline" else all_records[condition]
            result = evaluate_test_condition(
                condition,
                seed,
                split,
                data["original_features"],
                feature_lookup,
                records,
                test_root,
            )
            results.append(result)
            print(
                f"{condition} seed={seed}: Mau recall={result['mau_recall']:.3f}, "
                f"macro-F1={result['macro_f1']:.3f}",
                flush=True,
            )
    summary = summarize_rows(results, chosen)
    write_csv(test_root / "test_metrics.csv", results)
    write_csv(test_root / "test_summary.csv", summary)
    write_json(test_root / "test.json", {"selection": selection, "summary": summary})
    plot_results(summary, test_root / "test_comparison.png", "Meeting 4 test")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-aware validation and testing for Meeting 4 pools."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate",
        help="Verify pools, hashes, source identity, preservation checks and splits.",
    )
    validate.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    validate.set_defaults(func=command_validate)

    train = commands.add_parser(
        "train",
        help="Extract Meeting 4 features and compare all pools on five validation splits.",
    )
    train.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    train.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train.add_argument("--allow-cpu", action="store_true")
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--threads", type=int, default=4)
    train.set_defaults(func=run_validation)

    test = commands.add_parser(
        "test",
        help="Test one validation-selected inpaint and outpaint pool.",
    )
    test.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    test.add_argument("--inpaint-pool", choices=INPAINT_POOLS, required=True)
    test.add_argument("--outpaint-pool", choices=OUTPAINT_POOLS, required=True)
    test.add_argument("--reason-inpaint", required=True)
    test.add_argument("--reason-outpaint", required=True)
    test.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    test.add_argument("--allow-cpu", action="store_true")
    test.add_argument("--batch-size", type=int, default=32)
    test.add_argument("--threads", type=int, default=4)
    test.set_defaults(func=run_test)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if getattr(args, "batch_size", 1) < 1:
        raise ValueError("--batch-size must be positive.")
    if getattr(args, "threads", 1) < 1:
        raise ValueError("--threads must be positive.")
    for attribute in ("reason_inpaint", "reason_outpaint"):
        if hasattr(args, attribute) and not getattr(args, attribute).strip():
            raise ValueError(f"--{attribute.replace('_', '-')} must not be empty.")
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
