"""Leakage-aware validation and test evaluation for Meeting 3 image pools."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path, PurePosixPath

import numpy as np

import meeting2

ROOT = Path(__file__).resolve().parent
DEFAULT_POOLS_DIR = ROOT / "data" / "pools"
RESULTS_DIR = ROOT / "results" / "meeting3"
FEATURE_CACHE = ROOT / "cache" / "meeting3_features.npz"
SEEDS = meeting2.SEEDS
SYNTHETIC_BUDGET = meeting2.SYNTHETIC_BUDGET
M2_POOL = "m2-guidance-2"
IMG2IMG_POOLS = {
    "m3-img2img-strength-0.3": 0.3,
    "m3-img2img-strength-0.5": 0.5,
    "m3-img2img-strength-0.7": 0.7,
    "m3-img2img-strength-0.9": 0.9,
}
IP_ADAPTER_POOLS = {
    "m3-ip-adapter-scale-0.3": 0.3,
    "m3-ip-adapter-scale-0.5": 0.5,
    "m3-ip-adapter-scale-0.7": 0.7,
    "m3-ip-adapter-scale-1.0": 1.0,
}
M3_POOLS = {**IMG2IMG_POOLS, **IP_ADAPTER_POOLS}
CONDITIONS = ["baseline", M2_POOL, *M3_POOLS]
METRICS = meeting2.METRIC_NAMES[:3]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: object) -> None:
    meeting2.write_json(path, value)


def write_csv(path: Path, rows: list[dict]) -> None:
    meeting2.write_csv(path, rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_pool_file(pool_dir: Path, file_name: str) -> Path:
    relative = PurePosixPath(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe pool image path: {file_name}")
    path = pool_dir.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(pool_dir.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Pool image is missing or outside its pool: {path}")
    return path


def load_selection() -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    rows = meeting2.read_selection()
    if len(rows) != 910 or len({row["path"] for row in rows}) != 910:
        raise ValueError("Expected 910 uniquely named selected original images.")
    counts = {
        label: sum(row["label"] == label for row in rows)
        for label in range(8)
    }
    if counts != {**{label: 120 for label in range(8)}, 4: 70}:
        raise ValueError(f"Unexpected selected-image class counts: {counts}")
    by_source = {
        PurePosixPath(row["path"]).stem: row
        for row in rows
        if row["label"] == 4
    }
    by_path = {row["path"]: row for row in rows}
    return rows, by_source, by_path


def load_base_features(rows: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
    path = ROOT / "features.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing original-image feature cache: {path}")
    with np.load(path) as cache:
        cached_paths = [str(value) for value in cache["paths"].tolist()]
        cached_hashes = [str(value) for value in cache["sha256"].tolist()]
        features = cache["X"].copy()
    if len(cached_paths) != len(set(cached_paths)) or len(cached_paths) != len(cached_hashes):
        raise ValueError("features.npz contains duplicate or inconsistent entries.")
    lookup = {
        image_path: (index, cached_hashes[index])
        for index, image_path in enumerate(cached_paths)
    }
    originals = {}
    for row in rows:
        cached = lookup.get(row["path"])
        if cached is None or cached[1] != row["sha256"]:
            raise ValueError(
                f"features.npz does not match the selected originals at {row['path']}."
            )
        originals[row["path"]] = features[cached[0]]
    return originals, {"paths": cached_paths, "sha256": cached_hashes}


def load_m3_pools(
    pools_dir: Path,
    selected_by_source: dict[str, dict],
) -> tuple[dict[str, list[dict]], list[str], dict[str, dict]]:
    records_by_pool = {}
    image_paths = []
    settings_by_pool = {}
    expected_source_ids = None
    expected_source_hashes = None

    for name in M3_POOLS:
        pool_dir = pools_dir / name
        settings_path = pool_dir / "settings.json"
        manifest_path = pool_dir / "manifest.jsonl"
        if not settings_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Incomplete Meeting 3 pool: {pool_dir}")
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if settings.get("name") != name:
            raise ValueError(f"Pool settings name does not match directory {name!r}.")
        source_ids = settings.get("source_ids")
        source_hashes = settings.get("source_sha256")
        if not isinstance(source_ids, list) or len(source_ids) != 15:
            raise ValueError(f"{name} must list exactly 15 source photos.")
        if len(set(source_ids)) != len(source_ids) or not isinstance(source_hashes, dict):
            raise ValueError(f"{name} has invalid source IDs or hashes.")
        if set(source_hashes) != set(source_ids):
            raise ValueError(f"{name} source IDs do not match its source hashes.")
        if expected_source_ids is None:
            expected_source_ids = source_ids
            expected_source_hashes = source_hashes
        elif (
            source_ids != expected_source_ids
            or source_hashes != expected_source_hashes
        ):
            raise ValueError("Meeting 3 pools do not use the same source photos.")
        for source_id in source_ids:
            source = selected_by_source.get(source_id)
            if (
                source is None
                or source["label"] != 4
                or source["sha256"] != source_hashes[source_id]
            ):
                raise ValueError(
                    f"{name} source {source_id!r} is not a matching selected "
                    "Egyptian Mau image."
                )

        raw_records = meeting2.read_jsonl(manifest_path)
        expected_attempts = len(source_ids) * int(settings.get("count_per_source", 0))
        indices = [int(record["index"]) for record in raw_records]
        if (
            len(raw_records) != expected_attempts
            or len(set(indices)) != len(indices)
            or set(indices) != set(range(expected_attempts))
        ):
            raise ValueError(f"{name} manifest does not contain every expected attempt.")

        usable = []
        for record in sorted(raw_records, key=lambda item: int(item["index"])):
            if record.get("status") != "ok" or not record.get("file"):
                continue
            index = int(record["index"])
            expected_source = source_ids[index % len(source_ids)]
            if record.get("source_id") != expected_source:
                raise ValueError(
                    f"{name} attempt {index} does not match the recorded source schedule."
                )
            path = safe_pool_file(pool_dir, record["file"])
            usable_record = {
                **record,
                "sample_id": f"{name}-{index:04d}",
                "sha256": sha256_file(path),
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


def load_m2_pool(pools_dir: Path) -> tuple[list[dict], list[str]]:
    pool_dir = pools_dir / M2_POOL
    settings_path = pool_dir / "pool.json"
    manifest_path = pool_dir / "manifest.jsonl"
    if not settings_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Meeting 2 comparison pool: {pool_dir}")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if settings.get("name") != M2_POOL:
        raise ValueError(f"Unexpected settings in Meeting 2 pool {pool_dir}.")
    usable = []
    for record in meeting2.read_jsonl(manifest_path):
        if record.get("status") != "ok" or not record.get("file"):
            continue
        path = safe_pool_file(pool_dir, record["file"])
        actual_hash = sha256_file(path)
        if actual_hash != record.get("sha256"):
            raise ValueError(f"Generated image hash mismatch: {path}")
        usable.append(
            {
                **record,
                "sha256": actual_hash,
                "path": path.relative_to(ROOT).as_posix(),
            }
        )
    usable.sort(key=lambda item: int(item["index"]))
    if len(usable) < SYNTHETIC_BUDGET:
        raise ValueError(
            f"{M2_POOL} has only {len(usable)} usable images; "
            f"{SYNTHETIC_BUDGET} are required."
        )
    return usable, [record["path"] for record in usable]


def make_splits(
    rows: list[dict],
    source_ids: list[str],
    by_source: dict[str, dict],
) -> list[list[dict]]:
    fixed_sources = {by_source[source_id]["path"] for source_id in source_ids}
    manifests = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        split = []
        for label in range(8):
            pool = [row for row in rows if row["label"] == label]
            if label == 4:
                pinned = [row for row in pool if row["path"] in fixed_sources]
                remaining = [row for row in pool if row["path"] not in fixed_sources]
                if len(pinned) != 15 or len(remaining) != 55:
                    raise ValueError("Could not isolate the 15 fixed Mau training sources.")
                remaining = [remaining[int(i)] for i in rng.permutation(len(remaining))]
                assignments = (
                    [("train", row) for row in pinned]
                    + [("train", row) for row in remaining[:5]]
                    + [("val", row) for row in remaining[5:25]]
                    + [("test", row) for row in remaining[25:]]
                )
            else:
                permutation = rng.permutation(len(pool))
                shuffled = [pool[int(index)] for index in permutation]
                assignments = (
                    [("test", row) for row in shuffled[:30]]
                    + [("val", row) for row in shuffled[30:50]]
                    + [("train", row) for row in shuffled[50:]]
                )
            split.extend({**row, "split": role} for role, row in assignments)

        for label in range(8):
            counts = {
                role: sum(row["label"] == label and row["split"] == role for row in split)
                for role in ("train", "val", "test")
            }
            expected = {"train": 20 if label == 4 else 70, "val": 20, "test": 30}
            if counts != expected:
                raise ValueError(f"Unexpected M3 split counts for label {label}: {counts}")
        train_paths = {row["path"] for row in split if row["split"] == "train"}
        if not fixed_sources.issubset(train_paths):
            raise ValueError(f"Seed {seed} puts a generation source outside training.")
        manifests.append(split)
    return manifests


def persist_splits(manifests: list[list[dict]]) -> None:
    split_dir = RESULTS_DIR / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for seed, rows in zip(SEEDS, manifests, strict=True):
        write_csv(split_dir / f"seed-{seed}.csv", rows)


def validate_experiment(pools_dir: Path) -> dict:
    rows, selected_by_source, _ = load_selection()
    originals, base_cache_info = load_base_features(rows)
    m3_records, m3_paths, m3_settings = load_m3_pools(pools_dir, selected_by_source)
    m2_records, m2_paths = load_m2_pool(pools_dir)
    source_ids = m3_settings[next(iter(M3_POOLS))]["source_ids"]
    manifests = make_splits(rows, source_ids, selected_by_source)
    persist_splits(manifests)

    split_sizes = []
    for seed, split in zip(SEEDS, manifests, strict=True):
        split_sizes.append(
            {
                "seed": seed,
                "train": sum(row["split"] == "train" for row in split),
                "validation": sum(row["split"] == "val" for row in split),
                "test": sum(row["split"] == "test" for row in split),
                "mau_train_sources": sum(
                    row["label"] == 4
                    and row["split"] == "train"
                    and PurePosixPath(row["path"]).stem in source_ids
                    for row in split
                ),
            }
        )
    return {
        "rows": rows,
        "selected_by_source": selected_by_source,
        "original_features": originals,
        "base_cache_info": base_cache_info,
        "m3_records": m3_records,
        "m2_records": m2_records,
        "m3_image_paths": m3_paths,
        "m2_image_paths": m2_paths,
        "manifests": manifests,
        "source_ids": source_ids,
        "split_sizes": split_sizes,
        "settings": m3_settings,
    }


def command_validate(args: argparse.Namespace) -> None:
    data = validate_experiment(args.pools_dir.resolve())
    print(
        f"Validated {len(data['rows'])} originals, {len(M3_POOLS)} Meeting 3 pools "
        f"({sum(len(records) for records in data['m3_records'].values())} usable "
        f"images), and {len(data['m2_records'])} usable Meeting 2 images."
    )
    print(
        f"Five splits saved under {RESULTS_DIR / 'splits'}; each keeps all "
        f"{len(data['source_ids'])} generation sources in the training split."
    )


def choose_device(torch, requested: str, allow_cpu: bool):
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError(
            "Feature extraction requires a GPU by default. In Colab, select a GPU "
            "runtime or explicitly pass --allow-cpu for a slow CPU run."
        )
    return device


def extract_pool_features(
    paths: list[str],
    hashes: list[str],
    device_name: str,
    batch_size: int,
    threads: int,
    allow_cpu: bool,
) -> tuple[np.ndarray, dict]:
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18

    device = choose_device(torch, device_name, allow_cpu)
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    torch.hub.set_dir(str(ROOT / "cache" / "torch"))
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    transform = weights.transforms()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            tensors = []
            for relative_path in paths[start : start + batch_size]:
                with Image.open(ROOT / relative_path) as image:
                    tensors.append(transform(image.convert("RGB")))
            batch = torch.stack(tensors).to(device)
            batches.append(model(batch).cpu().numpy())
            print(f"Extracted features for {min(start + batch_size, len(paths))}/{len(paths)}")
    features = np.concatenate(batches, axis=0)
    environment = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "weights": str(weights),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_size": batch_size,
        "threads": threads,
        "paths": paths,
        "sha256": hashes,
    }
    return features, environment


def load_pool_features(
    data: dict,
    device: str,
    batch_size: int,
    threads: int,
    allow_cpu: bool,
) -> dict[str, np.ndarray]:
    paths = [*data["m3_image_paths"], *data["m2_image_paths"]]
    path_hashes = {}
    for name in M3_POOLS:
        for record in data["m3_records"][name]:
            path_hashes[record["path"]] = record["sha256"]
    for record in data["m2_records"]:
        path_hashes[record["path"]] = record["sha256"]
    hashes = [path_hashes[path] for path in paths]

    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    cached = None
    if FEATURE_CACHE.is_file():
        with np.load(FEATURE_CACHE) as archive:
            if (
                [str(value) for value in archive["paths"].tolist()] == paths
                and [str(value) for value in archive["sha256"].tolist()] == hashes
            ):
                cached = archive["X"].copy()
    if cached is None:
        cached, environment = extract_pool_features(
            paths, hashes, device, batch_size, threads, allow_cpu
        )
        np.savez_compressed(FEATURE_CACHE, paths=paths, sha256=hashes, X=cached)
        write_json(RESULTS_DIR / "feature_environment.json", environment)
    return {path: cached[index] for index, path in enumerate(paths)}


def summarize_rows(rows: list[dict]) -> list[dict]:
    summary = []
    for condition in CONDITIONS:
        values = [row for row in rows if row["condition"] == condition]
        if not values:
            continue
        setting = values[0]["setting"]
        row = {"condition": condition, "mode": values[0]["mode"], "setting": setting}
        for metric in METRICS:
            metric_values = np.asarray([item[metric] for item in values], dtype=float)
            row[f"{metric}_mean"] = float(metric_values.mean())
            row[f"{metric}_std"] = float(metric_values.std(ddof=1))
        summary.append(row)
    return summary


def condition_metadata(name: str) -> tuple[str, float | str | None]:
    if name == "baseline":
        return "real-only", None
    if name == M2_POOL:
        return "meeting2", 2.0
    if name in IMG2IMG_POOLS:
        return "img2img", IMG2IMG_POOLS[name]
    return "ip-adapter", IP_ADAPTER_POOLS[name]


def selected_training_records(
    records: list[dict],
    seed: int,
) -> list[dict]:
    return random.Random(seed + 100_000).sample(records, SYNTHETIC_BUDGET)


def train_condition(
    condition: str,
    seed: int,
    split: list[dict],
    original_features: dict[str, np.ndarray],
    pool_features: dict[str, np.ndarray],
    pool_records: list[dict] | None,
    run_root: Path,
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
        {"path": row["path"], "label": row["label"], "sample_id": ""}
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
    folder = run_root / condition / f"seed-{seed}"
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
            {
                "observation": index,
                **observation,
            }
            for index, observation in enumerate(observations)
        ],
    )
    meeting2.save_predictions(folder / "val_predictions.csv", val_rows, probabilities)
    write_json(folder / "val_metrics.json", result)
    return result


def plot_validation(summary: list[dict], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = next(row for row in summary if row["condition"] == "baseline")
    m2 = next(row for row in summary if row["condition"] == M2_POOL)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    for column, (mode, pools, values) in enumerate(
        (
            ("img2img strength", IMG2IMG_POOLS, sorted(IMG2IMG_POOLS.values())),
            ("IP-Adapter scale", IP_ADAPTER_POOLS, sorted(IP_ADAPTER_POOLS.values())),
        )
    ):
        for row_index, metric in enumerate(("mau_recall", "macro_f1")):
            axis = axes[row_index, column]
            selected = {
                item["condition"]: item
                for item in summary
                if item["condition"] in pools
            }
            points = [selected[name] for name in pools if name in selected]
            axis.errorbar(
                [float(item["setting"]) for item in points],
                [100 * item[f"{metric}_mean"] for item in points],
                yerr=[100 * item[f"{metric}_std"] for item in points],
                marker="o",
                capsize=4,
                label="Meeting 3 mean ± SD",
            )
            axis.axhline(
                100 * baseline[f"{metric}_mean"],
                linestyle="--",
                label="Real-only baseline",
            )
            axis.axhline(
                100 * m2[f"{metric}_mean"],
                linestyle=":",
                label="Meeting 2 m2-guidance-2",
            )
            axis.set(
                title=f"{mode}: {metric.replace('_', ' ')}",
                xlabel="Setting",
                ylabel="Percent",
                xticks=values,
                ylim=(0, 100),
            )
            axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize="small")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run_validation(args: argparse.Namespace) -> None:
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    warnings.filterwarnings("error", category=ConvergenceWarning)
    pools_dir = args.pools_dir.resolve()
    data = validate_experiment(pools_dir)
    feature_lookup = load_pool_features(
        data, args.device, args.batch_size, args.threads, args.allow_cpu
    )
    records_by_condition = {
        **data["m3_records"],
        M2_POOL: data["m2_records"],
    }
    results = []
    run_root = RESULTS_DIR / "validation"
    for seed, split in zip(SEEDS, data["manifests"], strict=True):
        for condition in CONDITIONS:
            records = records_by_condition.get(condition)
            result = train_condition(
                condition,
                seed,
                split,
                data["original_features"],
                feature_lookup,
                records,
                run_root,
            )
            results.append(result)
            print(
                f"{condition} seed={seed}: Mau recall={result['mau_recall']:.3f}, "
                f"macro-F1={result['macro_f1']:.3f}",
                flush=True,
            )

    summary = summarize_rows(results)
    write_csv(run_root / "validation_metrics.csv", results)
    write_csv(run_root / "validation_summary.csv", summary)
    write_json(
        run_root / "validation.json",
        {
            "seeds": list(SEEDS),
            "synthetic_budget_per_split": SYNTHETIC_BUDGET,
            "fixed_training_source_ids": data["source_ids"],
            "split_sizes": data["split_sizes"],
            "conditions": CONDITIONS,
            "summary": summary,
        },
    )
    plot_validation(summary, run_root / "validation_sweeps.png")
    print(f"Validation results saved under {run_root}", flush=True)


def run_test(args: argparse.Namespace) -> None:
    validation_dir = RESULTS_DIR / "validation"
    summary_path = validation_dir / "validation_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            "Run the validation command before testing or selecting any pools."
        )
    validation = {row["condition"]: row for row in read_csv(summary_path)}
    for name in (args.img2img_pool, args.ip_adapter_pool):
        if name not in validation:
            raise ValueError(f"{name} has no saved validation results.")

    pools_dir = args.pools_dir.resolve()
    data = validate_experiment(pools_dir)
    selection = {
        "img2img_pool": args.img2img_pool,
        "ip_adapter_pool": args.ip_adapter_pool,
        "reason_img2img": args.reason_img2img,
        "reason_ip_adapter": args.reason_ip_adapter,
        "validation": {
            args.img2img_pool: validation[args.img2img_pool],
            args.ip_adapter_pool: validation[args.ip_adapter_pool],
        },
    }
    test_root = RESULTS_DIR / "test"
    test_root.mkdir(parents=True, exist_ok=True)
    selection_path = test_root / "selection.json"
    if selection_path.is_file():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if previous != selection:
            raise ValueError(
                "A different test selection is already recorded. Do not use test "
                "results to change the selection."
            )
    else:
        write_json(selection_path, selection)
    if (test_root / "test_metrics.csv").is_file():
        raise FileExistsError(
            f"Test results already exist under {test_root}; refusing to rerun "
            "the held-out evaluation."
        )

    feature_lookup = load_pool_features(
        data, args.device, args.batch_size, args.threads, args.allow_cpu
    )
    pool_records = {
        **data["m3_records"],
        M2_POOL: data["m2_records"],
    }
    chosen = ["baseline", M2_POOL, args.img2img_pool, args.ip_adapter_pool]
    results = []
    for seed, split in zip(SEEDS, data["manifests"], strict=True):
        for condition in chosen:
            records = None if condition == "baseline" else pool_records[condition]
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
    summary = summarize_rows(results)
    write_csv(test_root / "test_metrics.csv", results)
    write_csv(test_root / "test_summary.csv", summary)
    write_json(test_root / "test.json", {"selection": selection, "summary": summary})
    plot_test(summary, test_root / "test_comparison.png")


def evaluate_test_condition(
    condition: str,
    seed: int,
    split: list[dict],
    original_features: dict[str, np.ndarray],
    pool_features: dict[str, np.ndarray],
    pool_records: list[dict] | None,
    test_root: Path,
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
    observations = [
        {"path": row["path"], "label": row["label"], "sample_id": ""}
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
            }
            for record in selected
        )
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
        "n_train": len(observations),
        **metrics,
    }
    folder = test_root / condition / f"seed-{seed}"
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
    meeting2.save_predictions(folder / "test_predictions.csv", test_rows, probabilities)
    write_json(folder / "test_metrics.json", result)
    return result


def plot_test(summary: list[dict], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric in zip(axes, ("mau_recall", "macro_f1"), strict=True):
        for row in summary:
            axis.errorbar(
                row["condition"],
                100 * row[f"{metric}_mean"],
                yerr=100 * row[f"{metric}_std"],
                marker="o",
                capsize=4,
            )
        axis.set(
            title=metric.replace("_", " "),
            ylabel="Percent",
            ylim=(0, 100),
        )
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-aware validation and test evaluation for Meeting 3 pools."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser(
        "validate",
        help="Check pool manifests, hashes, split counts, and training-only sources.",
    )
    validate.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    validate.set_defaults(func=command_validate)

    train = commands.add_parser(
        "train",
        help="Extract pool features and run five paired validation splits.",
    )
    train.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    train.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train.add_argument("--allow-cpu", action="store_true")
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--threads", type=int, default=4)
    train.set_defaults(func=run_validation)

    test = commands.add_parser(
        "test",
        help="Test one validation-selected pool per mode and the matched baselines.",
    )
    test.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    test.add_argument("--img2img-pool", choices=tuple(IMG2IMG_POOLS), required=True)
    test.add_argument("--ip-adapter-pool", choices=tuple(IP_ADAPTER_POOLS), required=True)
    test.add_argument("--reason-img2img", required=True)
    test.add_argument("--reason-ip-adapter", required=True)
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
    if hasattr(args, "reason_img2img") and (
        not args.reason_img2img.strip() or not args.reason_ip_adapter.strip()
    ):
        raise ValueError("Both selection reasons must be non-empty.")
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
