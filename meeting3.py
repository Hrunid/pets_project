"""Prepare training-only source photos and generate Meeting 3 image pools."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
IP_ADAPTER_ID = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "models"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"
IMAGE_SIZE = 512
STRENGTHS = (0.3, 0.5, 0.7, 0.9)
IP_ADAPTER_SCALES = (0.3, 0.5, 0.7, 1.0)
DEFAULT_PROMPT = (
    "Photorealistic photograph of a single Egyptian Mau cat, short silver "
    "spotted coat, green eyes, natural proportions, realistic fur, soft "
    "natural light."
)
DEFAULT_NEGATIVE_PROMPT = (
    "illustration, painting, cartoon, text, watermark, multiple cats, "
    "deformed animal, extra limbs"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def make_bundle(args: argparse.Namespace) -> None:
    project_dir = args.project_dir.resolve()
    split_path = (project_dir / args.split_csv).resolve()
    if not split_path.is_relative_to(project_dir):
        raise ValueError("--split-csv must refer to a file inside --project-dir.")
    if not split_path.is_file():
        raise FileNotFoundError(f"Training split manifest not found: {split_path}")

    candidates = [
        row
        for row in read_csv(split_path)
        if row.get("breed") == "Egyptian_Mau"
        and row.get("label") == "4"
        and row.get("split") == "train"
    ]
    if len(candidates) < args.source_count:
        raise ValueError(
            f"Found {len(candidates)} Egyptian Mau training photos; "
            f"{args.source_count} are required."
        )

    rng = random.Random(args.source_seed)
    chosen = rng.sample(sorted(candidates, key=lambda row: row["path"]), args.source_count)
    source_rows = []
    image_paths = []
    for row in chosen:
        relative_path = PurePosixPath(row["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe path in split manifest: {row['path']}")
        source_path = project_dir.joinpath(*relative_path.parts).resolve()
        if not source_path.is_relative_to(project_dir) or not source_path.is_file():
            raise FileNotFoundError(f"Training photo not found: {source_path}")
        if sha256_file(source_path) != row["sha256"]:
            raise ValueError(f"Training photo checksum mismatch: {row['path']}")
        archive_name = f"images/{source_path.name}"
        source_rows.append(
            {
                "source_id": source_path.stem,
                "file": archive_name,
                "sha256": row["sha256"],
                "breed": row["breed"],
                "label": row["label"],
                "split": row["split"],
            }
        )
        image_paths.append((source_path, archive_name))

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "source_manifest.csv",
            csv_text(source_rows),
        )
        archive.writestr(
            "bundle.json",
            json.dumps(
                {
                    "split_manifest": split_path.relative_to(project_dir).as_posix(),
                    "source_seed": args.source_seed,
                    "source_count": len(source_rows),
                    "selection": "Egyptian Mau training rows only",
                },
                indent=2,
            )
            + "\n",
        )
        for source_path, archive_name in image_paths:
            archive.write(source_path, archive_name)
    print(f"Created {output} with {len(source_rows)} verified training photos.")
    print("Selected source photos:", ", ".join(row["source_id"] for row in source_rows))


def csv_text(rows: list[dict[str, str]]) -> str:
    from io import StringIO

    stream = StringIO(newline="")
    columns = ("source_id", "file", "sha256", "breed", "label", "split")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def load_sources(input_dir: Path, expected_count: int) -> list[dict]:
    manifest_path = input_dir / "source_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}; extract the generated source ZIP first."
        )
    rows = read_csv(manifest_path)
    if len(rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} source photos; found {len(rows)} "
            "in source_manifest.csv."
        )

    sources = []
    seen_ids = set()
    for row in rows:
        if (
            row.get("breed") != "Egyptian_Mau"
            or row.get("label") != "4"
            or row.get("split") != "train"
        ):
            raise ValueError(
                f"Source {row.get('source_id')!r} is not an Egyptian Mau "
                "training photo."
            )
        source_id = row.get("source_id", "")
        if not source_id or source_id in seen_ids:
            raise ValueError(f"Missing or duplicate source ID: {source_id!r}")
        seen_ids.add(source_id)

        relative_path = PurePosixPath(row.get("file", ""))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe image path in source manifest: {row.get('file')}")
        image_path = input_dir.joinpath(*relative_path.parts).resolve()
        if not image_path.is_relative_to(input_dir.resolve()) or not image_path.is_file():
            raise FileNotFoundError(f"Source image not found: {image_path}")
        if sha256_file(image_path) != row.get("sha256"):
            raise ValueError(f"Source image checksum mismatch: {image_path.name}")

        from PIL import Image

        with Image.open(image_path) as image:
            image.verify()
        sources.append({**row, "path": image_path})
    return sorted(sources, key=lambda row: row["source_id"])


def select_device(torch, requested: str, allow_cpu: bool):
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this runtime.")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError(
            "No GPU is available. In Colab, select Runtime > Change runtime type > "
            "T4 GPU, reconnect, and rerun. CPU generation is disabled unless "
            "--allow-cpu is explicitly passed."
        )
    if device.type == "cpu":
        print("Warning: image generation on CPU will be very slow.", file=sys.stderr)
    return device


def load_pipeline(torch, mode: str, device):
    from diffusers import (
        AutoPipelineForImage2Image,
        AutoPipelineForText2Image,
        DPMSolverMultistepScheduler,
    )

    pipeline_type = (
        AutoPipelineForImage2Image if mode == "img2img" else AutoPipelineForText2Image
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    load_options = {
        "revision": MODEL_REVISION,
        "dtype": dtype,
    }
    if dtype == torch.float16:
        load_options["variant"] = "fp16"
    pipeline = pipeline_type.from_pretrained(MODEL_ID, **load_options)
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
        pipeline.scheduler.config
    )
    if mode == "ip-adapter":
        pipeline.load_ip_adapter(
            IP_ADAPTER_ID,
            subfolder=IP_ADAPTER_SUBFOLDER,
            weight_name=IP_ADAPTER_WEIGHT,
        )
    if device.type == "cuda":
        pipeline.enable_model_cpu_offload()
        if mode == "img2img":
            pipeline.enable_attention_slicing()
    else:
        pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, dtype


def prepare_image(image_path: Path):
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        original_size = image.size
        resized = ImageOps.contain(
            image.convert("RGB"),
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.LANCZOS,
        )
    width = max(64, (resized.width // 8) * 8)
    height = max(64, (resized.height // 8) * 8)
    prepared = resized.resize((width, height), Image.Resampling.LANCZOS)
    return prepared, original_size


def pool_configuration(
    mode: str,
    value: float,
    sources: list[dict],
    args: argparse.Namespace,
) -> dict:
    configuration = {
        "name": pool_name(mode, value),
        "mode": mode,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "count_per_source": args.count_per_source,
        "source_ids": [source["source_id"] for source in sources],
        "source_sha256": {source["source_id"]: source["sha256"] for source in sources},
    }
    if mode == "img2img":
        configuration["strength"] = value
        configuration["effective_steps"] = round(args.steps * value)
    else:
        configuration.update(
            {
                "ip_adapter_id": IP_ADAPTER_ID,
                "ip_adapter_subfolder": IP_ADAPTER_SUBFOLDER,
                "ip_adapter_weight": IP_ADAPTER_WEIGHT,
                "ip_adapter_scale": value,
            }
        )
    return configuration


def pool_name(mode: str, value: float) -> str:
    label = "strength" if mode == "img2img" else "scale"
    return f"m3-{mode}-{label}-{value:.1f}"


def image_schedule(sources: list[dict], count_per_source: int) -> list[dict]:
    return [
        source
        for _ in range(count_per_source)
        for source in sources
    ]


def generate_pool(
    torch,
    pipeline,
    device,
    mode: str,
    value: float,
    sources: list[dict],
    args: argparse.Namespace,
    environment: dict,
) -> int:
    configuration = pool_configuration(mode, value, sources, args)
    pool_dir = args.output_dir / configuration["name"]
    pool_dir.mkdir(parents=True, exist_ok=True)
    settings_path = pool_dir / "settings.json"
    if settings_path.is_file():
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        if saved != configuration:
            raise ValueError(
                f"{pool_dir} already has different settings. Choose another "
                "output directory rather than mixing experiment configurations."
            )
    else:
        write_json(settings_path, configuration)
    write_json(pool_dir / "environment.json", environment)

    manifest_path = pool_dir / "manifest.jsonl"
    records_by_index = {}
    if manifest_path.is_file():
        for record in (
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ):
            records_by_index[int(record["index"])] = record

    if mode == "ip-adapter":
        pipeline.set_ip_adapter_scale(value)

    schedule = image_schedule(sources, args.count_per_source)
    errors = 0
    for index, source in enumerate(schedule):
        image_name = f"{configuration['name']}-{index:04d}.png"
        image_path = pool_dir / "images" / image_name
        previous = records_by_index.get(index)
        if (
            previous
            and previous.get("source_id") == source["source_id"]
            and previous.get("status") in ("ok", "safety_blocked")
            and image_path.is_file()
        ):
            continue

        try:
            source_image, original_size = prepare_image(source["path"])
            seed = args.seed + index
            call_options = {
                "prompt": args.prompt,
                "negative_prompt": args.negative_prompt or None,
                "num_inference_steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "width": source_image.width,
                "height": source_image.height,
                "generator": torch.Generator(device="cpu").manual_seed(seed),
            }
            if mode == "img2img":
                call_options.update(image=source_image, strength=value)
            else:
                call_options["ip_adapter_image"] = source_image

            started = time.monotonic()
            result = pipeline(**call_options)
            generated = result.images[0]
            flags = getattr(result, "nsfw_content_detected", None)
            blocked = bool(flags and flags[0])
            image_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = image_path.with_suffix(".tmp.png")
            generated.save(temporary)
            temporary.replace(image_path)
            record = {
                "index": index,
                "source_id": source["source_id"],
                "source_file": source["file"],
                "source_sha256": source["sha256"],
                "file": f"images/{image_name}",
                "seed": seed,
                "width": generated.width,
                "height": generated.height,
                "source_original_width": original_size[0],
                "source_original_height": original_size[1],
                "status": "safety_blocked" if blocked else "ok",
                "seconds": round(time.monotonic() - started, 2),
            }
        except (OSError, RuntimeError) as error:
            if image_path.is_file():
                image_path.unlink()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            record = {
                "index": index,
                "source_id": source["source_id"],
                "source_file": source["file"],
                "seed": args.seed + index,
                "file": None,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
            errors += 1
            print(
                f"{configuration['name']} {index + 1}/{len(schedule)} failed: "
                f"{record['error']}",
                file=sys.stderr,
                flush=True,
            )

        records_by_index[index] = record
        write_jsonl(manifest_path, [records_by_index[key] for key in sorted(records_by_index)])
        print(
            f"{configuration['name']}: {index + 1}/{len(schedule)} "
            f"{record['status']} source={source['source_id']}",
            flush=True,
        )

    records = [records_by_index[key] for key in sorted(records_by_index)]
    create_contact_sheet(pool_dir, records, sources)
    usable = sum(record["status"] == "ok" for record in records)
    blocked = sum(record["status"] == "safety_blocked" for record in records)
    print(
        f"{configuration['name']}: {usable} usable, {blocked} safety-blocked, "
        f"{errors} failed; saved to {pool_dir}",
        flush=True,
    )
    return errors


def create_contact_sheet(pool_dir: Path, records: list[dict], sources: list[dict]) -> None:
    from PIL import Image, ImageDraw, ImageOps

    columns = 4
    cell_width, cell_height = 440, 220
    sheet = Image.new(
        "RGB",
        (columns * cell_width, ((len(records) + columns - 1) // columns) * cell_height),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    source_paths = {source["source_id"]: source["path"] for source in sources}
    for position, record in enumerate(records):
        x = (position % columns) * cell_width
        y = (position // columns) * cell_height
        for offset, path in (
            (0, source_paths.get(record.get("source_id"))),
            (cell_width // 2, pool_dir / record["file"] if record.get("file") else None),
        ):
            if path and path.is_file():
                with Image.open(path) as image:
                    thumb = ImageOps.contain(
                        image.convert("RGB"),
                        (cell_width // 2 - 12, cell_height - 42),
                        method=Image.Resampling.LANCZOS,
                    )
                sheet.paste(
                    thumb,
                    (
                        x + offset + (cell_width // 2 - thumb.width) // 2,
                        y + (cell_height - 34 - thumb.height) // 2,
                    ),
                )
            else:
                draw.rectangle(
                    (x + offset, y, x + offset + cell_width // 2 - 1, y + cell_height - 36),
                    fill="#dddddd",
                )
        draw.text(
            (x + 5, y + cell_height - 30),
            f"{record.get('index', position):03d} {record.get('source_id')} "
            f"seed={record.get('seed')} {record.get('status')}",
            fill="black",
        )
        draw.text((x + 5, y + cell_height - 15), "source", fill="#555555")
        draw.text((x + cell_width // 2 + 5, y + cell_height - 15), "generated", fill="#555555")
    sheet.save(pool_dir / "contact-sheet.jpg", quality=88)


def generate(args: argparse.Namespace) -> None:
    import torch
    import diffusers

    args.input_dir = args.input_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    sources = load_sources(args.input_dir, args.source_count)
    device = select_device(torch, args.device, args.allow_cpu)
    environment = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": "float16" if device.type == "cuda" else "float32",
        "torch": str(torch.__version__),
        "diffusers": str(diffusers.__version__),
    }
    modes = ("img2img", "ip-adapter") if args.mode == "all" else (args.mode,)
    failures = 0
    for mode in modes:
        pipeline, dtype = load_pipeline(torch, mode, device)
        environment["dtype"] = str(dtype).replace("torch.", "")
        values = STRENGTHS if mode == "img2img" else IP_ADAPTER_SCALES
        for value in values:
            failures += generate_pool(
                torch, pipeline, device, mode, value, sources, args, environment
            )
        del pipeline
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(
            f"{failures} generation attempts failed. Review the error records in "
            "each pool's manifest.jsonl before using the results."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Meeting 3: prepare verified training photos or generate img2img/IP-Adapter sweeps."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    bundle = commands.add_parser(
        "bundle",
        help="Create a ZIP with a reproducible sample of Egyptian Mau training photos.",
    )
    bundle.add_argument("--project-dir", type=Path, default=ROOT)
    bundle.add_argument(
        "--split-csv",
        default="manifests/meeting2/iteration_1.csv",
        help="Training split CSV relative to --project-dir.",
    )
    bundle.add_argument("--source-count", type=int, default=15)
    bundle.add_argument("--source-seed", type=int, default=20261201)
    bundle.add_argument("--output", type=Path, default=Path("data/meeting3_training_sources.zip"))
    bundle.set_defaults(func=make_bundle)

    run = commands.add_parser("generate", help="Generate all Meeting 3 comparison pools.")
    run.add_argument("--input-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, default=Path("data/pools"))
    run.add_argument(
        "--mode",
        choices=("all", "img2img", "ip-adapter"),
        default="all",
        help="Generate both sweeps (default) or only one mode.",
    )
    run.add_argument("--source-count", type=int, default=15)
    run.add_argument("--count-per-source", type=int, default=4)
    run.add_argument("--seed", type=int, default=20261201)
    run.add_argument("--steps", type=int, default=30)
    run.add_argument("--guidance-scale", type=float, default=7.5)
    run.add_argument("--prompt", default=DEFAULT_PROMPT)
    run.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    run.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    run.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow very slow CPU generation.",
    )
    run.set_defaults(func=generate)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if getattr(args, "source_count", 1) < 1:
        raise ValueError("--source-count must be positive.")
    if getattr(args, "count_per_source", 1) < 1:
        raise ValueError("--count-per-source must be positive.")
    if getattr(args, "steps", 1) < 1:
        raise ValueError("--steps must be positive.")
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
