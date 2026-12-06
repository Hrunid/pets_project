"""Generate Meeting 4 inpainting and outpainting pools in a GPU notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import meeting2

ROOT = Path(__file__).resolve().parent
DEFAULT_POOLS_DIR = ROOT / "data" / "pools"
ANNOTATIONS_URL = "https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz"
ANNOTATIONS_ARCHIVE = ROOT / "cache" / "meeting4" / "annotations.tar.gz"
TRIMAPS_DIR = ROOT / "cache" / "meeting4" / "trimaps"
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
IMAGE_SIZE = 512
DEFAULT_SINGLE_PROMPT = (
    "Photorealistic photograph of the same Egyptian Mau cat with its short "
    "silver spotted coat and green eyes, in a calm modern living room with a "
    "beige sofa and soft natural window light. Realistic home interior."
)
DEFAULT_MULTI_PROMPTS = (
    "Photorealistic photograph of the same Egyptian Mau cat with its short "
    "silver spotted coat and green eyes, in a calm modern living room with a "
    "beige sofa and soft natural window light. Realistic home interior.",
    "Photorealistic photograph of the same Egyptian Mau cat with its short "
    "silver spotted coat and green eyes, sitting beside a bright window with "
    "soft daylight and a simple houseplant. Realistic home interior.",
    "Photorealistic photograph of the same Egyptian Mau cat with its short "
    "silver spotted coat and green eyes, in a quiet garden with natural green "
    "foliage and soft daylight. Realistic outdoor setting.",
)
DEFAULT_OUTPAINT_PROMPT = (
    "Photorealistic photograph of the same Egyptian Mau cat with a short "
    "silver spotted coat and green eyes. Seamlessly extend the existing photo "
    "with a believable quiet home setting, natural light and realistic detail."
)
DEFAULT_NEGATIVE_PROMPT = (
    "illustration, painting, cartoon, text, watermark, extra animal, "
    "duplicate cat, deformed animal, extra limbs, frame, collage"
)
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_sources(pools_dir: Path, selected_ids: list[str] | None) -> list[dict]:
    settings_path = pools_dir / "m3-img2img-strength-0.3" / "settings.json"
    if not settings_path.is_file():
        raise FileNotFoundError(
            f"Missing Meeting 3 source settings: {settings_path}. "
            "Keep the completed Meeting 3 pools in data/pools."
        )
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    source_ids = settings.get("source_ids")
    source_hashes = settings.get("source_sha256")
    if not isinstance(source_ids, list) or len(source_ids) != 15:
        raise ValueError("Meeting 3 settings must list the 15 fixed source photos.")
    if not isinstance(source_hashes, dict) or set(source_hashes) != set(source_ids):
        raise ValueError("Meeting 3 source IDs and hashes are inconsistent.")

    rows = meeting2.read_selection()
    by_id = {
        PurePosixPath(row["path"]).stem: row
        for row in rows
        if row["label"] == 4
    }
    requested = set(selected_ids or source_ids)
    unknown = requested - set(source_ids)
    if unknown:
        raise ValueError(
            "--source must name IDs from the fixed Meeting 3 sources; unknown: "
            + ", ".join(sorted(unknown))
        )

    sources = []
    for source_id in source_ids:
        if source_id not in requested:
            continue
        row = by_id.get(source_id)
        if row is None or row["sha256"] != source_hashes[source_id]:
            raise ValueError(
                f"Source {source_id} is not a matching selected Egyptian Mau image."
            )
        path = ROOT.joinpath(*PurePosixPath(row["path"]).parts).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(f"Training source image is missing: {path}")
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Source image hash mismatch: {path}")
        sources.append({**row, "source_id": source_id, "path": path})
    if not sources:
        raise ValueError("No Meeting 4 source photos were selected.")
    return sources


def download_annotations() -> Path:
    if ANNOTATIONS_ARCHIVE.is_file():
        return ANNOTATIONS_ARCHIVE
    ANNOTATIONS_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temporary = ANNOTATIONS_ARCHIVE.with_suffix(".tmp")
    print(f"Downloading Oxford-IIIT Pet annotations from {ANNOTATIONS_URL}", flush=True)
    try:
        urllib.request.urlretrieve(ANNOTATIONS_URL, temporary)
        temporary.replace(ANNOTATIONS_ARCHIVE)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return ANNOTATIONS_ARCHIVE


def ensure_trimaps(source_ids: list[str]) -> dict[str, Path]:
    TRIMAPS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {source_id: TRIMAPS_DIR / f"{source_id}.png" for source_id in source_ids}
    missing = {source_id for source_id, path in paths.items() if not path.is_file()}
    if missing:
        archive_path = download_annotations()
        with tarfile.open(archive_path, mode="r:gz") as archive:
            for member in archive:
                member_path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or not any("trimap" in part.casefold() for part in member_path.parts)
                    or member_path.suffix.casefold() != ".png"
                ):
                    continue
                source_id = member_path.stem
                if source_id not in missing:
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise OSError(f"Could not read annotation {member.name}.")
                paths[source_id].write_bytes(stream.read())
                missing.remove(source_id)
                if not missing:
                    break
    if missing:
        raise FileNotFoundError(
            "Oxford trimaps were not found for: " + ", ".join(sorted(missing))
        )
    return paths


def read_trimap(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        values = np.array(image if image.mode == "P" else image.convert("L"))
    if values.ndim != 2 or not set(np.unique(values)).issubset({1, 2, 3}):
        raise ValueError(
            f"Unexpected Oxford trimap encoding in {path}; expected labels 1, 2, 3."
        )
    return values.astype(np.uint8, copy=False)


def normalized_size(width: int, height: int) -> tuple[int, int]:
    ratio = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    out_width = max(64, int(math.floor(width * ratio / 8)) * 8)
    out_height = max(64, int(math.floor(height * ratio / 8)) * 8)
    return out_width, out_height


def load_source_states(
    sources: list[dict],
    trimap_paths: dict[str, Path],
) -> tuple[dict[str, dict], list[dict]]:
    states = {}
    skipped = []
    for source in sources:
        source_id = source["source_id"]
        trimap_path = trimap_paths[source_id]
        labels = read_trimap(trimap_path)
        with Image.open(source["path"]) as image:
            original = image.convert("RGB")
            if original.size != (labels.shape[1], labels.shape[0]):
                raise ValueError(
                    f"Image and trimap dimensions differ for {source_id}: "
                    f"{original.size} vs {(labels.shape[1], labels.shape[0])}."
                )
            size = normalized_size(*original.size)
            base = original.resize(size, Image.Resampling.LANCZOS)
        label_image = Image.fromarray(labels, mode="L").resize(
            size, Image.Resampling.NEAREST
        )
        resized_labels = np.asarray(label_image)
        foreground = np.isin(resized_labels, (1, 3))
        has_foreground = bool(foreground.any())
        edit_mask = Image.fromarray(
            np.where(resized_labels == 2, 255, 0).astype(np.uint8),
            mode="L",
        )
        native_edit_mask = Image.fromarray(
            np.where(labels == 2, 255, 0).astype(np.uint8),
            mode="L",
        )
        states[source_id] = {
            "source": source,
            "original": original,
            "base": base,
            "edit_mask": edit_mask if has_foreground else None,
            "native_edit_mask": native_edit_mask if has_foreground else None,
            "trimap_sha256": sha256_file(trimap_path),
            "foreground_pixels": int(foreground.sum()),
            "background_pixels": int((resized_labels == 2).sum()),
            "boundary_pixels": int((resized_labels == 3).sum()),
        }
        if not has_foreground:
            skipped.append(
                {
                    "source_id": source_id,
                    "reason": "trimap contains no foreground or fur-boundary pixels",
                    "trimap_sha256": sha256_file(trimap_path),
                }
            )
    return states, skipped


def make_model_input(state: dict, mode: str, scale: float = 1.0):
    base = state["base"]
    if mode == "inpaint":
        return base.copy(), state["edit_mask"].copy(), (0, 0, base.width, base.height)

    width = max(64, math.ceil(base.width * scale / 8) * 8)
    height = max(64, math.ceil(base.height * scale / 8) * 8)
    left = (width - base.width) // 2
    top = (height - base.height) // 2
    canvas = Image.new("RGB", (width, height), (127, 127, 127))
    canvas.paste(base, (left, top))
    mask = Image.new("L", (width, height), 255)
    ImageDraw.Draw(mask).rectangle(
        (left, top, left + base.width - 1, top + base.height - 1),
        fill=0,
    )
    return canvas, mask, (left, top, left + base.width, top + base.height)


def overlay_edit_mask(image: Image.Image, mask: Image.Image) -> Image.Image:
    red = Image.new("RGB", image.size, (255, 0, 0))
    highlighted = Image.composite(red, image, mask)
    return Image.blend(image, highlighted, 0.55)


def draw_contact_sheets(
    pool_dir: Path,
    records: list[dict],
    states: dict[str, dict],
    mode: str,
    scale: float,
) -> None:
    columns, rows_per_page = 4, 6
    cell_width, cell_height = 480, 190
    page_size = columns * rows_per_page
    for page, start in enumerate(range(0, len(records), page_size), start=1):
        batch = records[start : start + page_size]
        sheet = Image.new(
            "RGB",
            (columns * cell_width, rows_per_page * cell_height),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for offset, record in enumerate(batch):
            x = (offset % columns) * cell_width
            y = (offset // columns) * cell_height
            source_id = record["source_id"]
            state = states[source_id]
            model_input, mask, _ = make_model_input(state, mode, scale)
            generated_path = pool_dir / record["file"] if record.get("file") else None
            if generated_path is not None and generated_path.is_file():
                with Image.open(generated_path) as generated:
                    generated_image = generated.convert("RGB")
            else:
                generated_image = Image.new("RGB", model_input.size, "#dddddd")
            triptych = (model_input, overlay_edit_mask(model_input, mask), generated_image)
            labels = ("source", "edit mask: red", "generated")
            thumb_width, thumb_height = 154, 150
            for index, (image, label) in enumerate(zip(triptych, labels, strict=True)):
                thumb = ImageOps.contain(image, (thumb_width, thumb_height))
                cell_x = x + index * 160
                sheet.paste(
                    thumb,
                    (
                        cell_x + (thumb_width - thumb.width) // 2,
                        y + (thumb_height - thumb.height) // 2,
                    ),
                )
                draw.text((cell_x + 4, y + 152), label, fill="#555555")
            draw.text(
                (x + 4, y + 169),
                f"{record['index']:03d} {source_id} seed={record['seed']} "
                f"{record['status']}"[:60],
                fill="black",
            )
        name = "contact-sheet.jpg" if page == 1 else f"contact-sheet-{page:02d}.jpg"
        sheet.save(pool_dir / name, quality=90)


def select_device(torch, requested: str, allow_cpu: bool):
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError(
            "Generation requires a GPU. In Colab, enable a GPU runtime; "
            "CPU generation is disabled unless --allow-cpu is explicitly passed."
        )
    return device


def load_inpainting_pipeline(torch, device):
    import diffusers
    from diffusers import AutoPipelineForInpainting, DPMSolverMultistepScheduler
    from diffusers.utils import logging as diffusers_logging
    from transformers.utils import logging as transformers_logging

    diffusers_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    options = {"dtype": dtype}
    if dtype == torch.float16:
        options["variant"] = "fp16"
    pipeline = AutoPipelineForInpainting.from_pretrained(MODEL_ID, **options)
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
        pipeline.scheduler.config
    )
    if device.type == "cuda":
        pipeline.enable_model_cpu_offload()
        pipeline.enable_attention_slicing()
    else:
        pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, diffusers.__version__, dtype


def pipeline_call(
    torch,
    pipeline,
    image: Image.Image,
    mask: Image.Image,
    prompt: str,
    args: argparse.Namespace,
    seed: int,
) -> tuple[Image.Image, bool]:
    result = pipeline(
        prompt=prompt,
        negative_prompt=args.negative_prompt or None,
        image=image,
        mask_image=mask,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    generated = result.images[0].convert("RGB").resize(
        image.size, Image.Resampling.LANCZOS
    )
    flags = getattr(result, "nsfw_content_detected", None)
    return generated, bool(flags and flags[0])


def composite_and_verify(
    generated: Image.Image,
    model_input: Image.Image,
    mask: Image.Image,
    state: dict,
    mode: str,
    scale: float = 1.0,
) -> tuple[Image.Image, str]:
    model_output = Image.composite(generated, model_input, mask)
    original = state["original"]
    if mode == "inpaint":
        native_mask = state["native_edit_mask"]
        if native_mask is None:
            raise ValueError("Cannot inpaint a source without an annotated pet mask.")
        resized = model_output.resize(original.size, Image.Resampling.LANCZOS)
        output = Image.composite(resized, original, native_mask)
    else:
        width = max(64, math.ceil(original.width * scale / 8) * 8)
        height = max(64, math.ceil(original.height * scale / 8) * 8)
        output = model_output.resize((width, height), Image.Resampling.LANCZOS)
        left = (width - original.width) // 2
        top = (height - original.height) // 2
        output.paste(original, (left, top))
    preserved_hash = verify_pixel_preservation(output, state, mode, scale)
    return output, preserved_hash


def verify_pixel_preservation(
    output: Image.Image,
    state: dict,
    mode: str,
    scale: float = 1.0,
) -> str:
    original = state["original"]
    output_pixels = np.asarray(output.convert("RGB"))
    if mode == "inpaint":
        native_mask = state["native_edit_mask"]
        if native_mask is None or output.size != original.size:
            raise ValueError("Inpaint output does not match its masked source image.")
        keep = np.asarray(native_mask) == 0
        preserved_pixels = output_pixels[keep]
        expected_pixels = np.asarray(original)[keep]
    else:
        width = max(64, math.ceil(original.width * scale / 8) * 8)
        height = max(64, math.ceil(original.height * scale / 8) * 8)
        if output.size != (width, height):
            raise ValueError("Outpaint output has an unexpected native-resolution size.")
        left = (width - original.width) // 2
        top = (height - original.height) // 2
        preserved_pixels = np.asarray(
            output.crop((left, top, left + original.width, top + original.height))
        )
        expected_pixels = np.asarray(original)
    if not np.array_equal(preserved_pixels, expected_pixels):
        raise RuntimeError("Pixel-preservation check failed for the source cat/photo.")
    return sha256_bytes(preserved_pixels.tobytes())


def pool_configuration(
    name: str,
    mode: str,
    sources: list[dict],
    skipped: list[dict],
    prompts: list[str],
    args: argparse.Namespace,
    scale: float | None = None,
) -> dict:
    config = {
        "name": name,
        "mode": mode,
        "model_id": MODEL_ID,
        "prompts": prompts,
        "negative_prompt": args.negative_prompt,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "count_per_source": (
            max(
                args.count_per_source,
                math.ceil(meeting2.SYNTHETIC_BUDGET / len(sources)),
            )
            if mode == "inpaint"
            else args.count_per_source
        ),
        "source_ids": [source["source_id"] for source in sources],
        "source_sha256": {
            source["source_id"]: source["sha256"] for source in sources
        },
        "skipped_sources": skipped,
    }
    if mode == "outpaint":
        config["outpaint_scale"] = scale
    return config


def generate_pool(
    torch,
    pipeline,
    device,
    name: str,
    mode: str,
    sources: list[dict],
    states: dict[str, dict],
    skipped: list[dict],
    prompts: list[str],
    args: argparse.Namespace,
    environment: dict,
    scale: float | None = None,
) -> int:
    used_sources = [
        source
        for source in sources
        if source["source_id"] in states
        and (mode != "inpaint" or states[source["source_id"]]["edit_mask"] is not None)
    ]
    excluded = skipped if mode == "inpaint" else []
    config = pool_configuration(
        name, mode, used_sources, excluded, prompts, args, scale
    )
    if mode == "inpaint":
        config["trimap_sha256"] = {
            source["source_id"]: states[source["source_id"]]["trimap_sha256"]
            for source in used_sources
        }
    pool_dir = args.output_dir / name
    pool_dir.mkdir(parents=True, exist_ok=True)
    settings_path = pool_dir / "settings.json"
    if settings_path.is_file():
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        if saved != config:
            raise ValueError(
                f"{pool_dir} has different settings. Do not mix experiment runs."
            )
    else:
        write_json(settings_path, config)
    write_json(pool_dir / "environment.json", environment)
    if excluded:
        write_json(pool_dir / "skipped_sources.json", excluded)

    manifest_path = pool_dir / "manifest.jsonl"
    records_by_index = {}
    for record in read_jsonl(manifest_path):
        index = int(record["index"])
        if index in records_by_index:
            raise ValueError(f"Duplicate attempt index {index} in {manifest_path}.")
        records_by_index[index] = record

    schedule = []
    for replicate in range(config["count_per_source"]):
        for source_index, source in enumerate(used_sources):
            prompt = prompts[(source_index + replicate) % len(prompts)]
            schedule.append((source, prompt))

    errors = 0
    for index, (source, prompt) in enumerate(schedule):
        image_name = f"{name}-{index:04d}.png"
        image_path = pool_dir / "images" / image_name
        previous = records_by_index.get(index)
        if (
            previous
            and previous.get("source_id") == source["source_id"]
            and previous.get("status") in ("ok", "safety_blocked")
            and image_path.is_file()
            and previous.get("sha256") == sha256_file(image_path)
        ):
            continue

        model_input, mask, _ = make_model_input(
            states[source["source_id"]],
            mode,
            scale if scale is not None else 1.0,
        )
        seed = args.seed + index
        started = time.monotonic()
        try:
            generated, safety_blocked = pipeline_call(
                torch, pipeline, model_input, mask, prompt, args, seed
            )
            output, preserved_hash = composite_and_verify(
                generated,
                model_input,
                mask,
                states[source["source_id"]],
                mode,
                scale or 1.0,
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = image_path.with_suffix(".tmp.png")
            output.save(temporary)
            temporary.replace(image_path)
            record = {
                "index": index,
                "source_id": source["source_id"],
                "source_file": source["path"].relative_to(ROOT).as_posix(),
                "source_sha256": source["sha256"],
                "prompt": prompt,
                "seed": seed,
                "file": f"images/{image_name}",
                "width": output.width,
                "height": output.height,
                "preservation_verified": True,
                "preserved_region_sha256": preserved_hash,
                "status": "safety_blocked" if safety_blocked else "ok",
                "seconds": round(time.monotonic() - started, 2),
                "sha256": sha256_file(image_path),
            }
        except (OSError, RuntimeError, ValueError) as error:
            if image_path.is_file():
                image_path.unlink()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            record = {
                "index": index,
                "source_id": source["source_id"],
                "source_file": source["path"].relative_to(ROOT).as_posix(),
                "source_sha256": source["sha256"],
                "prompt": prompt,
                "seed": seed,
                "file": None,
                "status": "error",
                "seconds": round(time.monotonic() - started, 2),
                "error": f"{type(error).__name__}: {error}",
            }
            errors += 1
            print(
                f"{name} {index + 1}/{len(schedule)} failed: {record['error']}",
                file=sys.stderr,
                flush=True,
            )
        records_by_index[index] = record
        write_jsonl(
            manifest_path,
            [records_by_index[key] for key in sorted(records_by_index)],
        )
        print(
            f"{name}: {index + 1}/{len(schedule)} {record['status']} "
            f"source={source['source_id']}",
            flush=True,
        )

    records = [records_by_index[key] for key in sorted(records_by_index)]
    draw_contact_sheets(pool_dir, records, states, mode, scale or 1.0)
    usable = sum(record["status"] == "ok" for record in records)
    blocked = sum(record["status"] == "safety_blocked" for record in records)
    print(
        f"{name}: {usable} usable, {blocked} safety-blocked, {errors} errors; "
        f"contact sheet: {pool_dir / 'contact-sheet.jpg'}",
        flush=True,
    )
    return errors


def prepare(args: argparse.Namespace) -> None:
    pools_dir = args.pools_dir.resolve()
    sources = load_sources(pools_dir, args.source)
    trimaps = ensure_trimaps([source["source_id"] for source in sources])
    states, skipped = load_source_states(sources, trimaps)
    for source in sources:
        source_id = source["source_id"]
        state = states[source_id]
        print(
            f"{source_id}: foreground={state['foreground_pixels']}, "
            f"background={state['background_pixels']}, "
            f"boundary={state['boundary_pixels']}"
        )
    for item in skipped:
        print(f"Skipping inpainting source {item['source_id']}: {item['reason']}")
    print(
        f"Ready: {len(sources)} selected sources; "
        f"{len(states) - len(skipped)} inpaintable; "
        f"{len(skipped)} without a pet mask."
    )


def generate(args: argparse.Namespace) -> None:
    import torch

    pools_dir = args.pools_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    sources = load_sources(pools_dir, args.source)
    trimaps = ensure_trimaps([source["source_id"] for source in sources])
    states, skipped = load_source_states(sources, trimaps)
    inpaint_sources = [
        source
        for source in sources
        if states[source["source_id"]]["edit_mask"] is not None
    ]
    if args.mode in ("all", "inpaint") and not inpaint_sources:
        raise ValueError("No source has a pet region in its Oxford trimap.")
    if args.count_per_source < 1 or args.steps < 1:
        raise ValueError("--count-per-source and --steps must be positive.")
    multi_prompts = list(args.multi_prompt or DEFAULT_MULTI_PROMPTS)
    if not multi_prompts or any(not prompt.strip() for prompt in multi_prompts):
        raise ValueError("The multi-prompt pool requires non-empty prompts.")
    if not args.single_prompt.strip() or not args.outpaint_prompt.strip():
        raise ValueError("All prompts must be non-empty.")

    device = select_device(torch, args.device, args.allow_cpu)
    pipeline, diffusers_version, dtype = load_inpainting_pipeline(torch, device)
    environment = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(dtype).replace("torch.", ""),
        "torch": str(torch.__version__),
        "diffusers": str(diffusers_version),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "model_cpu_offload": device.type == "cuda",
        "attention_slicing": device.type == "cuda",
    }
    jobs = []
    if args.mode in ("all", "inpaint"):
        jobs.extend(
            [
                (
                    "m4-inpaint-single",
                    "inpaint",
                    inpaint_sources,
                    [args.single_prompt],
                    None,
                    skipped,
                ),
                (
                    "m4-inpaint-multiple",
                    "inpaint",
                    inpaint_sources,
                    multi_prompts,
                    None,
                    skipped,
                ),
            ]
        )
    if args.mode in ("all", "outpaint"):
        jobs.extend(
            (
                f"m4-outpaint-{scale:.1f}",
                "outpaint",
                sources,
                [args.outpaint_prompt],
                scale,
                [],
            )
            for scale in args.outpaint_scales
        )

    errors = 0
    for name, mode, job_sources, prompts, scale, job_skipped in jobs:
        errors += generate_pool(
            torch,
            pipeline,
            device,
            name,
            mode,
            job_sources,
            states,
            job_skipped,
            prompts,
            args,
            environment,
            scale,
        )
    del pipeline
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if errors:
        raise RuntimeError(
            f"{errors} generation attempts failed. Review each pool manifest."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Meeting 4: preserve the cat while inpainting or outpainting."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    preparation = commands.add_parser(
        "prepare",
        help="Download and validate Oxford trimaps; this does not use a GPU.",
    )
    preparation.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    preparation.add_argument("--source", action="append", default=None)
    preparation.set_defaults(func=prepare)

    run = commands.add_parser(
        "generate",
        help="Generate the two inpaint pools and one outpaint pool per scale.",
    )
    run.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    run.add_argument("--output-dir", type=Path, default=DEFAULT_POOLS_DIR)
    run.add_argument("--mode", choices=("all", "inpaint", "outpaint"), default="all")
    run.add_argument("--source", action="append", default=None)
    run.add_argument("--outpaint-scales", type=float, nargs="+", default=[1.5, 2.0])
    run.add_argument("--count-per-source", type=int, default=4)
    run.add_argument("--seed", type=int, default=20261202)
    run.add_argument("--steps", type=int, default=30)
    run.add_argument("--guidance-scale", type=float, default=7.5)
    run.add_argument("--single-prompt", default=DEFAULT_SINGLE_PROMPT)
    run.add_argument("--multi-prompt", action="append", default=None)
    run.add_argument("--outpaint-prompt", default=DEFAULT_OUTPAINT_PROMPT)
    run.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--allow-cpu", action="store_true")
    run.set_defaults(func=generate)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if hasattr(args, "outpaint_scales"):
        if (
            len(args.outpaint_scales) < 2
            or len(set(args.outpaint_scales)) != len(args.outpaint_scales)
            or any(not 1.25 <= scale <= 2.0 for scale in args.outpaint_scales)
        ):
            raise ValueError(
                "--outpaint-scales must contain at least two unique values from 1.25 to 2.0."
            )
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
