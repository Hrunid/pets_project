# Data Augmentation for Minority-Class Recognition

A reproducible image classification experiment evaluating whether conventional data augmentation improves recognition of an underrepresented class. The project compares imbalanced training, random oversampling, and offline augmentation on eight cat breeds from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).

The primary objective is to improve **Egyptian Mau recall** while preserving **macro-F1 across all eight classes**. A frozen ImageNet-pretrained ResNet-18 extracts image features; a multinomial logistic regression model performs classification.

## Experimental design

The selected dataset contains 910 original images: 120 images for each of Abyssinian, Bengal, Birman, Bombay, Ragdoll, Russian Blue, and Siamese, and 70 images for Egyptian Mau.

| Class group | Training images per class | Validation images per class | Test images per class |
| --- | ---: | ---: | ---: |
| Seven majority classes | 70 | 20 | 30 |
| Egyptian Mau | 20 | 20 | 30 |

Each iteration randomly assigns test images first, validation images second, and the remaining images to training. Three iterations use seeds `1729`, `2718`, and `31415`. Within each iteration, all conditions share the same original images and validation/test assignments.

| Condition | Minority-class training observations | Total training observations |
| --- | ---: | ---: |
| Imbalanced baseline | 20 originals | 510 |
| Oversampling | 20 originals + 50 repeated observations | 560 |
| Augmentation | 20 originals + 50 transformed images | 560 |

Oversampling and augmentation use the same source-image schedule. Augmentation combines random cropping, rotation, horizontal reflection, and brightness/contrast adjustments. Only training images are transformed. Validation and test sets remain balanced and unmodified.

ResNet-18 produces 512-dimensional features in evaluation mode. A `StandardScaler` is fitted to the original training split and shared across conditions. Logistic regression uses fixed settings: `C=1`, `solver="lbfgs"`, `tol=1e-7`, and `max_iter=3000`. Validation results are diagnostic; neither validation nor test results are used to change these settings.

## Requirements

- Python 3.12; a 64-bit interpreter is recommended.
- Windows, macOS, or Linux.
- CPU execution; no GPU is required.
- Internet access for dependency installation and, when rebuilding features or selecting data from scratch, model weights and dataset downloads.

`requirements.txt` contains the dependencies for cached-feature experiments, reporting, and result auditing. `requirements-features.txt` adds PyTorch and torchvision for feature extraction. It uses portable package specifications without a platform-specific wheel index or `+cpu` suffix. The exact environment used for the recorded experiment is preserved in `results/environment.json`; rebuilding features with a different environment can introduce numerical differences.

## Installation

From the project root, create a virtual environment:

```text
python -m venv .venv
```

If the interpreter is exposed as `python3` on your system, use `python3 -m venv .venv` instead. On Windows, `py -3.12 -m venv .venv` explicitly selects Python 3.12 when the Python launcher is installed.

Activate the environment using the command for your shell:

| Shell | Command |
| --- | --- |
| bash / zsh | `source .venv/bin/activate` |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |

Install the standard dependencies:

```text
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activation is optional. The environment's interpreter can be used directly, for example `.venv/bin/python -m pip install -r requirements.txt` on macOS/Linux or `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` on Windows. This also avoids changing PowerShell execution policies. Install dependencies once before running the experiment; `main.py` does not install or update packages.

For feature extraction, install the additional dependencies:

```text
python -m pip install -r requirements-features.txt
```

## Data preparation

The original JPEG files belong in `data/selected/`, with filenames matching `data/selection.csv`. This source-and-results bundle includes the selection manifest, generated augmentations, and feature cache; the original JPEG subset is distributed separately. Place the existing image subset in this directory before running `experiment.py`.

Alternatively, reconstruct the subset and features from the official dataset using the additional feature-extraction dependencies:

```text
python experiment.py --prepare --archive ../images.tar.gz --recompute-features
```

If the archive is absent, the script downloads it from Oxford (approximately 755 MiB). The fixed selection seed is `20261018`. The command also rebuilds the splits and augmentations and executes all nine experiments. Pretrained ResNet-18 weights are downloaded automatically into `cache/torch/` when needed.

## Running the experiment

With original images, saved manifests, augmentations, and `features.npz` available, activate the virtual environment and run:

```text
python main.py
```

`main.py` runs `experiment.py`, `make_report.py`, and `audit_results.py` in order, using the same Python interpreter as the one running `main.py`. It stops and reports an error if any step fails. The default experiment validates the inputs, loads the cached features, and trains all nine classifiers. It does not require PyTorch. Reporting and auditing can also be run independently on the supplied results without the original JPEG files.

To recompute image features:

```text
python experiment.py --recompute-features --threads 4
```

To regenerate splits and augmentations and recompute features:

```text
python experiment.py --rebuild-data --recompute-features
```

Both commands require `requirements-features.txt`. Run `python main.py` afterwards to rerun the cached-feature experiment, update the report, and validate the results. Commands overwrite the corresponding generated outputs in `results/` and `report.md`; preserve a copy when comparing separate runs.

## Meeting 2 — Text-to-Image Generation

Meeting 2 is a separate workflow; `main.py` continues to run the completed Meeting 1 experiment. It follows the course template's 110-image pools, fixed generation seeds, 55-image synthetic budget, validation-first pool selection, and test-only-after-selection rule. It retains this repository's frozen ResNet-18 feature extractor and logistic regression rather than replacing the Meeting 1 classifier with the template's fine-tuned EfficientNet.

Install the additional dependencies once:

```text
python -m pip install -r requirements-meeting2.txt
```

Meeting 2 commands use `pools/` by default. If pools are stored elsewhere inside the project, pass the same `--pools-dir` value to `generate`, `train`, `report`, and `test`; for example, use `--pools-dir data/pools`.

On Windows with an NVIDIA GPU, replace the CPU-only PyTorch packages installed above with the CUDA 12.6 build:

```text
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126 torchvision==0.29.1+cu126
```

Confirm CUDA is available before generating:

```text
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Text-to-image generation is very slow on a CPU. Use a CUDA-capable GPU or a hosted GPU environment; Internet access and permission to download the Stable Diffusion 1.5 weights from Hugging Face are required. If the ResNet-18 weights are not already cached, training also downloads them. Generation refuses to run on CPU unless explicitly opted in with `--allow-cpu`. Memory-saving CPU offload and attention slicing are enabled by default; use `--no-low-vram` only when the GPU has enough free VRAM.

1. Generate the base pool and three controlled variations. Write the prompt(s) yourself; repeat `--prompt` to cycle through the same prompts in every pool. The base uses 30 steps and guidance 7.5; each other pool changes only guidance or steps.

   ```text
   python meeting2.py generate --pools-dir data/pools --device cuda --low-vram --prompt "Photorealistic photograph of a single Egyptian Mau cat with a short silver spotted coat and green eyes, natural proportions, soft daylight."
   ```

   This creates `m2-base`, `m2-guidance-2`, `m2-guidance-15`, and `m2-steps-10` under `pools/`, with 110 attempts per pool, a settings file, a JSONL manifest, and a contact sheet. The generator records errors and safety-blocked attempts instead of silently discarding them. Resume with the same command and settings; existing attempt records are kept.

2. Review each `pools/<name>/contact-sheet.jpg`. Note wrong breeds/coats, implausible anatomy, illustration-like images, repeated poses or backgrounds, and failed or safety-blocked attempts. Do not remove low-quality images or their manifest records.

3. Train the real-only baseline and all generated pools, then inspect the validation report and paired comparison plot:

   ```text
   python meeting2.py train --pools-dir data/pools
   python meeting2.py report --pools-dir data/pools
   ```

   Each pool adds 55 randomly selected, usable images per split. Five paired holdout seeds are used; the first three reuse the Meeting 1 seeds and the other two extend the comparison. Since logistic regression is deterministic, these are five data splits rather than five random model initializations. The existing data has 20 Egyptian Mau training images, so adding 55 produces 75 minority observations; this differs from the template's 15+55 balance. The baseline is refit on the same five splits for paired comparisons.

4. Choose one pool using **validation results and contact-sheet review**, and provide your justification when evaluating its test set. For example:

   ```text
   python meeting2.py test --pools-dir data/pools --pool m2-guidance-2 --reason "Highest validation Mau recall without reducing macro-F1; contact sheet shows mostly plausible spotted cats."
   ```

   Do not use test results to choose or change the pool. This command evaluates only the selected pool and its matched real-only baseline, then updates `results/meeting2/report.md` and the test comparison plot.

Generated images, manifests, settings, and contact sheets in `data/pools/` are included in the repository and are not ignored by Git. Other local data, feature caches, and experiment results remain ignored. A complete Meeting 2 report is written to `results/meeting2/report.md`; a summary of the completed run and visual observations is recorded in [`report.md`](report.md#meeting-2-status-realizacji).

**Execution status (2026-11-07):** all four Stable Diffusion 1.5 pools were generated in `data/pools`: 110 attempts each, 439 usable images and one safety-blocked attempt, with no generation errors. Five paired validation splits selected `m2-guidance-2` (87.00% mean Egyptian Mau recall and 87.93% macro-F1); its contact sheet was also reviewed. On the held-out test splits, this pool scored 83.33% ± 4.08% Mau recall and 86.81% ± 1.19% macro-F1, versus 62.67% ± 9.25% and 84.13% ± 1.59% for the matched real-only baseline. These are results for this repository's frozen ResNet-18 and logistic-regression protocol, not the template's EfficientNet workflow. Detailed metrics, paired comparisons, and plots are in the local, Git-ignored `results/meeting2/` directory; see [`report.md`](report.md#meeting-2-status-realizacji) for the summary and limitations.

## Meeting 3 — Generating from Training Photos

Meeting 3 explores image-conditioned generation from 15 Egyptian Mau training photos using two modes: image-to-image and IP-Adapter. The experiment sweeps four image-to-image strengths (0.3, 0.5, 0.7, 0.9) and four IP-Adapter scales (0.3, 0.5, 0.7, 1.0). Each pool has 60 attempts, with its source photo paired with each generated image in the contact sheet.

`meeting3_colab.py` prepares a verified training-photo bundle and generates the pools in a GPU notebook. Pool settings, source identities, seeds, generation status, and contact sheets are stored under `data/pools/m3-*`. The visual assessment and experiment results are documented separately in [`report.md`](report.md#meeting-3-status-realizacji).

Colab does not automatically see files from your computer: mounting Drive exposes only files already stored there. The simplest setup is to copy the whole repository folder to `MyDrive/pets_project`. In particular, keep the evaluator and its inputs in this layout:

```text
MyDrive/
└── pets_project/
    ├── meeting3_eval.py
    ├── meeting2.py
    ├── features.npz
    └── data/
        ├── selection.csv
        └── pools/
            ├── m2-guidance-2/
            ├── m3-img2img-strength-0.3/
            ├── m3-img2img-strength-0.5/
            ├── m3-img2img-strength-0.7/
            ├── m3-img2img-strength-0.9/
            ├── m3-ip-adapter-scale-0.3/
            ├── m3-ip-adapter-scale-0.5/
            ├── m3-ip-adapter-scale-0.7/
            └── m3-ip-adapter-scale-1.0/
```

Keep each pool's images, `manifest.jsonl`, and `settings.json` together in its folder. In Colab, mount Drive and change to the project folder before running commands. The metadata check does not extract features or train models:

```text
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/pets_project
!python meeting3_eval.py validate --pools-dir data/pools
```

After the metadata check succeeds, run feature extraction and the validation sweep in a GPU runtime:

```text
!python meeting3_eval.py train --pools-dir data/pools --device cuda
```

All 15 generation-source photos are pinned to the training set in each of five paired splits. The validation sweep compares all Meeting 3 pools with the real-only baseline and `m2-guidance-2`; review `results/meeting3/validation/validation_summary.csv` before selecting one pool from each Meeting 3 mode. Only then run `meeting3_eval.py test` with those two selected pool names and their validation-based rationales. The test command records the selection and refuses a different follow-up selection. Feature extraction and model training require GPU; the metadata validation command does not.

## Meeting 4 — Inpainting and Outpainting

Meeting 4 edits the surroundings of the same 15 fixed Egyptian Mau training photos used in Meeting 3. `meeting4_colab.py` obtains Oxford-IIIT Pet trimaps and creates four pools: one inpaint pool with a single living-room prompt, one cycling among three scene prompts, and outpaint pools at scales 1.5 and 2.0. Inpainting masks only the Oxford background label; the cat and annotated fur boundary are copied unchanged from the source. Sources with no annotated pet pixels are excluded from inpainting and recorded; the per-source attempt count is increased as needed to retain at least the 55-image training budget. Outpainting preserves the complete source photo in the center. Contact sheets show the input, editable area in red, and output.

Run the workflow in Colab with a GPU runtime. Copy the project to `MyDrive/pets_project` first; it must include `data/selected`, `data/selection.csv`, `features.npz`, and the completed Meeting 2 and 3 pools. The annotation archive is downloaded into the ignored `cache/` directory when needed.

```text
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/pets_project
!pip install -r requirements-meeting2.txt
!python meeting4_colab.py prepare --pools-dir data/pools
!python meeting4_colab.py generate --pools-dir data/pools --output-dir data/pools --mode all --device cuda
```

Inspect every contact sheet for background artifacts, duplicated animals, frames, or other failures. Then validate metadata and run the five-seed GPU validation:

```text
!python meeting4_eval.py validate --pools-dir data/pools
!python meeting4_eval.py train --pools-dir data/pools --device cuda
```

Validation compares every Meeting 4 pool with the real-only baseline, selected `m2-guidance-2`, and the two Meeting 3 pools selected for testing. All 15 source photos remain in training in every paired split, and each synthetic condition contributes 55 images. The validation summary and prompt frequencies are saved under `results/meeting4/validation/`. Review both those metrics and the contact sheets, then select one inpaint pool and one outpaint pool for the held-out test:

```text
!python meeting4_eval.py test --pools-dir data/pools --device cuda --inpaint-pool m4-inpaint-multiple --outpaint-pool m4-outpaint-1.5 --reason-inpaint "Validation and contact-sheet rationale." --reason-outpaint "Validation and contact-sheet rationale."
```

The test command records the pre-test choices and refuses a different selection or a repeat test. Its outputs are saved under `results/meeting4/test/`. The selected prior-method comparisons and Meeting 1 results are interpreted alongside Meeting 4 in `report.md`; the Meeting 1 values come from the earlier experiment and are not recomputed on the Meeting 4 splits.

## Meeting 5 — Final Comparison

The final course comparison uses the existing test results from Meetings 1–4; no new model training or GPU run is needed. From the project root, run:

```text
python meeting5.py
```

This writes `final_comparison.csv`, `generation_costs.csv`, and `final_comparison.png`. The final comparison, recommendation, validation-versus-test discussion, costs, and provenance are in [`EXPERIMENTS.md`](EXPERIMENTS.md). Normalized seed-level test and validation results are stored in `meeting5_test_results.json` and `meeting5_validation_results.json`; the script imports them from the per-seed outputs in `results/` when run with `--refresh-local-results`.

## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Run the experiment, generate the report, and audit results in sequence |
| `meeting2.py` | Generate Meeting 2 pools, train validation comparisons, and test a selected pool |
| `meeting3_colab.py` | Prepare training-only source photos and generate Meeting 3 pools in Colab |
| `meeting3_eval.py` | Validate Meeting 3 inputs, compare pools, and test selected settings |
| `meeting4_colab.py` | Prepare Oxford trimaps and generate Meeting 4 pools in Colab |
| `meeting4_eval.py` | Validate Meeting 4 pools, compare settings, and test selected pools |
| `meeting5.py` | Summarize the existing test results and generation costs across Meetings 1–4 |
| `meeting5_test_results.json` | Normalized seed-level test metrics used by the final comparison |
| `meeting5_validation_results.json` | Normalized per-seed validation metrics for tested conditions |
| `EXPERIMENTS.md` | Final cross-meeting comparison, recommendation, and evidence |
| `final_comparison.png` | Plot of selected test metrics across Meetings 1–4 |
| `final_comparison.csv` | Aggregated test results and descriptive differences between conditions |
| `generation_costs.csv` | Selected-pool attempt counts, usable images, failures, and recorded generation times |
| `experiment.py` | Data selection, splits, augmentation, feature extraction, training, and evaluation |
| `make_report.py` | Report, summary statistics, and comparison figure generation |
| `audit_results.py` | Independent checks of saved predictions, metrics, and training observations |
| `requirements.txt` | Dependencies for cached-feature experiments and analysis |
| `requirements-features.txt` | Additional feature-extraction dependencies |
| `requirements-meeting2.txt` | Diffusion-generation and image-feature dependencies for Meeting 2 |
| `data/selection.csv` | Original-image selection, labels, and data fingerprints |
| `data/selected/` | Original JPEG subset, supplied separately or reconstructed from Oxford |
| `data/augmented/` | 50 generated training images per iteration |
| `manifests/` | Split assignments, augmentation sources, and transformation parameters |
| `features.npz` | Cached features, input paths, and input fingerprints |
| `results/metrics.csv` | Validation and test metrics for every iteration and condition |
| `results/iteration_*/` | Predictions, confusion matrices, classifier parameters, and training observations |
| `results/environment.json` | Provenance of the recorded feature-extraction environment |
| `protocol.md` | Detailed experimental protocol in Polish |
| `report.md` | Detailed results and interpretation in Polish |
| `DATA_LICENSE.md` | Dataset attribution and image licensing information |

## Reproducibility and validation

Automated checks verify class counts, split separation, original-image integrity, and training-only augmentation sources. Input fingerprints prevent the reuse of a feature cache after its images have changed. These checks are part of the experimental protocol; there is no separate distribution checksum file.

`audit_results.py` independently recomputes the primary metrics from saved predictions and checks that validation/test assignments agree across conditions. Stored classifier parameters use NumPy arrays rather than pickle. The code uses `pathlib` and UTF-8 text files; manifest paths use forward slashes on every operating system.

Exact duplicate detection does not rule out near-duplicate photographs or repeated animal identities. Random seeds control the data splits and transformations, but results may still vary slightly across numerical library versions and platforms.

## References and data attribution

- [Dataset Protocol and Real-Data Baselines — course assignment](https://patrykbart.faculty.wmi.amu.edu.pl/teaching/synthetic-data-generation-with-diffusion-models/meeting-1/)
- [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- O. M. Parkhi, A. Vedaldi, A. Zisserman, and C. V. Jawahar. *Cats and Dogs*. IEEE CVPR, 2012.
- [torchvision ResNet-18 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Course template repository](https://github.com/patrykbart/synthetic-data-course-template)
- [Meeting 2 assignment](https://patrykbart.faculty.wmi.amu.edu.pl/teaching/synthetic-data-generation-with-diffusion-models/meeting-2/)

Image attribution and the dataset's CC BY-SA 4.0 terms are described in `DATA_LICENSE.md`. These data terms do not establish a separate license for the project source code.
