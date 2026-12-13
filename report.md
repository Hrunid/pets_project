# Technical Report: Synthetic Data for Egyptian Mau Recognition

## 1. Protocol and scope

This project asks whether adding training examples improves Egyptian Mau recognition in an eight-breed Oxford-IIIT Pet classifier. The primary metric is Egyptian Mau recall; macro-F1 guards against harming the other breeds. The course split contains 905 images: 70 train, 20 validation, and 30 test images for each majority breed, and 15/20/30 for Egyptian Mau. All current Meeting 1 and 2 results use this fixed split and course seeds 0-4.

The repository classifier is a frozen ImageNet ResNet-18 feature extractor with logistic regression, not the course template's fine-tuned EfficientNet-B0. Logistic regression is deterministic. The five seeds therefore do not represent five independent model initializations or different holdout splits; they control the selection of added/augmented training examples. Reported standard deviations describe that variation only.

## 2. Meeting 1: real-data baselines

Five runs per condition were evaluated. The training set has 505 original examples; oversampling and augmentation each add 55 Egyptian Mau observations, reaching 560.

| Condition | Test Mau recall (%) | Test macro-F1 (%) |
|---|---:|---:|
| Real-only | 73.33 ± 0.00 | 85.93 ± 0.00 |
| Oversampling | 76.67 ± 0.00 | 85.96 ± 0.00 |
| Offline augmentation | 76.00 ± 1.49 | 86.28 ± 0.35 |

On these fixed test images, augmentation is 0.67 percentage points below oversampling in mean Mau recall but 0.32 points higher in macro-F1. The recorded transform is a moderate crop, rotation, horizontal reflection, and brightness/contrast change. The required second augmentation variant has **not** been run, so its effect remains unknown; the table must not be interpreted as that comparison.

## 3. Meeting 2: text-to-image

The four existing Stable Diffusion 1.5 pools were reused; no diffusion images were regenerated. Each pool had 110 attempts. `m2-guidance-2` had one safety-blocked attempt (index 82); the other pools had no non-usable attempts. The available pools vary guidance and step count; they do not include a third generation setting, so that part of the course feedback remains unaddressed without generating another pool.

| Validation condition | Mau recall (%) | Macro-F1 (%) |
|---|---:|---:|
| Real-only baseline | 45.00 ± 0.00 | 83.65 ± 0.00 |
| Base | 72.00 ± 2.74 | 88.14 ± 0.57 |
| Guidance 2 | **85.00 ± 0.00** | **88.56 ± 0.29** |
| Guidance 15 | 64.00 ± 6.52 | 87.16 ± 0.92 |
| 10 steps | 72.00 ± 4.47 | 88.27 ± 0.59 |

Guidance 2 was selected before testing because it led validation on recall and macro-F1. Its contact sheet also shows limitations: [attempt 0004](data/pools/m2-guidance-2/images/m2-guidance-2-0004.png) has a striped, non-Mau coat; [attempt 0015](data/pools/m2-guidance-2/images/m2-guidance-2-0015.png) has a malformed, tightly cropped face; and [attempt 0018](data/pools/m2-guidance-2/images/m2-guidance-2-0018.png) has distorted facial features. These are visual-quality failures even though generation status is `ok`.

| Test condition | Mau recall (%) | Macro-F1 (%) |
|---|---:|---:|
| Matched real-only baseline | 73.33 ± 0.00 | 85.93 ± 0.00 |
| Guidance 2 | **86.67 ± 2.36** | **87.55 ± 0.47** |

This is a promising result for this classifier and split, not proof of general superiority. Contact-sheet review remains important because a usable generation is not necessarily a correct or useful breed example.

## 4. Meetings 3 and 4: retained pools, not course-comparable

All existing pools and contact sheets are retained. The non-`ok` attempt counts below come from their manifests; separate visual artifacts can occur in `ok` images.

| Pool | Attempts | Non-`ok` count | Non-`ok` attempt indices |
|---|---:|---:|---|
| M3 img2img strength 0.3 / 0.5 / 0.7 / 0.9 | 60 each | 1 / 1 / 0 / 0 | 48 / 2 / — / — |
| M3 IP-Adapter scale 0.3 / 0.5 / 0.7 / 1.0 | 60 each | 1 / 0 / 2 / 3 | 0 / — / 15, 44 / 30, 41, 44 |
| M4 inpaint single / multiple | 65 each | 0 / 1 | — / 4 |
| M4 outpaint 1.5 / 2.0 | 60 each | 0 / 0 | — / — |

Example images and visual issues: [M3 img2img 0.9, attempt 0001](data/pools/m3-img2img-strength-0.9/images/m3-img2img-strength-0.9-0001.png) shows an implausibly patterned cat; [M4 inpaint multiple, attempt 0034](data/pools/m4-inpaint-multiple/images/m4-inpaint-multiple-0034.png) adds a frame-like/ornamental background; [M4 outpaint 2.0, attempt 0034](data/pools/m4-outpaint-2.0/images/m4-outpaint-2.0-0034.png) illustrates an awkward framed composition. The full sweeps remain available in each pool's contact sheets.

These pools cannot be retrained or evaluated safely on the official course split. Of the 15 source photos used for the M3 pools, 14 are outside the course's Egyptian Mau training set. The M4 pools use 13 sources for inpainting, 12 of which are outside that training set; each outpaint pool uses 15 sources, 14 outside it. Thus the generated images derive from photos assigned to validation or test. Reusing the pools would leak evaluation images into training. A valid M3/M4 rerun requires new pools made only from the official 15 training photos; without regenerating those diffusion images, no course-compliant M3/M4 classifier result is available. The previously saved M3 validation table and sweep plots use the old split and must remain labeled legacy evidence, not course-protocol results.

Previously recorded M3/M4 metrics use another split and are archived only; they are not included in the current comparison. The legacy Meeting 3 [validation table](results/meeting3/validation_summary.csv) and [sweep plot](results/meeting3/validation_sweeps.png) cover all existing M3 pools and are preserved with that limitation clearly stated.

## 5. Conclusion and remaining work

On the current course split, guidance 2 improved test recall by 13.34 points and macro-F1 by 1.62 points over the matched real-only baseline. It is the strongest tested condition so far, but the result is specific to the retained classifier and protocol. Meeting 1 augmentation did not beat oversampling on recall. The second classical augmentation variant remains untested. A final course recommendation across Meetings 1-4 is not justified until that variant is evaluated and valid M3/M4 pools/results are available.

Per-seed results, plots, and the independent Meeting 1 audit are under `results/`; Meeting 2's selection and test results are in `results/meeting2/`. Historical cross-meeting tables in `EXPERIMENTS.md`, `final_comparison.csv`, and `meeting5_test_results.json` use the previous, incompatible protocol and must not be presented as the current course comparison.
