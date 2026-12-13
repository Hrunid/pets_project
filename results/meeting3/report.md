# Meeting 3 — generation from training photos

> **Legacy results — not course-comparable.** This report, [validation table](validation_summary.csv), and [sweep plot](validation_sweeps.png) use the old split and seeds. Fourteen of the 15 generation-source photos are outside the official course training set, so these metrics and plots are preserved for provenance only and must not be used in the current cross-meeting comparison.

## Protocol

All eight sweeps use the same 15 Egyptian Mau source photographs, the Meeting 2 winning prompt and negative prompt, Stable Diffusion 1.5, DPM-Solver, 30 inference steps, guidance 7.5, and matched per-image seeds. The img2img sweeps change only strength (0.3, 0.5, 0.7, 0.9); the IP-Adapter sweeps change only adapter scale (0.3, 0.5, 0.7, 1.0). Each pool contains 110 attempts and records its source image and hash.

The selected source photos are pinned to the training set in all five holdouts. The other 55 Mau images are split into five additional training, 20 validation, and 30 test images. This prevents a source photo or its generated derivatives from appearing in validation or test. The remaining seven breeds retain the Meeting 2 split counts.

The classifier is frozen ImageNet ResNet-18 features and logistic regression. Feature scaling is fit only on real training images and shared across conditions. Each synthetic condition contributes 55 usable generated images.

## Validation results

Mean ± sample standard deviation over five paired holdouts. Selection is based on validation results and paired contact sheets, never test results.

| Condition | Mau recall | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Real-only baseline | 72.00% ± 8.37% | 85.94% ± 2.68% | 86.00% ± 2.60% |
| Meeting 2 guidance 2 | 88.00% ± 5.70% | 86.37% ± 2.67% | 86.50% ± 2.64% |
| img2img-strength-0.3 | 77.00% ± 9.08% | 86.06% ± 2.72% | 86.12% ± 2.70% |
| img2img-strength-0.5 | 76.00% ± 11.40% | 86.20% ± 2.35% | 86.25% ± 2.38% |
| img2img-strength-0.7 | 77.00% ± 9.08% | 86.57% ± 1.99% | 86.62% ± 2.01% |
| img2img-strength-0.9 | 78.00% ± 8.37% | 86.31% ± 1.19% | 86.37% ± 1.20% |
| ipadapter-scale-0.3 | 74.00% ± 7.42% | 85.82% ± 2.70% | 85.88% ± 2.67% |
| ipadapter-scale-0.5 | 76.00% ± 7.42% | 86.07% ± 1.58% | 86.12% ± 1.62% |
| ipadapter-scale-0.7 | 78.00% ± 4.47% | 86.31% ± 1.19% | 86.37% ± 1.20% |
| ipadapter-scale-1.0 | 72.00% ± 8.37% | 85.51% ± 1.71% | 85.62% ± 1.71% |

## Paired visual review

Compare the source/generated pairs in each pool contact sheet. Record near-copies, pose/background changes, anatomy or breed errors, copied artifacts, and whether spotting remains recognizable. A plausible image is not automatically useful training data.

### m3-img2img-strength-0.3

![Source and generated pairs: m3-img2img-strength-0.3](../../data/pools/m3-img2img-strength-0.3/contact-sheet.jpg)

### m3-img2img-strength-0.5

![Source and generated pairs: m3-img2img-strength-0.5](../../data/pools/m3-img2img-strength-0.5/contact-sheet.jpg)

### m3-img2img-strength-0.7

![Source and generated pairs: m3-img2img-strength-0.7](../../data/pools/m3-img2img-strength-0.7/contact-sheet.jpg)

### m3-img2img-strength-0.9

![Source and generated pairs: m3-img2img-strength-0.9](../../data/pools/m3-img2img-strength-0.9/contact-sheet.jpg)

### m3-ipadapter-scale-0.3

![Source and generated pairs: m3-ipadapter-scale-0.3](../../data/pools/m3-ip-adapter-scale-0.3/contact-sheet.jpg)

### m3-ipadapter-scale-0.5

![Source and generated pairs: m3-ipadapter-scale-0.5](../../data/pools/m3-ip-adapter-scale-0.5/contact-sheet.jpg)

### m3-ipadapter-scale-0.7

![Source and generated pairs: m3-ipadapter-scale-0.7](../../data/pools/m3-ip-adapter-scale-0.7/contact-sheet.jpg)

### m3-ipadapter-scale-1.0

![Source and generated pairs: m3-ip-adapter-scale-1.0](../../data/pools/m3-ip-adapter-scale-1.0/contact-sheet.jpg)

## Test status

No Meeting 3 test results have been recorded. Choose the best pool of each mode from validation results and the contact sheets before running the test command.

