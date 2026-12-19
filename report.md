# Technical Report: Synthetic Data for Egyptian Mau Recognition

## 1. Protocol and scope

This project studies Egyptian Mau recognition in an eight-breed Oxford-IIIT Pet classifier. The primary metric is Egyptian Mau recall; macro-F1 tracks performance across all classes. The classifier uses frozen ImageNet ResNet-18 features and logistic regression.

The summaries below are based on the experiment outputs saved under `results/`. Meeting 1 contains three runs with 510 original training observations; Meetings 2–4 contain five runs each. Values are mean ± sample standard deviation over the recorded runs.

## 2. Meeting 1: real-data baselines

The saved [results/metrics.csv](results/metrics.csv) and [results/summary.csv](results/summary.csv) contain nine evaluations: three conditions across three runs. The baseline uses 510 training observations; oversampling and augmentation each use 560.

| Condition | Test Mau recall (%) | Test macro-F1 (%) |
|---|---:|---:|
| Real-only | 67.78 ± 6.94 | 84.25 ± 2.21 |
| Oversampling | 72.22 ± 8.39 | 84.83 ± 2.39 |
| Offline augmentation | 78.89 ± 1.92 | 85.95 ± 1.54 |

Within these three paired runs, augmentation is 6.67 percentage points above oversampling in mean Mau recall and 1.13 points higher in macro-F1. The saved run uses crop, rotation, horizontal reflection, and brightness/contrast changes. A second augmentation variant is not present in the results.

## 3. Meeting 2: text-to-image

The saved [results/meeting2/report.md](results/meeting2/report.md) records validation results over five runs and test results for the pool selected on validation. Four existing Stable Diffusion 1.5 pools were reused; `m2-guidance-2` had one safety-blocked attempt and the other pools had none.

| Validation condition | Mau recall (%) | Macro-F1 (%) |
|---|---:|---:|
| Real-only baseline | 69.00 ± 9.62 | 86.97 ± 1.79 |
| Base | 70.00 ± 10.61 | 86.59 ± 1.76 |
| Guidance 2 | **87.00 ± 5.70** | **87.93 ± 1.03** |
| Guidance 15 | 66.00 ± 12.94 | 85.78 ± 1.95 |
| 10 steps | 73.00 ± 7.58 | 86.84 ± 1.50 |

Guidance 2 was selected on validation and contact-sheet review. Its saved test results are:

| Test condition | Mau recall (%) | Macro-F1 (%) |
|---|---:|---:|
| Matched real-only baseline | 62.67 ± 9.25 | 84.13 ± 1.59 |
| Guidance 2 | **83.33 ± 4.08** | **86.81 ± 1.19** |

Contact-sheet review remains necessary: successful generation status does not guarantee a correct or useful breed example.

## 4. Meetings 3 and 4: retained pools

All existing pools and contact sheets are retained. The non-`ok` attempt counts below come from their manifests; separate visual artifacts can occur in `ok` images.

| Pool | Attempts | Non-`ok` count | Non-`ok` attempt indices |
|---|---:|---:|---|
| M3 img2img strength 0.3 / 0.5 / 0.7 / 0.9 | 60 each | 1 / 1 / 0 / 0 | 48 / 2 / — / — |
| M3 IP-Adapter scale 0.3 / 0.5 / 0.7 / 1.0 | 60 each | 1 / 0 / 2 / 3 | 0 / — / 15, 44 / 30, 41, 44 |
| M4 inpaint single / multiple | 65 each | 0 / 1 | — / 4 |
| M4 outpaint 1.5 / 2.0 | 60 each | 0 / 0 | — / — |

Example images and visual issues: [M3 img2img 0.9, attempt 0001](data/pools/m3-img2img-strength-0.9/images/m3-img2img-strength-0.9-0001.png) shows an implausibly patterned cat; [M4 inpaint multiple, attempt 0034](data/pools/m4-inpaint-multiple/images/m4-inpaint-multiple-0034.png) adds a frame-like/ornamental background; [M4 outpaint 2.0, attempt 0034](data/pools/m4-outpaint-2.0/images/m4-outpaint-2.0-0034.png) illustrates an awkward framed composition. The full sweeps remain available in each pool's contact sheets.

The saved M3/M4 test summaries are in [results/meeting3/test/test_summary.csv](results/meeting3/test/test_summary.csv) and [results/meeting4/test/test_summary.csv](results/meeting4/test/test_summary.csv). Of the 15 source photos used for M3 pools, 14 are outside the designated training subset. M4 inpainting uses 13 sources, 12 outside that subset; each outpaint pool uses 15 sources, 14 outside it. Reusing these pools with the associated generated images for training could therefore introduce overlap with evaluation-source photos.

The Meeting 3 [validation table](results/meeting3/validation_summary.csv) and [sweep plot](results/meeting3/validation_sweeps.png) cover the existing M3 pools.

## 5. Conclusion and remaining work

The saved results show higher Meeting 1 test means for offline augmentation than for oversampling, and higher Meeting 2 test means for the selected guidance-2 pool than for its matched baseline. These are summaries of the recorded runs and do not by themselves establish generalization. M3/M4 source overlap should be considered when interpreting their results.

Per-run outputs and summaries are under `results/`. [EXPERIMENTS.md](EXPERIMENTS.md) and the generated `final_comparison.csv`/plot summarize the saved results.
