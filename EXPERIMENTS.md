# Final experiment comparison

> **Course-protocol rerun status:** the current fixed-split results are Meeting 1 and Meeting 2 only. Meeting 3/4 pools were generated from photos not in the official course training split, so they cannot be included without leakage. The historical comparison below uses the previous split/seeds and is retained for provenance only; it is not the final course comparison.

## Current course-protocol test results

| Meeting | Condition | Seeds | Mau recall (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| 1 | Real-only | 0-4 | 73.33 ± 0.00 | 85.93 ± 0.00 |
| 1 | Oversampling | 0-4 | 76.67 ± 0.00 | 85.96 ± 0.00 |
| 1 | Offline augmentation | 0-4 | 76.00 ± 1.49 | 86.28 ± 0.35 |
| 2 | Real-only matched baseline | 0-4 | 73.33 ± 0.00 | 85.93 ± 0.00 |
| 2 | Guidance 2 | 0-4 | 86.67 ± 2.36 | 87.55 ± 0.47 |

Meeting 2 guidance 2 was selected on validation: 85.00% ± 0.00% recall and 88.56% ± 0.29% macro-F1. Its test result improves over its matched baseline, but this repository's frozen ResNet-18/logistic-regression classifier differs from the course template's fine-tuned EfficientNet-B0. The repeated seeds select different added observations; they are not model initializations.

The course-required second Meeting 1 augmentation variant has not been run. Meetings 3 and 4 have no valid course-split results: 14/15 M3 source images and 12/13 M4 inpainting source images are outside the official training split (14/15 for outpainting). Existing generated pools are preserved but cannot be reused under the official split without data leakage. See [report.md](report.md) for pool-level failed-attempt counts, concrete visual examples, and the remaining limitations.

The tables below are **legacy evidence** from the old splits/seeds and do not belong in the current course-protocol comparison.

## Question and protocol

The question is whether adding synthetic Egyptian Mau training images is worth
the quality and compute cost for this eight-breed classifier. The primary
metrics are Egyptian Mau recall and macro-F1. Each test split contains 30 Mau
images. Values below are mean ± sample standard deviation over the available
data-split seeds (not random model initializations); this spread describes
variation across splits, not a confidence interval.

## Selected test results

| Meeting | Condition | Test splits (n) | Mau recall (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| 1 | Real-only baseline | 3 | 67.78 ± 6.94 | 84.25 ± 2.21 |
| 1 | Oversampling | 3 | 72.22 ± 8.39 | 84.83 ± 2.39 |
| 1 | Augmentation | 3 | 78.89 ± 1.92 | 85.95 ± 1.54 |
| 2 | Text-to-image, guidance 2 | 5 | 83.33 ± 4.08 | 86.81 ± 1.19 |
| 3 | Img2img, strength 0.3 | 5 | 71.33 ± 12.61 | 84.70 ± 1.81 |
| 3 | IP-Adapter, scale 0.7 | 5 | 69.33 ± 10.11 | 84.28 ± 1.32 |
| 4 | Inpaint, multiple prompts | 5 | 66.67 ± 13.94 | 84.00 ± 1.61 |
| 4 | Outpaint, scale 2.0 | 5 | 65.33 ± 9.01 | 83.70 ± 1.34 |

![Test recall and macro-F1 for selected methods](final_comparison.png)

The arithmetic differences from the Meeting 1 oversampling and augmentation
means are shown below in percentage points (pp). Except for comparisons among
Meeting 1 conditions, these are **descriptive cross-experiment differences**,
not paired estimates: the meeting protocols and test splits are not identical.

| Condition | Δ recall vs oversampling | Δ macro-F1 vs oversampling | Δ recall vs augmentation | Δ macro-F1 vs augmentation |
|---|---:|---:|---:|---:|
| M1 real-only baseline | -4.44 | -0.58 | -11.11 | -1.70 |
| M1 oversampling | 0.00 | 0.00 | -6.67 | -1.13 |
| M1 augmentation | +6.67 | +1.13 | 0.00 | 0.00 |
| M2 guidance 2 | +11.11 | +1.98 | +4.44 | +0.85 |
| M3 img2img 0.3 | -0.89 | -0.12 | -7.56 | -1.25 |
| M3 IP-Adapter 0.7 | -2.89 | -0.54 | -9.56 | -1.67 |
| M4 inpaint multiple | -5.56 | -0.82 | -12.22 | -1.95 |
| M4 outpaint 2.0 | -6.89 | -1.13 | -13.56 | -2.25 |

The CSV [final_comparison.csv](final_comparison.csv) contains all available
test conditions, including each meeting's matched baseline and the M2/M3
comparators re-evaluated in later meeting protocols. That distinction matters:
the selected M2 run's own test was 83.33% recall / 86.81% macro-F1, while its
re-evaluations in the Meeting 3 and 4 protocols were 84.67% / 86.42%. These
are separate evaluations and must not be averaged together.

## Validation versus test

- **Meeting 1:** augmentation ranked above oversampling and the real-only
  baseline in the recorded validation and test summaries.
- **Meeting 2:** guidance 2 ranked first on validation and beat its matched
  baseline on the selected-pool test. Other M2 settings were not included in
  that held-out test, so their test ranking is unknown.
- **Meeting 3:** the M2 comparator remained ahead of both selected M3 pools.
  The ordering between the selected img2img and IP-Adapter settings changed:
  IP-Adapter had slightly higher validation metrics, while img2img 0.3 was
  higher on the test means.
- **Meeting 4:** the M2 comparator remained ahead in both stages. Validation
  slightly favored outpaint over inpaint among the selected M4 pools, whereas
  the test means slightly favored inpaint. Only the preselected best pool from
  each M4 mode was tested, so this is not a full test ranking of all M4 pools.

## Answers and recommendation

M2 guidance 2 has the highest selected-method point estimate and exceeds the
Meeting 1 augmentation mean, but this is an unpaired cross-protocol comparison.
Within Meeting 1's matched splits, conventional augmentation improved mean Mau
recall by 6.67 pp and macro-F1 by 1.13 pp over oversampling. Guidance 2 ranked
first in M2 validation; it beat its matched baseline in its selected-pool test,
but other M2 settings were not included in that test.

Of the image-conditioned M3 methods, strength 0.3 looked most realistic and
performed above IP-Adapter on the test means; visual review alone did not
predict classifier results, since M2 text-to-image scored higher despite
visible defects. M4 changed backgrounds while preserving the original cat;
its gains over the matched baseline were small and macro-F1 did not improve.
This favors testing new cat appearances over background-only edits, but does
not isolate a causal effect across the different meeting protocols.

**Recommendation: revise and use synthetic data selectively, not as an
unconditional replacement for augmentation.** Guidance 2 is the strongest
candidate in these runs; retain visual quality checks and safety filtering.
Conventional augmentation remains the simpler lower-cost baseline. With only
three Meeting 1 and five later data splits, 30 Mau test images per split,
partially overlapping splits, and differing protocols, these results do not
establish statistical significance or guarantee generalization.

## Generation cost and failures

| Meeting / selected pool | Attempts | Usable | Safety-blocked | Other errors | Recorded generation time |
|---|---:|---:|---:|---:|---:|
| M1 augmentation | 150 transformed examples | 150 | 0 | 0 | Not recorded; offline transforms |
| M1 oversampling | 0 new images | — | 0 | 0 | None |
| M2 guidance 2 | 110 | 109 | 1 (0.91%) | 0 | 14.74 min |
| M3 img2img 0.3 | 60 | 59 | 1 (1.67%) | 0 | 3.64 min |
| M4 inpaint multiple | 65 | 64 | 1 (1.54%) | 0 | 9.90 min |
| M4 outpaint 2.0 | 60 | 60 | 0 | 0 | 9.35 min |

The diffusion timings sum the per-attempt durations recorded in each pool
manifest on the Colab GPU; they are not end-to-end wall-clock estimates. The
four selected diffusion pools took about 37.63 minutes of recorded generation
time and had three safety-blocked outputs among 295 attempts. The other usable
images were not automatically guaranteed to be visually good; contact-sheet
review remains necessary.

## Reproduction and data provenance

From the repository root, regenerate the summary table, generation-cost CSV,
and plot with:

```text
python meeting5.py
```

The script reads the normalized, seed-level
`meeting5_test_results.json` and selected-pool generation manifests from
`data/pools/`; it does not depend on ignored `results/` files. The normalized
test data contains 69 seed-level records from M1–M4; all per-seed validation
records for the tested conditions are in `meeting5_validation_results.json`.
Meeting 3 and Meeting 4 test metrics are calculated from the per-seed records
in `results/meeting3/test/test_metrics.csv` and
`results/meeting4/test/test_metrics.csv`. To recreate both normalized files
from the local experiment outputs, run:

```text
python meeting5.py --refresh-local-results
```

The default command performs no training, test run, or GPU computation.

The full meeting-specific procedures and generation commands are documented
in [README.md](README.md). Detailed per-meeting observations and results are
in [report.md](report.md).

## Eight-minute presentation outline

| Time | Content |
|---|---|
| 1 min | Research question, fixed classifier and split protocol |
| 2 min | M2 text-to-image, M3 image-conditioned methods, M4 background edits, and observed failures |
| 3 min | Test means and split variation; explain the unmatched cross-meeting comparisons |
| 2 min | Recommendation: selective use of M2 guidance 2, conventional augmentation as the low-cost baseline, and limitations |

Reserve the remaining four minutes for questions, as required by the course.
