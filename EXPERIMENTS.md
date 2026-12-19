# Experiment results

> The tables summarize experiment outputs saved under `results/`. Meeting 1 has three recorded runs; Meetings 2–4 have five each. Some M3/M4 source photos are outside the designated training subset.

## Saved test results

Values below are mean ± sample standard deviation from the saved test summaries. The protocols and test splits differ between meetings, so cross-meeting differences are descriptive rather than paired estimates.

## Question and protocol

The question is whether adding synthetic Egyptian Mau training images is worth
the quality and compute cost for this eight-breed classifier. The primary
metrics are Egyptian Mau recall and macro-F1. Each test split contains 30 Mau
images. Values below are mean ± sample standard deviation over the available
runs; this spread describes variation across runs, not a confidence interval.

## Selected test results

| Meeting | Condition | Runs (n) | Mau recall (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| 1 | Real-only baseline | 3 | 67.78 ± 6.94 | 84.25 ± 2.21 |
| 1 | Oversampling | 3 | 72.22 ± 8.39 | 84.83 ± 2.39 |
| 1 | Augmentation | 3 | 78.89 ± 1.92 | 85.95 ± 1.54 |
| 2 | Text-to-image, guidance 2 | 5 | 83.33 ± 4.08 | 86.81 ± 1.19 |
| 3 | Img2img, strength 0.3 | 5 | 71.33 ± 12.61 | 84.70 ± 1.79 |
| 3 | IP-Adapter, scale 0.7 | 5 | 69.33 ± 10.11 | 84.28 ± 1.32 |
| 4 | Inpaint, multiple prompts | 5 | 66.67 ± 13.94 | 84.00 ± 1.61 |
| 4 | Outpaint, scale 2.0 | 5 | 65.33 ± 9.01 | 83.70 ± 1.34 |

![Test recall and macro-F1 for selected methods](final_comparison.png)

The arithmetic differences from the Meeting 1 oversampling and augmentation
means are shown below in percentage points (pp). Only differences among
Meeting 1 conditions are paired. All cross-meeting differences are descriptive:
the protocols and test splits are not identical.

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

**Takeaway:** in these saved runs, guidance
2 is the strongest selected synthetic-data condition, while conventional
augmentation is the simpler lower-cost baseline. Retain visual quality checks
and safety filtering. With only three Meeting 1 and five later data splits,
30 Mau test images per split, partially overlapping splits, and differing
protocols, these results do not establish statistical significance or guarantee
generalization.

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

The script reads the normalized, run-level
`meeting5_test_results.json` and selected-pool generation manifests from
`data/pools/`; it does not depend on ignored `results/` files. The normalized
test data contains 69 run-level records from M1–M4; all validation
records for the tested conditions are in `meeting5_validation_results.json`.
Meeting 3 and Meeting 4 test metrics are calculated from the run-level records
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
| 1 min | Research question, classifier and evaluation protocol |
| 2 min | M2 text-to-image, M3 image-conditioned methods, M4 background edits, and observed failures |
| 3 min | Test means and split variation; explain the unmatched cross-meeting comparisons |
| 2 min | Recommendation: selective use of M2 guidance 2, conventional augmentation as the low-cost baseline, and limitations |

Reserve the remaining four minutes for questions.
