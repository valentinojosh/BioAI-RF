# Phase I retrospective diagnostics

**Josh Valentino** · Independent research · Experiment rf-c4968a007d

These exploratory checks were planned after the definitive test results were known. They ask whether class exposure or differences between the training and benchmark transformations could help explain the lower normal-class recall. They also examine how classification, ranking, and confidence differed among the existing checkpoints. The [retrospective plan](../../../docs/retrospective-diagnostic-plan.md) records the questions and design. The [reproduction guide](../../../docs/retrospective-reproduction.md) explains how to repeat the checks using retained records and official images.

## Augmentation implementation and image behavior

The test compared the training transformations with the original Gaussian algorithms in the verified MedMNIST-C 0.1.0 wheel, using their published method bodies and parameters. Severity levels 1–5 map to indices 0–4. The noise standard deviations are 0.04–0.08 in steps of 0.01 and the blur kernel widths are 3, 5, 7, 9 and 11 pixels. Torchvision’s default blur derives sigma as 0.3 × ((kernel − 1)/2 − 1) + 0.8, giving 0.8, 1.1, 1.4, 1.7 and 2.0 pixels per axis, with reflected padding. The adapter passes 224 × 224 × 1 uint8 arrays through Pillow grayscale. Noise is applied on the unit scale, clipped to [0,1] and truncated to uint8. Augmentation precedes global training-derived normalization and replication into three identical model input channels. All twenty comparisons with independently prepared reference arrays matched. Full and partial batch checks preserved source pixels and labels. The audit inspected the two relevant methods directly from the wheel so that it could test them without importing the rest of the registry and its unrelated dependencies.

The image samples were balanced by design to compare transformation effects between classes. The training sample contained 128 normal and 128 pneumonia images. The test sample contained 64 positions per class drawn from the 618 with unique clean-to-corrupted matches across the Gaussian conditions. Six ambiguous positions were excluded. The design used three independent noise draws per source and severity, averaged within image, and one blur application per severity. It produced 9,344 realization records, including originals, 7,680 diagnostic transformations and 1,280 published corrupted images. Source averaging yielded 5,504 source-condition rows. Private panels display four predetermined images per class with fixed 0–255 scaling. The panels illustrate increasing fine texture under noise and progressively smoother edges under blur.

At severity five, mean absolute noise change on the unit scale was 0.0632 for normal and 0.0636 for pneumonia training sources. Mean structural similarity (SSIM) was 0.398 and 0.286, respectively. Newly zero pixels averaged 0.372% and 0.256%, while actual pre-clipping values below zero were 0.864% and 0.303%. Pre-clipping values above one were 0.422% and 0.243%. Endpoint saturation, new saturation and clipping therefore describe different quantities. At blur severity five, mean absolute change was 0.0192 and 0.0122, and SSIM was 0.869 and 0.912. Mean squared gradient energy fell from original by 75.7% and 74.3%. Original intensity and edge statistics already differed across the sampled classes. The image statistics characterize pixels and the benchmark lacks lesion-level annotations or a radiologist reference.

### Dynamic and published corruptions

Published Gaussian noise had 66.9–67.1% of the residual root mean squared error (RMSE) of direct grayscale training augmentation in the sampled classes and at equivalent nominal severities. The training procedure therefore introduced about 49% stronger effective noise. The wheel dataset manager converts sources to RGB before applying corruption and converts PneumoniaMNIST back to grayscale. The training adapter used the same method on a single plane. A targeted replay of the wheel’s RGB sequence on the same test positions reproduced published-like RMSE across both classes and all five levels. The maximum absolute gap between mean RGB replay RMSE and mean published RMSE was under 0.000034. Averaging independent channel residuals with luminance weights attenuates their magnitude. The retained evidence does not establish exact release draws or generation library versions.

Blur matched pixel for pixel at levels 1, 3, 4 and 5 for all 128 positions. At level two, 48 of 128 matched exactly. The average absolute difference across the full level was about 0.0000000745 on the unit scale. The RGB round trip left the same pattern, and the origin of those sparse differences remains unverified. These results support close blur compatibility and a measurable train-to-benchmark noise-strength mismatch. The training adapter matched its approved grayscale recipe. The impact of the difference on model performance remains unknown. The [image statistics figure](figures/image_statistics.png) shows the difference across all severity levels.

## Historical exposure by class

To test whether one class was transformed more often, the audit reconstructed the augmentation assignments from each run’s sample order and random streams. The resulting 185 epoch-order hashes and all category and severity counts matched the training evidence. The check accounted for 870,980 presentations, including the final batch of four in every epoch.

| Strategy and true class | Presentations | Original | Noise | Blur | Transformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, normal | 110,474 | 110,474 | 0 | 0 | 0.00% |
| Clean, pneumonia | 317,954 | 317,954 | 0 | 0 | 0.00% |
| Augmented, normal | 114,116 | 57,492 | 28,391 | 28,233 | 49.62% |
| Augmented, pneumonia | 328,436 | 164,816 | 81,867 | 81,753 | 49.82% |

Within the augmented runs, normal and pneumonia presentations received noise 24.88% and 24.93% of the time and blur 24.74% and 24.89%. Each corruption and severity was near 5% of class presentations. The 0.20 percentage-point (pp) difference in overall transformed exposure is consistent with the shared random policy. The majority class contributed about 2.88 times as many image presentations and transformations. The effects of imbalance and unweighted cross-entropy remain unresolved. The [exposure and checkpoint comparison](figures/exposure_checkpoint.png) shows both the within-class exposure and the change from validation to test performance.

## Fixed decisions, ranking and confidence

Entries are means across three seeds per strategy. False positives (FP) are computed per 234 true normal positions per model and condition. False negatives (FN) are computed per 390 true pneumonia positions.

| Condition | Training strategy | Sensitivity (%) | Specificity (%) | Mean FP | Mean FN | Pneumonia predictions (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Conventional | 99.23 | 68.09 | 74.7 | 3.0 | 73.99 |
| Original | Augmented | 99.66 | 59.69 | 94.3 | 1.3 | 77.40 |
| Noise 5 | Conventional | 99.15 | 65.38 | 81.0 | 3.3 | 74.95 |
| Noise 5 | Augmented | 99.66 | 57.83 | 98.7 | 1.3 | 78.10 |
| Blur 5 | Conventional | 99.83 | 54.27 | 107.0 | 0.7 | 79.54 |
| Blur 5 | Augmented | 99.83 | 53.42 | 109.0 | 0.7 | 79.86 |
| Reduced contrast 5 | Conventional | 100.00 | 6.70 | 218.3 | 0.0 | 97.49 |
| Reduced contrast 5 | Augmented | 100.00 | 5.98 | 220.0 | 0.0 | 97.76 |

Lower specificity drove the clean-image balanced-accuracy deficit. Across all corrupted conditions, specificity was 56.03% vs 50.37%, and sensitivity was 99.60% vs 99.82%. Normal positions assigned pneumonia probabilities of at least 0.99 increased from 19.18% to 24.88%. There was seed and condition variation. For example, the mean of normal-class model medians was lower with augmentation at severity-five blur, 0.346 vs 0.383.

High-confidence errors (confidence at least 0.90) rose from 11.36% to 13.69% of all corrupted predictions. Expected calibration error rose from 13.21% to 15.88%, and the signed confidence–accuracy gap rose from 12.82 to 15.59 pp. The rate among true normal observations rose from 30.26% to 36.40%, versus 0.017% to 0.063% among true pneumonia observations. False positives accounted for 3,186 of 3,189 high-confidence errors in the conventional arm and 3,833 of 3,844 in the augmented arm across repeated corrupted evaluations. Average false-positive confidence increased from 0.896 to 0.916, and mean false-positive count rose from 102.9 to 116.1 per model-condition. The machine-readable results retain distinct denominators for all predictions, high-confidence predictions, true-class observations and errors.

At reduced-contrast severity five, seed 42’s augmented model achieved AUROC 0.9492 while the existing 0.5 decision boundary yielded 390 true positives, 232 false positives, no false negatives and two true negatives. It predicted pneumonia at 622 of 624 positions and achieved 50.43% balanced accuracy. Severe reduced-contrast mean AUROC rose from 0.8250 to 0.8790, with a gain in all three matched seeds. The [class reliability figure](figures/class_reliability.png) compares the fixed decisions across seeds, and the [probability distributions](figures/probability_distributions.png) show where scores lie relative to the decision rule. The [severe-contrast example](figures/severe_contrast.png) shows the ranking curve and fixed decisions for seed 42.

## Baseline-relative degradation

Loss is original-image balanced accuracy minus corrupted balanced accuracy for the same checkpoint. Positive matched advantage indicates a smaller augmented loss. Each family mean weights its five severities equally. The uncertainty column is the sample standard deviation (SD) across three seed-paired differences.

Original mean balanced accuracy was 83.66% for conventional training and 79.67% for augmented training.

| Family | Conventional corrupted (%) | Augmented corrupted (%) | Conventional loss (pp) | Augmented loss (pp) | Matched advantage ± SD (pp) | Relative reduction (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian noise | 82.87 | 79.25 | 0.79 | 0.43 | 0.36 ± 0.62 | 45.7 |
| Gaussian blur | 79.77 | 78.09 | 3.89 | 1.58 | 2.31 ± 2.29 | 59.3 |
| Reduced contrast | 70.79 | 67.95 | 12.87 | 11.72 | 1.14 ± 4.13 | 8.9 |

The matched advantage was positive in two of three pairs for noise, all three for blur, and two of three for reduced contrast.

The relative reduction divides the mean loss difference by the conventional mean loss. Noise has a small reference loss. The clean–augmented gap narrowed from 3.99 pp on originals to 0.43 pp at blur severity five, an 89.3% narrowing. Conventional training retained slightly higher absolute mean performance. Negative degradation is retained when corrupted performance exceeds the model’s own baseline. The lower augmented baseline and the near-single-class decisions under severe contrast both affect interpretation. In a binary test containing both classes, a classifier that always predicts one class achieves 50% balanced accuracy. Performance can fall below 50% when errors are systematically wrong. The [degradation figure](figures/degradation.png) shows both the absolute scores and losses from each baseline.

## Checkpoint selection and development-to-test discrepancy

Clean-validation loss selected epochs 16, 9 and 9 for conventional training and 8, 19 and 14 for augmentation, in seed order 42, 123 and 456. Peak validation balanced accuracy occurred at a different epoch in four of six runs. All six completed through early stopping after 30–34 epochs with four learning-rate reductions each. First-epoch validation balanced accuracy ranged from 74.81% to 94.11%. The recorded optimizer schedule included 27,380 updates, with 27,373 successful and seven skipped. Selected validation balanced accuracy averaged 96.41% and 97.03%, falling to 83.66% and 79.67% on original-image test. The respective development-to-test gaps were 12.75 and 17.36 pp. Full loss, sensitivity, specificity, AUROC, and scheduler trajectories were retained. Alternate checkpoint performance and the causes of the split discrepancy remain unknown.

## Interpretation and limits

**Established observations.** The approved adapter executed its grayscale pipeline as specified. The documented RGB pipeline reproduced the lower published noise magnitude. Historical class exposure proportions were similar. Augmentation reduced baseline-relative losses and improved severe-contrast ranking, alongside lower absolute mean balanced accuracy and worse calibration.

**Evidence-supported interpretations.** Reduced specificity accounts for lower balanced accuracy on original and most corrupted images. Ranking and fixed decisions highlight different reliability properties. Lower starting performance and near-single-class outcomes can affect baseline-relative loss. Nominal noise severity did not align effective strength across pipelines.

**Plausible explanations.** Class imbalance, unweighted cross-entropy, corruption frequency, altered visual information, clean-validation selection and development-to-test distribution differences could contribute. The benchmark lacks the patient-level and acquisition information needed to evaluate these hypotheses.

**Unresolved questions.** Controlled comparisons of channel-matched augmentation, exposure frequency, class balancing and validated operating points would be needed to attribute causal effects. More matched seeds, additional architectures and datasets, and external patient cohorts would test generalizability. No new checkpoint, threshold, or calibration was fitted.
