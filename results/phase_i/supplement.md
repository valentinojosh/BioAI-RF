# Phase I Scientific Supplement

**Josh Valentino** · Independent research

This supplement accompanies *Classification Robustness and Predictive Reliability under Gaussian Corruption Augmentation: A PneumoniaMNIST Study*. It records the training outcomes, reliability measures, and detailed figure sources that support the article. The underlying tables and original graphic files retain their historical identities. The publication figures use the same verified numbers.

## S1. Training and checkpoint selection

The validation split contained 516 corrected original images. For each strategy and seed, the checkpoint with the lowest clean-validation loss was selected before test evaluation. The best-loss epoch differed from the highest validation balanced-accuracy epoch in four runs.

**Table S1. Checkpoint selection on clean validation.**

| Training strategy | Seed | Final epoch | Selected epoch | Selected loss | Balanced accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conventional | 42 | 31 | 16 | 0.07574 | 97.73 |
| Gaussian augmented | 42 | 30 | 8 | 0.06254 | 97.10 |
| Conventional | 123 | 30 | 9 | 0.08533 | 94.16 |
| Gaussian augmented | 123 | 34 | 19 | 0.06833 | 96.75 |
| Conventional | 456 | 30 | 9 | 0.06806 | 97.34 |
| Gaussian augmented | 456 | 30 | 14 | 0.06959 | 97.25 |

Before training, the matched initial states predicted pneumonia for 515, 515, and 516 of 516 validation images, respectively. Their balanced accuracies were 49.87%, 49.87%, and 50.00%. The majority-pneumonia rule yielded 73.84% ordinary accuracy and 50% balanced accuracy on this split. This illustrates why the study used class-specific recall in its primary classification measure.

## S2. Reliability and calibration by family

Confidence is the larger class probability. High confidence means confidence of at least 0.90. **Error frequency** divides high-confidence errors by all predictions. **Coverage** divides high-confidence predictions by all predictions. **Conditional error rate** divides high-confidence errors by high-confidence predictions. Each table entry averages five conditions per family within seed and then across seeds. The original-image rows have one condition per seed.

**Table S2. High-confidence predictions and errors, in percent.**

| Condition | Training | Error frequency (%) | Coverage (%) | Conditional error (%) |
| --- | --- | ---: | ---: | ---: |
| Original images | Conventional | 7.53 | 87.23 | 8.61 |
| Original images | Augmented | 9.94 | 89.16 | 11.07 |
| Gaussian noise | Conventional | 7.80 | 86.81 | 8.95 |
| Gaussian noise | Augmented | 10.22 | 89.26 | 11.38 |
| Gaussian blur | Conventional | 9.35 | 85.94 | 10.82 |
| Gaussian blur | Augmented | 11.32 | 89.20 | 12.65 |
| Reduced contrast | Conventional | 16.92 | 89.19 | 18.63 |
| Reduced contrast | Augmented | 19.52 | 90.66 | 21.30 |

The signed confidence–accuracy gap is the mean confidence minus ordinary accuracy, in percentage points. Expected calibration error (ECE) averages the absolute difference between confidence and accuracy within confidence bins, weighted by the number of predictions in each bin. Brier score measures squared probability error, while negative log-likelihood (NLL) penalizes low probabilities assigned to the reference class.

**Table S3. Reliability measures by condition or family.**

| Condition | Training | Signed gap (pp) | ECE (%) | Brier score | NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| Original images | Conventional | 8.47 | 8.76 | 0.105 | 0.564 |
| Original images | Augmented | 12.10 | 12.14 | 0.130 | 0.795 |
| Gaussian noise | Conventional | 8.98 | 9.38 | 0.110 | 0.598 |
| Gaussian noise | Augmented | 12.43 | 12.69 | 0.134 | 0.817 |
| Gaussian blur | Conventional | 10.96 | 11.39 | 0.128 | 0.708 |
| Gaussian blur | Augmented | 13.21 | 13.43 | 0.143 | 0.878 |
| Reduced contrast | Conventional | 18.52 | 18.87 | 0.197 | 1.530 |
| Reduced contrast | Augmented | 21.13 | 21.52 | 0.220 | 1.738 |

<!-- pagebreak -->

## S3. Discrimination and uncertainty

![Figure S1. AUROC across all official corruption severities. Panels A–C show means over three seeds, with one sample standard deviation of the seed results as shading. Severity zero denotes the original-image benchmark. The plot describes relative ranking across thresholds.](figures/manuscript/supplement-auroc.png)

The image bootstrap resampled positions with replacement 1,000 times for a fixed trained model. Its intervals describe evaluation-sample variability. Between-seed standard deviations separately describe variation across the three matched runs. Patient identities were unavailable for either calculation. Valid draws are recorded in the [bootstrap interval table](bootstrap_intervals.csv) and seed variation in the [across-seed summaries](between_seed_summary.csv).

## S4. Retrospective transformation evidence

The comparison used 64 normal and 64 pneumonia test positions with unique clean-to-corrupted matches. It compared the published images with direct grayscale transformation and a replay of the wheel’s RGB-to-grayscale generation path. Noise magnitude is residual root mean squared error on the [0, 1] intensity scale. Each comparison summarizes noise magnitude. Agreement in mean RMSE does not establish pixel-by-pixel equivalence. The exact release draws and library versions remain unknown.

**Table S4. Published Gaussian transformations compared with direct grayscale processing.**

| Test | Observed result | Interpretation |
| --- | --- | --- |
| Gaussian noise, all five levels | Published noise was 66.9–67.1% of grayscale residual magnitude | Grayscale training noise was about 49% stronger at corresponding nominal severities |
| RGB replay, all five noise levels | The absolute difference between mean noise RMSE values was below 0.000034 for each class and severity | Converting independently perturbed RGB channels to grayscale explained the attenuation |
| Gaussian blur, levels 1, 3, 4, and 5 | 512 of 512 exact comparisons | The replay reproduced these published pixel arrays |
| Gaussian blur, level 2 | 48 of 128 exact comparisons, with negligible mean pixel difference | The source of the sparse pixel differences remains unverified |

The [retrospective report](diagnostics/report.md) gives the class-stratified sampling, reconstruction methods, and comparisons of fixed decisions by class. Pixel-level regeneration requires the official image archives and retained sampling records. The public figures and tables summarize the verified diagnostic results.

## S5. Figure and data guide

The original [scientific figure directory](figures) retains the complete severity curves, confidence and accuracy plots, coverage and conditional-error curves, reliability diagrams, and training trajectories. Each file can be opened at its natural size. The [retrospective figure directory](diagnostics/figures) contains the probability distributions, class-specific errors, exposure checks, and image comparisons.

| Evidence | Figure or table files |
| --- | --- |
| Absolute classification, mean confidence, and calibration | classification, confidence, calibration |
| Risk, coverage, and calibration bins | high_confidence_errors, reliability_diagrams |
| Confusion counts and paired differences | confusion_matrices, matched_seed_effects, severity_five.csv |
| Initial state, training, and checkpoint selection | epoch_zero, training_learning_curves, training_validation_curves |
| Workload and augmentation assignments | training_optimizer_and_timing, training_augmentation_exposure |
| Retrospective outcome checks | degradation, severe_contrast, class_reliability, probability_distributions |
| Pixel statistics and exposure | image_statistics, exposure_checkpoint |

The original figure names above are available as PNG and SVG. The manuscript’s three figures, Figure S1, and the technical lifecycle illustration are also provided as individual vector PDFs. The [reproduction guide](reproduce.md) explains how to verify the measurements from the saved records and rebuild the presentation files.
