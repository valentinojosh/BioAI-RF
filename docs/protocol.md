# Revised Phase I research protocol

## Research question and hypotheses

Can targeted Gaussian corruption during training improve generalization and predictive calibration
for pediatric chest radiograph classification? The study will quantify robustness under Gaussian
noise and blur, generalization to reduced contrast withheld during training, high-confidence errors,
clean-image trade-offs, and consistency across matched seeds.

The working hypothesis is that Gaussian augmentation improves performance in the trained corruption
families. Improvement on reduced contrast and lower high-confidence error frequency are separate
questions. Clean-image accuracy may decrease. Each result is empirical and may vary by severity.

MedMNIST+ supplies standardized medical images and MedMNIST-C supplies a modality-specific
corruption benchmark and augmentation methods. The earlier pretrained experiment used these same
test images and motivated this protocol. That exposure limits the independence of the revised
benchmark comparison. Fix the protocol before definitive training and reserve test outcomes for
the separately authorized final analysis. [MedMNIST+](https://doi.org/10.5281/zenodo.10519652) · [MedMNIST-C paper](https://arxiv.org/abs/2406.17536) · [Benchmark archive](https://doi.org/10.5281/zenodo.11471504)

## Dataset and correction

| Partition | Original normal / pneumonia | Corrected normal / pneumonia |
| --- | ---: | ---: |
| Training | 1,214 / 3,494 | 1,214 / 3,494 |
| Validation | 135 / 389 | 135 / 381 |
| Official test | 234 / 390 | 234 / 390 |

Both dataset archives passed the publishers' MD5 checks. Label 0 is normal and label 1 is pneumonia.
Audit original C-order grayscale pixel bytes with SHA-256. Eight shared training–validation hashes
occurred in ten training rows and eight validation rows. Preserve all training rows. Exclude the
original validation indices 61, 105, 172, 236, 244, 253, 302, and 473. Zero exact training–validation
overlap remains. Test shared zero exact hashes with either development split. Twenty-seven distinct
duplicate groups were recorded across the archive, including 18 groups with repeated training rows,
zero with repeated validation rows, and three byte-identical pairs within test. Group counts can
overlap partition categories. There were no conflicting labels. Preserve all within-split duplicates.
Any future conflicting labels or development–test exact match blocks approval of a rebuilt manifest.

The near-duplicate screen compares mean-centered 32×32 block averages with Pearson correlation at
least 0.97. Non-exact candidates would receive full-resolution Pearson and mean absolute pixel
difference. The strong threshold is Pearson ≥0.995 and MAE ≤4 uint8 levels. The audit found zero
non-exact cross-partition candidates above the screen threshold. This procedure can miss changed
framing, orientation, or exposure and cannot establish clinical or patient identity.

The manifest uses a deterministic JSON encoding and original zero-based indices. Its approved
SHA-256 is `9a546d43944e15e80c8bd776b6ec181b64d4cbcf002d2fa1ea67fdf85b71cc67`.
The original archives are preserved. Source resizing and standardization occurred before release.
Keep the published 224 × 224 pixels and use no further cropping or resizing.

## Controlled training

Model A always uses original images. Model B uses one transformation per presentation, with
probabilities 0.50 original, 0.25 Gaussian noise, and 0.25 Gaussian blur. Generate corruptions
dynamically from clean training pixels before normalization. The official MedMNIST-C 0.1.0
`GaussianNoise.apply` and `GaussianBlur.apply` methods consume grayscale Pillow input. Select a
discrete uniform severity 1–5, translating to indices 0–4. The Gaussian noise values are **0.04,
0.05, 0.06, 0.07, 0.08** standard deviation on the unit scale. Gaussian blur kernel widths are
**3, 5, 7, 9, 11** pixels with torchvision's default sigma. The registry contains a sixth blur
kernel of 13, while the official dataset manager iterates over the first five values. Reduced
contrast is withheld from both arms. The study does not assume byte-identical corruption draws
between training and the published test archive. [MedMNIST-C 0.1.0 wheel](https://pypi.org/project/medmnistc/0.1.0/)

Normalize by first dividing values by 255. Use the global grayscale population mean
**0.5716588786607198** and population standard deviation **0.17703843274500217**, calculated with an
integer histogram on the 236,228,608 original pixels of the corrected training partition. Use the
same normalization for clean, augmented, validation, and future test images. Replicate the resulting
grayscale tensor into three channels.

ResNet-18 uses default random feature initialization and a new random two-logit linear head. Train
all 11,177,538 parameters. Match the complete initial parameter and buffer state between strategies
for each seed. Use the same underlying sample and batch order within each seed. Initialization,
epoch shuffle, transform selection, discrete severity, and noise draws have distinct RNG streams.

| Setting | Value |
| --- | --- |
| Seeds | 42, 123, 456 for definitive research, 42 for smoke and preliminary |
| Batch and loader | 32 images, zero workers on Windows, final partial batch retained |
| Optimizer and loss | AdamW, unweighted two-logit cross-entropy |
| Initial learning rate and weight decay | 0.001 and 0.0001 |
| Scheduler | ReduceLROnPlateau on clean validation loss, patience 4, factor 0.5, minimum 0.000001 |
| Full epoch limit | 100 total, early stopping eligible at epoch 30 |
| Early stopping | Patience 15, improvement tolerance 0.0001 |
| Selection | Strictly lowest clean validation loss, earlier checkpoint on an exact tie |
| Compute | CUDA with automatic mixed precision |

Use the same starting settings in both arms. Preliminary training will check full-dataset
throughput, learning curves, and AMP update behavior. Any later change belongs in an explicit
protocol revision recorded before test inference. Clean validation supplies one shared selection
criterion and cannot directly measure corrupted-image performance.

The completed preliminary run pair used this configuration and kept the two ten-epoch histories
for future continuation. The preliminary instrumentation records executed optimizer steps, scaler
changes, representative layer updates, and class-sensitive validation diagnostics. These are
engineering observations under the locked protocol. The model, augmentation, normalization,
optimizer, loss, and selection rules remain those specified above.

## Eventual test analysis

Evaluate six models across one clean and 15 corrupted conditions. This yields 9,984 predictions
per model and 59,904 total on the same 624 test positions. Each model uses one frozen
validation-loss winner. Report accuracy, balanced accuracy, sensitivity, specificity, precision,
F1, AUROC, confusion matrices, mean confidence, confidence among incorrect predictions, ECE,
Brier score, negative log-likelihood, and high-confidence incorrect predictions. Pneumonia is the
positive class. Class calls use argmax. The confidence–accuracy gap is mean max-softmax confidence
minus accuracy. ECE uses 15 equal-width bins weighted by occupancy. Binary Brier uses pneumonia
probability. High-confidence errors are incorrect predictions with confidence ≥0.90. Report
frequency among all rows, the conditional error rate, and coverage.

Compare clean-to-corrupted changes and augmented-minus-clean changes within matched seeds,
separately for each severity. Report seed-level values, means, sample standard deviations, and
confusion matrices across the three seeds. Summarize clean, encountered, and withheld conditions.
Image-level bootstrap intervals are conditional on one trained checkpoint. They do not represent
between-seed variability or account for clustering by patient. Unique positional pairing was
corroborated for 618 of 624 positions in the earlier benchmark audit. The three byte-identical
pairs prevent full-cohort paired image-level claims. The single withheld corruption and three
seeds limit generalization. The outcomes are exploratory benchmark findings.

## Reading implementation diagnostics

**Random initialization** samples the starting model parameters. A **seed** reproduces the sampling
and other controlled random streams. In **supervised learning**, a **forward pass** produces logits
for known labels. **Cross-entropy** penalizes low probability assigned to the true label.
**Backpropagation** calculates gradients. **AdamW** uses gradient history and decoupled weight decay
to update the parameters. The **learning rate** governs update size. **Augmentation** varies
training inputs while preserving labels. **Checkpoint selection** uses clean validation loss.
**Generalization** concerns performance outside training inputs. **Data leakage** occurs when
development decisions gain information from intended evaluation data. **Calibration** compares
confidence with observed correctness. The two-epoch smoke results exercise these operations.
