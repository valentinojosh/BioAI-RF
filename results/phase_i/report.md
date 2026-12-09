# Classification Robustness and Predictive Reliability under Gaussian Corruption Augmentation: A PneumoniaMNIST Study

**Josh Valentino** · Independent research

## Abstract

**Objective.** To assess how training with Gaussian noise and blur changes classification, discrimination, and predictive reliability under controlled degradation of pediatric chest radiographs from PneumoniaMNIST.

**Methods.** Three matched pairs of randomly initialized ResNet-18 classifiers compared conventional clean training with Gaussian corruption-augmented training. One checkpoint per run was selected by clean-validation loss and evaluated at 624 official test positions under 16 conditions. The test included reduced contrast, which was excluded from training to assess performance under unfamiliar degradation.

**Results.** Augmentation reduced the mean decline in balanced accuracy from each strategy’s own original-image performance. Loss under Gaussian blur fell from 3.89 to 1.58 percentage points, with smaller losses in all three pairs. The augmented strategy had lower absolute mean balanced accuracy on original images and across all corruption families. At the highest reduced-contrast severity, mean area under the receiver operating characteristic curve (AUROC) increased from 0.8250 to 0.8790, although balanced accuracy remained near 53% under the fixed decision rule. Across corrupted conditions, high-confidence errors increased from 11.36% to 13.69% of predictions, and calibration worsened.

**Conclusion.** Gaussian augmentation reduced some performance losses and improved ranking under severe reduced contrast. The trade-offs in fixed decisions and confidence illustrate the value of assessing these outcomes separately. The study used one benchmark, one architecture, and three seed pairs. Patient-level independence could not be established.

**Keywords.** Biomedical image classification, PneumoniaMNIST, corruption robustness, predictive calibration, matched seeds

## 1. Introduction

Changes in image acquisition or processing can alter the appearance of a radiograph. A classifier may still assign higher scores to pneumonia images than to normal images yet make poor decisions if both groups receive scores above its decision threshold. The confidence assigned to those decisions can also change. The study therefore measured classification at the existing decision rule, discrimination across score thresholds, and the reliability of predicted confidence.

ImageNet-C established a framework for evaluating performance under graded image corruptions [1]. MedMNIST adapted standardized benchmark datasets to biomedical image classification [2]. PneumoniaMNIST draws on the pediatric chest radiographs described by Kermany et al. [3]. MedMNIST-C provides modality-specific corruptions at several severity levels and has shown AUROC improvements from targeted augmentation across multiple datasets [4]. The present experiment isolated Gaussian noise and blur on one benchmark. Excluding reduced contrast from training made it possible to evaluate one unfamiliar degradation family under the same protocol.

An earlier exploratory study with ImageNet-pretrained models motivated the question. The present comparison trained ResNet-18 models from random initialization [5]. Matching the seeds aligned initialization and sample order, controlling these two sources of variation when comparing strategies. Calibration was assessed directly because high classification confidence can persist when decisions become less accurate [6].

## 2. Materials and methods

### Data and reference labels

The benchmark’s normal and pneumonia labels served as reference labels. The clean 224 × 224 MedMNIST+ archive [7] contained 4,708 training, 524 validation, and 624 test images. Eight exact pixel hashes were shared between training and validation. Removing the eight corresponding validation records left 516 validation images and no remaining exact overlap across partitions. After correction, the training split contained 1,214 normal and 3,494 pneumonia positions, the validation split 135 and 381, and the test split 234 and 390.

The official test cohort and its published order were retained. The archives matched the publishers’ MD5 checksums, and their locally recorded SHA-256 hashes established the byte identity used for subsequent verification. Three pairs of test images were byte-identical. Unique clean-to-corrupted positional matches were corroborated at 618 of 624 positions, so full-cohort clean-to-corrupted pairing was excluded from the inference procedure. The two strategies used the same verified label and position order within each test condition. The dataset provided no patient identifiers, acquisition metadata, or detailed clinical annotations that could establish patient-level independence or support clinical claims.

### Model training and checkpoint selection

The three matched pairs used seeds 42, 123, and 456. Each pair shared the same initial weights and sample order at corresponding epochs. The torchvision ResNet-18 used its default random initialization and a new two-output classification layer. All 11,177,538 parameters were trainable.

Conventional training used original images. The augmented strategy used original images with probability 0.50, Gaussian noise with probability 0.25, and Gaussian blur with probability 0.25. Corruption severity was drawn uniformly from levels 1–5. The training implementation used the original Gaussian methods from MedMNIST-C 0.1.0. Noise standard deviations ranged from 0.04 to 0.08 on the unit intensity scale, and the five blur kernels were 3, 5, 7, 9, and 11 pixels. Reduced contrast was excluded from all training.

Both strategies used AdamW, an initial learning rate of 0.001, weight decay of 0.0001, unweighted cross-entropy, batches of 32, and CUDA automatic mixed precision. ReduceLROnPlateau used a patience of four epochs, a factor of 0.5, and a minimum learning rate of 0.000001. The training limit was 100 epochs. Early stopping could begin at epoch 30, using 15 epochs of patience and an improvement tolerance of 0.0001. The selected checkpoint was the one with the strictly lowest loss on clean validation images.

### Frozen test evaluation

The evaluation used original images plus five severity levels each of Gaussian noise, Gaussian blur, and reduced contrast [8]. All checkpoints were tested under the same 16 conditions. These test corruptions came directly from the published arrays. Images were processed in batches of 32 and the final partial batch was retained. Pixels were scaled to [0, 1], standardized using training-split mean 0.5716588786607198 and population standard deviation 0.17703843274500217, and replicated across three channels. Evaluation used float32 CUDA inference with gradients disabled. The predicted class was the one with the larger softmax probability, with pneumonia treated as positive. Checkpoint file hashes were verified before and after evaluation.

Six models evaluated 624 test-image positions under 16 conditions, yielding 59,904 prediction records. Each record represents a model’s evaluation of one position under one condition. Positions recur across models and conditions, and the number of unique patients is unknown.

### Outcomes and uncertainty

Balanced accuracy gives equal weight to the two class recalls. Here it is the mean of sensitivity, the fraction of pneumonia positions correctly classified, and specificity, the fraction of normal positions correctly classified. AUROC measures how well the pneumonia score ranks the two classes across thresholds. The reported classification comparisons use the fixed decision rule. Differences between percentages are reported in percentage points (pp).

Confidence is the larger softmax probability. A high-confidence error is an incorrect decision with confidence of at least 0.90. The error frequency uses all predictions as the denominator. The conditional error rate uses only high-confidence predictions. Calibration was assessed with 15-bin occupancy-weighted expected calibration error (ECE), the binary Brier score, and negative log-likelihood (NLL), with the true-class probability clipped at 10⁻¹⁵ for NLL. Ordinary accuracy, precision, F1, confusion counts and the signed confidence–accuracy gap supplemented the primary outcomes.

Comparisons between strategies were calculated within matched seeds and summarized across the three pairs. Severity levels received equal weight within a corruption family. The encountered-corruption mean weighted Gaussian noise and blur equally. Reported seed standard deviations describe variation across the three runs or matched effects, as indicated. The 1,000-replicate bootstrap (seed 903) resampled benchmark positions conditional on each fixed checkpoint. It describes evaluation-sample variability. The matched seeds provide a separate view of variation across training runs. The analysis plan was committed after training and before definitive test inference.

## 3. Results

### Absolute classification and predictive reliability

All six runs stopped early. Together they completed 185 epochs and 870,980 image presentations. Of 27,380 scheduled optimizer steps, 27,373 executed and seven were skipped by automatic mixed precision. Selected clean-validation balanced accuracy ranged from 94.16% to 97.73%. Supplement Table S1 gives each selected and final epoch.

On original images, mean balanced accuracy was 83.66% with conventional training and 79.67% with augmentation. Conventional training also led at every tested severity (Figure 1). At blur severity five, the gap narrowed to 0.43 pp, with scores of 77.05% and 76.62% (Table 1).

![Figure 1. Absolute balanced accuracy by corruption family and severity. Panels A–C use the same vertical scale. Lines and markers show means over three matched seeds for each strategy. Shading denotes one sample standard deviation across seeds. Severity zero repeats the original-image result in each panel.](figures/manuscript/robustness.png)

**Table 1. Mean balanced accuracy by test condition.** The three family summaries average all five severities. The last row isolates the highest reduced-contrast severity.

| Test condition | Conventional (%) | Augmented (%) |
| --- | ---: | ---: |
| Original images | 83.66 | 79.67 |
| Gaussian noise, family mean | 82.87 | 79.25 |
| Gaussian blur, family mean | 79.77 | 78.09 |
| Reduced contrast, family mean | 70.79 | 67.95 |
| Reduced contrast, severity five | 53.35 | 52.99 |

Across corrupted conditions, the augmented strategy made more high-confidence errors and scored worse on all three aggregate calibration measures (Table 2). Its average confidence exceeded its accuracy by 15.59 pp, compared with 12.82 pp for conventional training. The higher error frequency therefore coincided with greater overconfidence. Supplement Tables S2 and S3 give the family-level results. Supplement Section S3 explains the uncertainty estimates.

**Table 2. Predictive reliability across corrupted conditions.** Each entry is a mean over the 15 conditions within a seed and then over the three seeds.

| Measure | Conventional | Augmented |
| --- | ---: | ---: |
| High-confidence errors, all predictions (%) | 11.36 | 13.69 |
| Expected calibration error (%) | 13.21 | 15.88 |
| Brier score | 0.145 | 0.166 |
| Negative log-likelihood | 0.945 | 1.144 |

### Discrimination under severe reduced contrast

Mean AUROC at the highest reduced-contrast severity rose from 0.8250 to 0.8790, with a gain in every matched pair. All six models achieved 100% sensitivity at this severity, and their specificity ranged from 0% to 16.67%. In the augmented seed-42 model, an AUROC of 0.9492 indicated strong ranking. The fixed decision rule classified 622 of 624 positions as pneumonia. Only two of 234 normal positions were correctly identified, yielding 50.43% balanced accuracy (Figure 2). The two panels show how the scores could retain ordering information while almost all fell on the pneumonia side of the fixed decision boundary.

![Figure 2. Discrimination and fixed decisions for the augmented seed-42 classifier on reduced-contrast severity five. Panel A shows the empirical receiver operating characteristic curve and marks the existing decision rule. The dotted diagonal indicates chance ranking. Panel B shows class counts at that decision rule for the same 624 positions.](figures/manuscript/ranking-and-decisions.png)

### Retrospective analyses

These analyses were specified after the definitive test results were known. First, the decline from each checkpoint’s own original-image balanced accuracy was calculated and then compared within each seed. Across the five severities, mean losses were smaller after augmentation for Gaussian noise (0.79 vs 0.43 pp), Gaussian blur (3.89 vs 1.58 pp), and reduced contrast (12.87 vs 11.72 pp). The largest mean paired advantage was 2.31 pp for blur, with a positive direction in all three seeds (Figure 3). Its relative reduction was 59.3% of the conventional mean blur loss. The lower augmented starting performance and near-single-class behavior under severe contrast affect the interpretation of these differences.

![Figure 3. Paired advantage in balanced-accuracy loss relative to each model’s original-image baseline. Each open symbol is one matched seed’s conventional loss minus augmented loss, averaged across five severities. Diamonds and bars show the mean and one sample standard deviation across seeds. Positive values indicate less loss after augmentation.](figures/manuscript/matched-degradation.png)

On original images, the conventional and augmented strategies had sensitivities of 99.23% and 99.66%, and specificities of 68.09% and 59.69%, respectively. Lower specificity accounted for the augmented strategy’s balanced-accuracy deficit. More false positives also contributed to the rise in high-confidence errors across corrupted conditions.

Two additional checks addressed how training images were transformed. Reconstructed training assignments showed comparable augmentation exposure for normal and pneumonia presentations, 49.62% and 49.82%, respectively. Direct tests matched the original MedMNIST-C algorithms under the approved grayscale implementation. In the sampled official test images, published noise residuals were about 67% as strong as the training transformation at equivalent labeled severities, corresponding to about 49% stronger effective training noise. Applying noise to RGB channels and then converting to grayscale reproduced the published magnitude. Supplement Table S4 describes the channel comparison and its limits.

## 4. Discussion

The strongest evidence that augmentation reduced degradation relative to its own starting point came from Gaussian blur. All three seed pairs showed a smaller loss, and the two strategies converged in absolute performance at blur severity five. The lower original-image performance of the augmented models limits interpretation of this result. Under reduced contrast, the near-single-class decisions further constrained the observed changes. Predicting one class yields 50% balanced accuracy when both classes are represented. Scores below 50% remain possible when the decisions are systematically wrong.

The severe-contrast results show why discrimination and fixed decisions both matter. The augmented models ranked positions better at the highest severity, yet their predictions rarely identified normal images. More high-confidence false positives and worse aggregate calibration show that probability scores could remain large even as classification deteriorated. These findings concern the Gaussian-only intervention on PneumoniaMNIST. Di Salvo et al. [4] studied more datasets and a broader range of corruptions.

The reconstructed exposures weaken the explanation that one class received a materially larger proportion of transformed examples. Pneumonia still accounted for nearly three quarters of training examples under an unweighted loss. Class composition, the 50% augmentation frequency, and the stronger effective noise are plausible contributors to the observed decisions. The RGB replay explained the noise attenuation in the published images. Its effect on the trained classifiers remains unresolved.

Selected clean-validation balanced accuracy averaged 96.41% with conventional training and 97.03% with augmentation. Performance fell to 83.66% and 79.67% on original test images. The clean-validation loss and peak validation balanced accuracy selected different epochs in four runs. The split-to-split differences warrant attention to checkpoint selection and variation between cohorts. The available data cannot distinguish those explanations from overfitting, reliance on dataset-specific cues, or differences in acquisition. Alternate checkpoints were outside the evaluation.

## 5. Limitations

The study used a single public pediatric radiograph benchmark, one model architecture, three matched seeds, one augmentation recipe, and one withheld degradation family. The same benchmark informed earlier exploration. Artificial degradation approximates a limited set of changes in image quality. Patient identity and acquisition variables were unavailable, so the results support comparisons within the benchmark. Bootstrap intervals quantify variability from resampling positions for a fixed model and do not account for patient clustering. The retrospective analyses were exploratory. A controlled comparison would be needed to isolate the effect of augmentation channel handling or determine whether the findings transfer to other cohorts.

## 6. Conclusion

Gaussian augmentation reduced the mean decline in balanced accuracy under degradation, especially blur, and improved score ranking at the strongest reduced contrast. Lower absolute balanced accuracy and worse calibration accompanied those benefits. Reporting both outcomes clarifies what the intervention changed and which properties remained weak under degradation.

## Reproducibility and availability

The experiment used native Windows, Python 3.13.15, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, NumPy 2.2.6, scikit-learn 1.7.2, and an NVIDIA RTX 3070. The benchmark inputs are identified by their published archive references [7, 8]. The source snapshot supplies the configuration, aggregate tables and figures, study provenance, and verification code. The prediction records used to independently recalculate the results are retained separately. The public aggregates support inspection of the reported outcomes. A fresh run of all six models remains a separate reproduction exercise.

## AI-assisted research and development

The author directed the project by developing and approving detailed experimental specifications, making methodological decisions, and overseeing systematic verification. OpenAI Codex and ChatGPT were integrated into the research and engineering workflows to assist with planning, implementation, testing, computational analysis, visualization, and manuscript preparation. The author retained responsibility for research direction and experimental oversight [10].

## Declarations

This study analyzed existing public benchmark releases. The reporting assessment applied relevant items from the CLAIM 2024 update [9].

## References

1. Hendrycks D, Dietterich T. Benchmarking neural network robustness to common corruptions and perturbations. ICLR, 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
2. Yang J et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). [DOI](https://doi.org/10.1038/s41597-022-01721-8)
3. Kermany DS et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell* 172, 1122–1131.e9 (2018). [DOI](https://doi.org/10.1016/j.cell.2018.02.010)
4. Di Salvo F, Doerrich S, Ledig C. MedMNIST-C: Comprehensive benchmark and improved classifier robustness by simulating realistic image corruptions. 2024. [arXiv:2406.17536v3](https://arxiv.org/abs/2406.17536v3)
5. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
6. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. ICML, PMLR 70, 1321–1330 (2017). [Proceedings](https://proceedings.mlr.press/v70/guo17a.html)
7. MedMNIST+ dataset archive, version 3.0. [Zenodo record 10519652](https://doi.org/10.5281/zenodo.10519652)
8. MedMNIST-C dataset archive, version 0.1.0. [Zenodo record 11471504](https://doi.org/10.5281/zenodo.11471504)
9. Tejani AS, Klontzas ME, Gatti AA et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiology: Artificial Intelligence* 6, e240300 (2024). [DOI](https://doi.org/10.1148/ryai.240300)
10. International Committee of Medical Journal Editors. Recommendations on use of AI by authors. [ICMJE guidance](https://www.icmje.org/recommendations/browse/artificial-intelligence/ai-use-by-authors.html)
