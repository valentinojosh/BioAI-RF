# CLAIM 2024 applicability assessment

This assessment maps the reporting in the [Phase I manuscript](../results/phase_i/report.md) to the [CLAIM 2024 update](https://doi.org/10.1148/ryai.240300). The study analyzes previously released benchmark data. The table paraphrases the item topics and identifies where the benchmark limits reporting. The assessment addresses scientific reporting for the benchmark study.

| Item | Topic | Assessment and evidence |
| ---: | --- | --- |
| 1 | Identification as AI research | Reported in the title and abstract. |
| 2 | Abstract coverage | Reported with objective, methods, results, and conclusions. |
| 3 | Scientific context | Discussed in the Introduction alongside the benchmark literature. |
| 4 | Aims and expectations | Reported in Introduction and the pre-inference analysis plan. |
| 5 | Study timing and design | Retrospective public benchmark analysis in Methods. |
| 6 | Goal and intended application | Controlled robustness and reliability comparison in Methods. |
| 7 | Data provenance | Public release identifiers, source study, and checked archive digests. |
| 8 | Inclusion and exclusions | Published partitions and eight validation removals described. Patient-level eligibility details are unavailable. |
| 9 | Image processing | Scaling, training-derived moments, three-channel replication, and corruption origins described. |
| 10 | Data subsets | Corrected development partitions and complete official test cohort described. |
| 11 | De-identification procedure | Unavailable for direct audit from the benchmark arrays. Original collection and release cited. |
| 12 | Missing data | Full archive positions and observed labels retained. Clinical covariates were unavailable. |
| 13 | Acquisition settings | Unavailable at image level in the benchmark arrays. |
| 14 | Reference-standard procedure | Partial. Released image labels define the reference. Original adjudication cannot be reconstructed from the arrays. |
| 15 | Choice and limitations of reference | Published labels support a reproducible benchmark comparison. Their patient-level validity cannot be independently adjudicated here. |
| 16 | Label provenance and annotators | Partial. Source data and reference article cited. Rater-level records and training details are unavailable. |
| 17 | Annotation of test data | Partial. Original benchmark labels used. No separate annotation was undertaken. |
| 18 | Annotation repeatability | Unavailable. Repeated labels and rater-level records are absent from the releases used. |
| 19 | Allocation to partitions | Published splits, exact validation exclusions, and class counts documented. |
| 20 | Independence across partitions | Exact pixel overlap audited. Patient-level independence remains unverified. |
| 21 | Test set size | All 624 published positions retained. The benchmark size set the sample size. |
| 22 | Model specification | ResNet-18, tensor preprocessing, two-logit head, and implementation cited. |
| 23 | Software and hardware | Exact dependency lock, CUDA builds, operating system, and GPU recorded. |
| 24 | Model initialization | Matched torchvision random initialization, new linear head, and verified seed hashes. |
| 25 | Optimization and training | Recipe, optimizer, loss, learning-rate policy, augmentation, and stopping rules reported. |
| 26 | Final checkpoint selection | Strict minimum clean-validation loss per model. Tables identify selected epochs. |
| 27 | Ensemble construction | Inapplicable. Checkpoints evaluated individually. |
| 28 | Performance outcomes | Classification, ranking, calibration, confidence, and error denominators defined. Comparisons with prior work are contextual. |
| 29 | Uncertainty and inference | The bootstrap resamples positions conditional on one checkpoint. Sample standard deviations separately summarize variation across seeds. The analysis was descriptive. |
| 30 | Robustness evaluation | Graded noise, blur, withheld contrast, and matched-seed differences reported. |
| 31 | Explainability methods | Inapplicable to the selected benchmark analysis. No attribution method was evaluated. |
| 32 | Internal testing | Official held-out partition and clean-validation to test differences reported. |
| 33 | External testing | None conducted. Single-benchmark scope stated. |
| 34 | Trial registration | Inapplicable. Secondary analysis of existing benchmark releases. |
| 35 | Included and excluded counts | Image-position counts and eight validation exclusions reported. Unique patient counts were unavailable. |
| 36 | Cohort characteristics | Partial. Class counts available. Demographic and clinical subgroup details were unavailable. |
| 37 | Performance estimates | Per-condition, per-seed, and aggregate estimates supplied. Clinical subgroup reporting was unavailable. |
| 38 | Precision and imbalance | Image bootstrap, between-seed SD, balanced accuracy, AUROC, and calibration shown. |
| 39 | Error and failure analysis | The manuscript shows confusion counts and near-single-class decisions under severe contrast. Individual clinical image adjudication was outside scope. |
| 40 | Limitations | Single dataset, architecture, small cohort, duplicates, prior benchmark exploration, and uncertainty discussed. |
| 41 | Implications and use | Benchmark interpretation and clinical-validation boundary stated. |
| 42 | Accessible protocol | Protocol, configuration, and pre-inference analysis plan included. |
| 43 | Artifact availability | The source snapshot supplies aggregate tables and provenance. Individual predictions and model binaries are retained privately. The original sources distribute the image archives. |
| 44 | Funding and support | Outside this technical reporting assessment. |

Use this assessment to locate study details and the reporting limits of the benchmark.
