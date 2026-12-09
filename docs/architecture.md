# Architecture and operation

This guide maps the implementation for readers maintaining the software. The [technical report](technical-report.md) explains the engineering decisions and validation results.

## Public experiment lifecycle

`experiment_inputs.py` prepares an isolated workspace and resolves the experiment plan against
the base scientific configuration. `experiments.py` owns the versioned manifest, planned run IDs,
checkpoint registration, sequential execution, and recovery. `experiment_results.py` authenticates
frozen checkpoints, reconciles evaluation evidence, and creates comparison reports and portable
archives. The workflow validates paths before writing within `outputs/experiments/<id>/`. The public lifecycle
shares the training and inference engines with Phase I. Exact historical constants and records
remain with the historical launcher, verifier, and reports.

## Data and provenance

`datasets/acquisition.py` handles downloads from Zenodo. It compares the published MD5 and records the verified file’s SHA-256 identity.
`PneumoniaAdapter` verifies archive structure and keeps the published splits available for audit.
`datasets/correction.py` hashes original pixels, records duplicate groups and label conflicts,
screens cross-partition similarity, and writes the approved corrected manifest.
`CorrectedPneumoniaAdapter` checks the configured manifest SHA-256 and clean archive hash, slices
development data by original indices, and verifies that the active splits have zero exact overlap.
The test adapter preserves published test order.

## Model and augmentation

`models.py` constructs `resnet18(weights=None)` under a scoped CPU seed and replaces the linear
head. The state hash covers tensor names, dtypes, shapes, parameters and buffers. The preprocessor
uses manifest-derived scalar moments and three replicated channels. Legacy pretrained weights
belong to the archived run and are absent from active model construction.

`augmentation.py` checks the approved SHA-256 digest for the published MedMNIST-C PyPI wheel. It binds the two
unchanged upstream `apply` methods and reads severity parameters and the benchmark index range
from the distribution. This avoids importing unrelated routines and their native dependencies.
The binding supplies a private seeded NumPy RNG and restricts category and severity explicitly.
Only the CPU training batch is eligible for augmentation. Runtime diagnostics record category
and severity counts, proportions, elapsed augmentation time, and errors. The clean strategy
tracks presentations without opening the provider wheel.

## Training lifecycle and stage boundaries

The CLI resolves one shared YAML with strategy and seed overrides. Explicit profile selection
routes to `outputs/robustness_v2/smoke`, `preliminary`, or `research`. Smoke is bounded to two
epochs and seed 42. Preliminary and definitive training require distinct authorization options.
The evaluation command requires separate authorization and a frozen checkpoint in the active
research namespace. Legacy and smoke artifacts cannot enter research resumption or final evaluation.

`runtime.py` controls sample order independently from augmentation, seeds worker processes,
and checks CUDA. `training.py` selects the lowest clean validation loss and instruments optimizer
updates, synchronized batch timings, model setup, data preparation, memory, and layer changes.
The checkpoint manager preserves the optimizer, scheduler, scaler, RNG states, epoch history,
configuration and manifest signatures. Augmentation streams derive from seed and epoch, so
restarting an incomplete epoch repeats its draws. A compatible preliminary-to-research
continuation keeps its run ID and creates a separate research directory. Best and latest
checkpoints use atomic replacement. The most recent completed epoch remains the recovery point.

## Historical Phase I orchestration

The original launcher authenticated the preliminary seed-42 runs before continuing them. It recorded the implementation identity, approved inputs, and checkpoint history for the six definitive runs. One process ran at a time. A terminal interruption stopped the queue, and a later run checked its recorded state before resuming.

The generalized experiment commands manage new workspaces through their own manifests and checkpoints. The [Phase I verification guide](../results/phase_i/reproduce.md) explains how retained historical records can be checked separately.

## Training diagnostics

AMP scales gradients to reduce numerical underflow. PyTorch may skip a step following a detected
overflow and lower the scale. A post-step optimizer hook counts executed AdamW steps, so a call to
`GradScaler.step` alone never counts as an update. The per-epoch history records batch and update
counts, start and end scale, skips, losses, output finiteness, and maximum absolute parameter
changes in the head, early convolution, and intermediate residual block. A skip fraction over 5%
warns. Consecutive excessive skipping, consecutive unexplained stagnant regions, zero completed
updates, or non-finite tensors stop the run before committing the affected epoch.

Clean-validation diagnostics include sensitivity, specificity, precision, F1, class prediction
counts, and confusion counts in addition to loss, accuracy, balanced accuracy, and AUROC.
Balanced accuracy averages the two class recalls, so an all-pneumonia classifier achieves 50%
balanced accuracy with 73.84% ordinary accuracy on the corrected validation split. Use both class
counts and the complete curves to identify collapse or divergence between training and validation.

CUDA events measure each training batch's stream span without synchronizing each step. Wall timing
covers loading, augmentation, validation, and checkpoint I/O as separately identified in the training reports.
CPU augmentation overlaps earlier GPU work and is included in training wall time. NVIDIA
utilization and temperature are sampled once per epoch. The preliminary checkpoint verifier
checks finite persisted tensors, clean-validation selection, the initial state identity,
optimizer step counts, and compatibility with the definitive-stage signature.

## Evaluation and comparison

`evaluation.py` checks freeze and checkpoint identities, approved normalization and manifest,
and expected initial state before running inference over the official clean and corrupted
test conditions. Outputs carry strategy, seed and checkpoint identity. `metrics.py` defines the
classification, calibration and robustness calculations. `reporting.py` uses the recorded run
identity and generates smoke or research plots from explicitly selected artifacts.
`comparison.py` accepts six explicit authenticated research runs, verifies per-seed matched
initial states and common protocol, and writes matched differences and between-seed summaries.

`phase_i.py` binds definitive evaluation to the verified training experiment and invokes the
normal authorized evaluator for each exact checkpoint. Files appear at `evaluation/` after atomic
publication. Provenance includes condition-local positions, maximum confidence, and full probability
precision. `final_verification.py` independently derives metrics using binary counts, rank-based AUROC,
and occupancy-weighted calibration. `phase_i_analysis.py` compares verified output within seeds and
reconciles its group means, SDs, and clean-relative changes with the independent condition scores.
The offline review mode reads exported probabilities and provenance to reproduce the numerical results without loading image arrays.

| Location | Content |
| --- | --- |
| `data/` | Official archives, corrected manifest, and the official augmentation wheel |
| `outputs/legacy/pretrained_baseline/` | Prior pretrained runs, cached weights, evaluation outputs and archival manifest |
| `outputs/robustness_v2/verification/` | Dataset and augmentation audit, loader checks and smoke comparison |
| `outputs/robustness_v2/research_preparation/` | Dry-run plan, preflight and preparation validation |
| `outputs/robustness_v2/research_execution/` | Persistent launcher state, logs, completion verification and figures |
| `outputs/robustness_v2/{smoke,preliminary,research}/` | Separate training directories, states, provenance, logs and timing |
| `results/` | Review instructions for deliberately curated artifacts |

New datasets would implement the existing adapter contract and supply modality, class map,
split rules, verification, and corruptions. Additional datasets remain outside this revision.
