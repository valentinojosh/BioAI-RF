# BioAI-RF Technical Report

**Josh Valentino** · Independent research

## Executive summary

BioAI-RF connects the source data, experimental configuration, and model checkpoint to each reported result. The first study compared six classifiers under 16 benchmark conditions. The framework logged each prediction and checked the reported measurements from the saved probabilities. It also supports new experiments under the PneumoniaMNIST protocol.

An interrupted or mislabeled run can break the link between training and final evaluation. Separate execution stages and manifests that record file identity keep that link intact. Recovery uses a registered checkpoint, and reviewers can recalculate results without rerunning a model.

## Experiment architecture

![Figure 1. Experiment lifecycle. Preparation establishes the data identity before an experiment is registered. Training and final evaluation require separate authorization. The verification and reporting stages work from the stored evidence.](figures/publication-lifecycle.png)

The plan identifies the strategy and seed combinations. The scientific configuration records the model, optimizer, stopping rule, and evaluation conditions. A separate record captures resolved paths, device settings, and source identity. Version control records the approved configuration and its implementation. New experiments have their own directories, preserving the original evidence.

### Dataset identity and integrity

Data preparation verifies both published archives against their published MD5 checksums and the project’s locally recorded SHA-256 hashes. It checks the structure of the arrays, records the order and identity of the image positions, and audits for exact overlap across splits. In Phase I this found eight images shared between training and validation. Removing their validation entries yielded a development split suitable for the approved comparison. Keeping the original positions in the correction manifest makes that change inspectable and reproducible.

Exact-pixel comparison addresses a specific kind of data leakage. Patient identifiers were unavailable, so the audit could establish image-level corrections only. Official test positions and test conditions were retained. Normalization uses only the training split, keeping test information out of model preparation.

### Matched training and augmentation

The experiment pairs strategies by random seed to align the initial weights and the order of examples. A separate random stream determines which training images are transformed. This separation lets the augmentation strategy vary while the comparison retains matched starting conditions. The training configuration uses randomly initialized ResNet-18 and a binary classifier. The project checked the unchanged Gaussian transformation bodies from a hash-verified MedMNIST-C wheel. Selective loading avoids importing unrelated dependencies and kept the original transformation algorithms available in the verified Windows environment.

The image audit confirmed the expected training behavior on grayscale inputs. The published RGB-to-grayscale path produced weaker noise at the same nominal severity. The [retrospective report](../results/phase_i/diagnostics/report.md) explains how the source code and the measurements established that difference.

### Checkpoint registration and recovery

Each completed epoch updates its files by atomic replacement. The latest checkpoint includes the model, optimizer, learning-rate scheduler, mixed-precision scaler, random states, and history. Restoring this state preserves the point from which the next epoch begins. Recovery verifies the run’s registered identity, configuration, and checkpoint hash before loading it. A checkpoint left on disk by a hard process failure before registration requires investigation before it can be used. This protects the study from an apparently valid restart with the wrong weights or optimizer state.

An experiment lock prevents competing changes to its manifest. Training also takes a run lock and a workspace GPU lock. These controls allow one run to advance at a time within the workspace. Separate workspaces may still contend for the same GPU. A validated, completed run is skipped on resume, so interruption does not force completed work to be repeated.

### Frozen evaluation and numerical verification

Final evaluation reads the selected checkpoint from the verified completion record. The checkpoint was selected by clean-validation loss and is locked to its run identity. The evaluator records the expected conditions, output row count, labels, batch coverage, and checkpoint hash so an incomplete evaluation or switched model can be detected. Evaluation and report directories are assembled before publication by rename. A failed write therefore does not replace the last verified result with a partial one.

Independent checks recalculate metrics, comparisons, and bootstrap intervals from the saved probabilities. This addresses a different failure mode from rerunning a model. It tests that the reported numbers follow from the recorded decisions and confidence scores. The historical checks reproduced all 96 model-condition results, eight comparison tables, and 384 position-bootstrap intervals. The framework can verify that portion of the evidence without access to medical image arrays or checkpoint binaries.

## Validation and resource use

Table 1 distinguishes checks of the software lifecycle from checks of the original results.

**Table 1. Engineering validation and coverage.**

| Exercise | What was verified | Recorded result |
| --- | --- | --- |
| Clean Windows installation | Package installation and data preparation from verified local caches | 34 dependency wheels and the local package wheel |
| Native GPU recovery | A bounded pair could pause, resume, and finish without mixing run state | Two epochs per strategy on 64 training and 64 validation images |
| Synthetic lifecycle | Training, registration, evaluation, verification, reporting, and failure handling worked together | Two strategies, two conditions, 32 predictions |
| Historical regression | Scientific measurements could be recalculated from preserved evidence | 59,904 predictions and 384 bootstrap intervals |
| Automated software checks | Earlier framework and diagnostics tests passed before this editorial review | 58 tests in the preceding full suite |

The clean installation, preparation, and reporting exercise took 217.2 seconds on the recorded native Windows system. In that exercise, GPU training attempts totaled 12.6 seconds, and the corresponding CLI calls took 26.7 seconds including startup and verification. These bounded runs tested installation and recovery. In the original study, active launcher time was approximately 856 seconds and the completed frozen evaluation took 114.4 seconds. These measurements describe the observed configuration, which used Python 3.13.15, PyTorch 2.8.0+cu128, and an NVIDIA RTX 3070.

The cache-backed installation, bounded exercises, and numerical verification support distinct reproducibility claims. A full independent six-model training run and uncached online installation remain outside the verified scope.

## Engineering scope

The author developed and approved detailed execution specifications, set criteria for advancing between stages, and ran the definitive training. The workflow used structured prompts with OpenAI Codex and ChatGPT to support planning, implementation, testing, analysis, visualization, and documentation. The author retained responsibility for methods and experimental oversight.

The framework supports the documented binary PneumoniaMNIST and ResNet-18 protocol on Windows. A new dataset or model would need its own source checks, scientific configuration, and compatibility tests. The [architecture guide](architecture.md) maps the current modules, and the [reproduction guide](reproduction.md) gives the commands and recovery procedure.
