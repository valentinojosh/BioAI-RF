# BioAI Reliability Framework

BioAI-RF is an independent biomedical imaging study and an experiment framework. The study asked how image degradation affects a classifier’s decisions, how well it ranks the two classes, and how much trust to place in its predictions. The software prepares and audits datasets, resumes interrupted GPU training, and verifies the reported results from saved probabilities.

## What the study found

Six ResNet-18 classifiers evaluated the same 624 test-image positions under 16 conditions. The resulting 59,904 records include repeated evaluations of those positions. Training with Gaussian noise and blur reduced the decline from each model’s performance on original images. Under blur, balanced accuracy, the average of normal and pneumonia recall, fell by 3.89 percentage points with conventional training and 1.58 points with augmentation. A percentage-point difference compares two percentages directly.

Conventional training achieved higher absolute mean balanced accuracy on original images and across all three corruption families. Reduced contrast was excluded from training to test performance on unfamiliar degradation. At its strongest level, augmentation improved the ranking of pneumonia scores in all three matched pairs, while the fixed decision rule rarely identified normal images correctly. Across degraded conditions, high-confidence errors increased from 11.36% to 13.69%. The findings apply to one benchmark and architecture, and patient-level independence is unknown.

![Mean balanced accuracy across the three test corruption families](results/phase_i/figures/manuscript/robustness.png)

## Read the study or use the framework

| Document | What it provides |
| --- | --- |
| [Research summary](results/phase_i/summary.md) | Overview of the study and principal findings |
| [Academic manuscript](results/phase_i/manuscript.pdf) | The study design, evidence, and limitations |
| [Scientific supplement](results/phase_i/supplement.pdf) | Detailed calibration results, supporting figures, and a guide to preserved evidence |
| [Technical report](docs/technical-report.pdf) | The architecture, validation, and recovery design |
| [Reproduction guide](docs/reproduction.md) | Fresh experiments, recovery, and evidence requirements |

## Install on Windows

An extracted release snapshot comes with a file manifest. To check its contents before installation, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Verify-Release.ps1` from the extracted root.

Use native Windows, CPython 3.13, PowerShell, and a CUDA-capable NVIDIA GPU with a driver compatible
with CUDA 12.8. The validated GPU is an RTX 3070. A CPU path supports bounded synthetic tests.
Open PowerShell at the root of the local source tree. Using the interpreter directly avoids a
virtual environment activation script or PowerShell policy change.

```powershell
py -3.13 -m venv .venv
$rf = '.\.venv\Scripts\python.exe'
& $rf -m pip --isolated install --no-deps --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
& $rf -m pip --isolated install --index-url https://pypi.org/simple -r requirements\windows-py313.txt
& $rf -m pip install --no-build-isolation --no-deps .
& $rf -m pip check
& $rf -m bioai_rf doctor --require-cuda
```

The source tree provides example configurations, and the installed wheel supplies the command-line tool. Follow the [reproduction guide](docs/reproduction.md) to use a verified offline cache.

## Prepare the dataset and run a smoke experiment

`data prepare` obtains the official archives and provider wheel when missing, verifies their hashes,
regenerates the approved correction, and records normalization and partition evidence. For a local
cache, pass `--cache <directory> --offline`. The cache can supply the two raw archives and the official
wheel under `providers/`. Preparation generates its own correction and audit records.

```powershell
& $rf -m bioai_rf data prepare --config configs\pneumonia.yaml
& $rf -m bioai_rf experiment create --plan configs\phase_i_plan.yaml --id smoke-demo --smoke
& $rf -m bioai_rf experiment train --id smoke-demo --execute --pause-after-one
& $rf -m bioai_rf experiment status --id smoke-demo
& $rf -m bioai_rf experiment resume --id smoke-demo --execute
& $rf -m bioai_rf experiment verify --id smoke-demo
& $rf -m bioai_rf experiment report --id smoke-demo
```

The smoke profile uses corrected development data, 64 training and 64 validation images per
strategy, and at most two epochs per strategy. Reports stay within `outputs/experiments/<id>/`.

## Create and run a research experiment

Creation verifies the inputs and writes a plan. The default plan starts six fresh runs with two
strategies at seeds 42, 123, and 456. The next two commands authorize substantial training and
test computation, respectively.

```powershell
& $rf -m bioai_rf experiment create --plan configs\phase_i_plan.yaml --id phase-i-reproduction
& $rf -m bioai_rf experiment train --id phase-i-reproduction --execute
& $rf -m bioai_rf experiment evaluate --id phase-i-reproduction --authorize final-evaluation
& $rf -m bioai_rf experiment verify --id phase-i-reproduction
& $rf -m bioai_rf experiment report --id phase-i-reproduction
& $rf -m bioai_rf experiment export --id phase-i-reproduction --destination experiment-review.zip
```

For interrupted work, inspect `experiment status` and use `experiment resume --id <id> --execute`.
If a run is marked failed, investigate its logs and add `--retry <run-id>` after resolving the cause.
The [recovery guide](docs/reproduction.md#interrupted-or-failed-work) explains how to inspect and handle interrupted runs. Independently trained weights and metrics may vary.

## Verify historical results

The public snapshot supplies aggregate results, figures, provenance, and the verification code. Recalculating the original metrics and bootstrap intervals requires the retained individual predictions and evaluation records. The [Phase I verification guide](results/phase_i/reproduce.md) lists the inputs for each check.

## Repository guide

| Location | Content |
| --- | --- |
| `src/bioai_rf/` | Research services, experiment lifecycle, and historical verification |
| `configs/` | Scientific configuration and experiment matrix |
| `tests/` | Unit tests and isolated lifecycle fixtures |
| `docs/` | Protocol, [architecture](docs/architecture.md), [technical report](docs/technical-report.md), and [extension guide](docs/extensions.md) |
| `results/phase_i/` | Manuscript, verified aggregate tables, provenance, and figures |

Development incorporated structured prompt engineering and AI-assisted workflows to support implementation, testing, analysis, and documentation. The manuscript describes the tools and the author’s role in the study.

## License and citation

The project software uses the [MIT license](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) record the separate dataset and software terms. Use the [citation record](CITATION.cff) when citing the framework.
