# Reproduction and operational recovery

Use the commands below to create a fresh experiment. The public snapshot includes aggregate Phase I results, while historical numerical verification requires the original predictions and evaluation records. The [Phase I guide](../results/phase_i/reproduce.md) lists the required evidence.

## A. Execute the methodology in a new experiment

Install from the local source tree using the [Windows instructions](../README.md#install-on-windows).
The cached validation used the same pinned Windows wheels and package dependencies. The local wheel
contains Python code. Keep the source tree, or supply the example plan and base YAML separately, to
run the documented configuration. A Git checkout is optional for execution. The installed Python
sources are fingerprinted even when Git provenance is unavailable.

`data prepare` starts with `data/` absent or empty. In online mode it retrieves missing official
archives from Zenodo and downloads the pinned wheel from PyPI. In offline mode use the raw cache below.
Preparation checks the published MD5 values and the locally recorded SHA-256 hashes of both files. It rebuilds the approved correction and normalization, then writes the audit and preparation record in the workspace.

```powershell
$rf = '.\.venv\Scripts\python.exe'
& $rf -m bioai_rf doctor --require-cuda
& $rf -m bioai_rf data prepare --config configs\pneumonia.yaml --offline --cache 'D:\verified-pneumoniamnist-cache'
& $rf -m bioai_rf experiment create --plan configs\phase_i_plan.yaml --id local-smoke --smoke
& $rf -m bioai_rf experiment train --id local-smoke --execute --pause-after-one
& $rf -m bioai_rf experiment status --id local-smoke
& $rf -m bioai_rf experiment resume --id local-smoke --execute
& $rf -m bioai_rf experiment report --id local-smoke
```

The cache layout is `pneumoniamnist_224.npz`, `pneumoniamnist.zip`, and
`providers/medmnistc-0.1.0-py3-none-any.whl`. Replace the example cache path with a real directory.
Pass `--workspace <directory>` to data preparation and to each experiment command to work outside
the current directory. Supply an explicit `--config` or `--plan` if relative paths do not resolve
from the current directory. The public plan references the unchanged scientific YAML. Workspace
locations and device are resolved separately and recorded in the execution identity.

The commands below create a new six-run experiment and can authorize its training and evaluation. Earlier framework validation created the plan and left its full execution pending. The two-epoch development profile and a separate synthetic experiment tested the execution paths.

```powershell
& $rf -m bioai_rf experiment create --plan configs\phase_i_plan.yaml --id phase-i-new
& $rf -m bioai_rf experiment status --id phase-i-new --json
# Substantial GPU training, then a separate frozen test evaluation
& $rf -m bioai_rf experiment train --id phase-i-new --execute
& $rf -m bioai_rf experiment evaluate --id phase-i-new --authorize final-evaluation
& $rf -m bioai_rf experiment verify --id phase-i-new
& $rf -m bioai_rf experiment report --id phase-i-new
& $rf -m bioai_rf experiment export --id phase-i-new --destination phase-i-new-review.zip
```

### Interrupted or failed work

Press Ctrl+C once and wait for the process to finish persisting its last completed epoch. Inspect
`experiment status` and the affected run's `logs/train.log`. Use `experiment resume --id <id> --execute`
to continue from the registered checkpoint. Valid completed runs are verified and skipped.

If the run is marked failed and the cause is resolved, use
`experiment resume --id <id> --execute --retry <run-id>`. A failed run without a checkpoint is set
aside under that experiment's `recovery/` directory. Resume rejects a substituted checkpoint,
changed configuration, or unregistered checkpoint. Preserve the files and investigate the
discrepancy before recovery. A report rendering failure leaves the prior report and evaluation
evidence intact. Rerun `experiment report` after correcting the cause.

The experiment lock is `outputs/experiments/<id>/research_execution/launcher.lock`. After a hard
process failure, inspect its PID and check any per-run `.training.lock` or `.evaluation.lock` before
moving a confirmed stale lock aside. Verify that the processes are gone, retain a copy of the
lock with the diagnostic record, and resume. Locks serialize one experiment. Independent experiments
can still contend for the same GPU.

## Historical verification

The [Phase I guide](../results/phase_i/reproduce.md) distinguishes fresh execution, numerical verification with retained predictions, and optional checks of the original checkpoint hashes. A new experiment creates its own records and does not require the historical files.
