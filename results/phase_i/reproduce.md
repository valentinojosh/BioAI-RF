# Read, verify, and reproduce Phase I

## Inspect the public results

The source snapshot contains the [between-seed summaries](between_seed_summary.csv), [image-bootstrap intervals](bootstrap_intervals.csv), [aggregate study provenance](study_provenance.json), figures, and verification code. The [scientific supplement](supplement.md) explains the tables and uncertainty measures.

The public tables support comparisons at the reported condition, seed, and strategy levels. Verifying the original metrics and resampling intervals from scratch requires the original individual prediction CSVs and evaluation records, which are retained privately.

## Check retained numerical evidence

With access to the historical evidence and the project dependencies, run these commands from its root. Make the accompanying source importable if it has not been installed.

~~~powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m bioai_rf.phase_i verify-review
python scripts/verify_historical.py
python scripts/verify_retrospective.py
~~~

These commands read the original predictions, calibration records, and diagnostic tables. They do not load medical images or run a trained model. Add --check-checkpoints to the historical script only when the original model binaries are available locally. The [retrospective reproduction guide](../../docs/retrospective-reproduction.md) covers the image-analysis inputs and rebuilding the PDFs.

## Repeat the methodology with fresh training

Use the [fresh-install and execution guide](../../docs/reproduction.md) and the [Phase I plan](../../configs/phase_i_plan.yaml). The new plan starts each model at epoch one. The two original seed-42 models continued from verified ten-epoch preliminary checkpoints. New runs use the same scientific settings and create their own records. Independently trained weights and metrics may differ. The verified execution scope covers installation and bounded workflows.
