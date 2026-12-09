# Extend a supported experiment

Use this guide when changing the scientific inputs or adding support for another dataset or model. The [architecture guide](architecture.md) maps the current components and their responsibilities.

## Current scope

`configs/phase_i_plan.yaml` selects a subset of supported strategies and seeds, a base configuration,
and matched or descriptive comparison. The base YAML declares the supported data adapter,
preprocessing, model, profiles, and evaluation conditions. `--smoke` bounds the plan to seed 42 and
development-only work. The audited public adapter is PneumoniaMNIST at 224 × 224. The current
independent metrics verifier requires binary classification with positive class 1.

## Extension points

| Component | Where to extend and what to validate |
| --- | --- |
| Dataset | Implement `DatasetAdapter` in `src/bioai_rf/datasets/`. Supply immutable source identities, partitions, original indices, stable sample IDs, and a corruption contract. Register the adapter and validate the new scientific configuration before using it for an experiment. |
| Model | Extend `build_model` and configuration validation with declared input, output, and initialization semantics. Test identical initialization hashes for matched seeds, weight loading, and selected checkpoint compatibility. |
| Strategy | Extend the configuration, augmentation provider, and training signature. Preserve paired initialization and sample ordering when making a controlled comparison. Add outcome verification for the new strategy. |
| Conditions | Define supported categories and severities in the adapter and scientific configuration. Add integrity checks for counts and identities. Enable paired analysis only when correspondence has been established. |
| Analysis | Read the verified results. Define the data and comparison assumptions, and distinguish descriptive summaries from statistical inference. |

Use a synthetic fixture or an explicitly authorized bounded test before enabling a new component.
Create a separate experiment and version its protocol when the scientific inputs change. The historical Phase I verifier should continue to read the original records and protocol.
