# Phase I definitive analysis plan

This plan was finalized after the six models in experiment `rf-c4968a007d` finished training
and before their definitive test inference. It is a local record of the reporting decisions.
The approved [protocol](protocol.md) fixes all training and test settings.

## Cohort and inference

Use the six manifest-bound, validation-loss-selected checkpoints. Evaluate each on all 624 published
test positions in the clean condition and the five severities of Gaussian noise, Gaussian blur,
and reduced contrast. Reduced contrast was withheld from both training strategies. Use batch 32,
the approved training-derived normalization, float32 CUDA inference, softmax, and argmax. Verify
both checkpoint hashes for each run before and after inference. The workload is 96 model–condition
evaluations and 59,904 predictions from repeated use of the same cohort.

Separately evaluate one randomly initialized model per matched seed on the 516 corrected clean
validation images. Verify the initial identity and state immutability, compare with the first
training epochs, and report the majority-pneumonia baseline. This diagnostic uses validation only.

## Outcomes and comparisons

1. **Encountered robustness.** Prioritize balanced accuracy under Gaussian noise and blur. Use AUROC
   to distinguish discrimination from argmax decisions, and report both absolute results and the
   change from each model's clean condition.
2. **Withheld corruption.** Apply the same comparison to reduced contrast and show all severities.
3. **Predictive reliability.** Prioritize high-confidence error frequency, ECE, NLL, Brier score,
   and signed confidence–accuracy gap. Show mean confidence, correct and incorrect confidence,
   high-confidence coverage, and the conditional error rate among high-confidence predictions.
4. **Clean trade-off.** Compare the clean-test condition and describe its relation to clean validation.
5. **Consistency.** Report effects within seeds 42, 123, and 456, with means, sample SDs, and valid
   seed counts. Show favorable, unfavorable, and mixed effects.

For every condition and metric use augmented minus clean for the strategy effect. Use corrupted
minus original clean for changes relative to a model's own clean baseline. Treat signed gap as
directional. Higher balanced accuracy and AUROC are favorable. Lower error frequency, ECE, Brier,
and NLL are favorable. High-confidence error frequency uses all rows as the denominator, whereas
the conditional error rate uses only rows with confidence of at least 0.90.

Summarize each corruption family with equal weight per severity. Combine Gaussian noise and blur
with equal family weights and give all 15 corrupted conditions equal weight for the combined summary.
Calculate within-seed summaries first. For a category metric requiring an undefined severity value,
report that seed's category result as undefined and preserve its condition-level observations. Report
severity five separately and assess class concentration using actual prediction and confusion counts.

## Verification and uncertainty

Verify row identity and probability sums within an absolute `1e-6` tolerance. Independently
recalculate condition and aggregate metrics from exported probabilities. Preserve undefined values.
Use the approved 15 equal-width ECE bins, true-class clipping at `1e-15` for NLL, and 1,000 image
bootstrap replicates at seed 903. Each bootstrap interval is conditional on one checkpoint and the
benchmark cohort. Sample SD across the three matched seeds describes training variation.

Retain all 624 positions and official test duplicates. The correspondence audit corroborated unique
clean-to-corrupted matches for 618 positions. Use descriptive condition differences and leave the
full-cohort paired image inference guard in force. Verify identical condition-specific sample order
and labels across models. This exploratory benchmark has three trained seed pairs, one dataset,
one architecture, and one withheld corruption family. Patient independence remains unverified.
The earlier pretrained experiment examined this benchmark and contributes historical context only.
