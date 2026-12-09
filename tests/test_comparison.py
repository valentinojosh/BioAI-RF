from pathlib import Path

import pytest

from bioai_rf.artifacts import file_hashes, write_csv, write_json
from bioai_rf.comparison import MEASURES, compare_research
from bioai_rf.config import SEEDS, STRATEGIES, load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pneumonia.yaml"


def test_matched_seed_comparison_requires_six_compatible_runs(tmp_path):
    from dataclasses import replace

    config = replace(load_config(CONFIG), output=str(tmp_path))
    directories = []
    conditions = [
        ("clean", 0),
        *(
            (name, level)
            for name in config.dataset.corruptions
            for level in config.dataset.severities
        ),
    ]
    for strategy in STRATEGIES:
        for seed in SEEDS:
            run = tmp_path / "research" / f"{strategy}-{seed}"
            directories.append(run)
            checkpoint = run / "checkpoints" / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(run.name)
            score = 0.6 + seed / 10_000 + (0.1 if strategy == "corruption_augmented" else 0)
            summary = {
                "strategy": strategy,
                "seed": seed,
                "protocol": config.protocol,
                "run_id": run.name,
                "checkpoint_sha256": file_hashes(checkpoint)["sha256"],
                "conditions": 16,
                "prediction_count": 9984,
                "correction_manifest_sha256": config.dataset.manifest_sha256,
                "initial_model_sha256": str(seed),
                "test_protocol": {},
                "normalization": {},
                "test_archives_sha256": ["clean", "corrupted"],
                "training_signature": {"strategy": strategy, "training": {"seed": seed}},
                "details": [
                    {"corruption": name, "severity": severity, "confusion_matrix": [[1, 0], [0, 1]]}
                    for name, severity in conditions
                ],
            }
            write_json(run / "freeze.json", summary)
            write_json(run / "evaluation" / "summary.json", summary)
            write_csv(
                run / "evaluation" / "metrics.csv",
                [
                    {"corruption": name, "severity": severity, **dict.fromkeys(MEASURES, score)}
                    for name, severity in conditions
                ],
            )
    with pytest.raises(ValueError, match="six distinct"):
        compare_research(config, directories[:-1])
    exported = compare_research(config, directories)
    assert "withheld_during_training" in (exported / "between_seed_summary.csv").read_text()
    assert (exported / "matched_strategy_differences.csv").read_text().count("\n") == 1 + len(
        MEASURES
    ) * 16 * 3
    (directories[0] / "checkpoints" / "best.pt").write_text("updated")
    with pytest.raises(ValueError, match="Incompatible"):
        compare_research(config, directories)
