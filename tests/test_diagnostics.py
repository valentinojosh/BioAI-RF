import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bioai_rf.diagnostics import numerical_warnings
from bioai_rf.training import epoch_pass


def test_update_count_uses_optimizer_dispatch():
    class SkipFirstScaler:
        def __init__(self):
            self.calls = 0
            self.factor = 16.0

        def is_enabled(self):
            return True

        def get_scale(self):
            return self.factor

        def scale(self, loss):
            return loss

        def step(self, optimizer):
            self.calls += 1
            if self.calls > 1:
                optimizer.step()
            else:
                self.factor /= 2

        def update(self):
            pass

    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    images = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    batches = DataLoader(TensorDataset(images, torch.tensor([0, 1, 1, 0])), batch_size=2)
    result = epoch_pass(
        model,
        batches,
        nn.Identity(),
        torch.device("cpu"),
        nn.CrossEntropyLoss(),
        optimizer=optimizer,
        scaler=SkipFirstScaler(),
    )
    assert result["batches"] == result["scheduled_batches"] == 2
    assert result["successful_optimizer_updates"] == 1
    assert result["amp_scale_start"] == 16 and result["amp_scale_end"] == 8
    assert {int(v["step"]) for v in optimizer.state.values()} == {1}
    warnings = numerical_warnings(2, 1, {"head": 0.01, "early": 0.0})
    assert warnings["amp_skipped_batches"] == 1
    assert warnings["excessive_skipping"]
    assert warnings["unchanged_parameter_regions"] == "early"
    assert not numerical_warnings(20, 19, {"head": 0.1})["excessive_skipping"]
    with pytest.raises(ValueError, match="inconsistent"):
        numerical_warnings(2, 3, {})
