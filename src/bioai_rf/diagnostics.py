"""Training observability without batch-by-batch CUDA synchronization."""

from contextlib import nullcontext
from time import perf_counter

import torch

SKIP_WARNING_FRACTION = 0.05


class OptimizerUpdates:
    """Count actual optimizer calls after GradScaler decides whether to skip them."""

    def __init__(self) -> None:
        self.completed = 0

    def hook(self, _optimizer, _args, _kwargs) -> None:
        self.completed += 1

    def track(self, optimizer):
        return (
            optimizer.register_step_post_hook(self.hook) if optimizer is not None else nullcontext()
        )


class BatchTiming:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.cpu_seconds = 0.0

    def start(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return perf_counter()

    def end(self, start) -> None:
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append((start, event))
        else:
            self.cpu_seconds += perf_counter() - start

    def seconds(self) -> float:
        # The caller has already consolidated the recorded batch outputs on the host.
        return self.cpu_seconds + sum(start.elapsed_time(end) for start, end in self.events) / 1000


def numerical_warnings(processed: int, updates: int, changes: dict[str, float]) -> dict:
    skipped = processed - updates
    if processed <= 0 or not 0 <= skipped <= processed:
        raise ValueError("Optimizer update count is inconsistent with processed batches")
    ratio = skipped / processed
    unchanged = [name for name, value in changes.items() if value == 0]
    return {
        "successful_optimizer_updates": updates,
        "amp_skipped_batches": skipped,
        "skipped_update_fraction": ratio,
        "excessive_skipping": ratio > SKIP_WARNING_FRACTION,
        "unchanged_parameter_regions": ",".join(unchanged),
    }
