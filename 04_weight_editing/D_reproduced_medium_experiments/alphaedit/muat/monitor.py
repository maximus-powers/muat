"""Batch-boundary observations for Yoneda and the independent inverse diagnostic."""

from typing import Any

import torch

from weight_editing.behavioral_sensor import (
    AdaptiveRefreshPolicy, YonedaBehavioralSensor, behavioral_drift,
)
from weight_editing.projection import clock
from weight_editing.woodbury import WoodburyGramAccumulator


class Feedback:
    """Retain the last build observation and projectors across worker boundaries."""

    def __init__(self, experiment: Any, threshold: float, runtime: dict, output: dict):
        self.sensor = YonedaBehavioralSensor(experiment.model, experiment.tok)
        self.device = experiment.device
        self.policy = AdaptiveRefreshPolicy(threshold)
        self.runtime = runtime
        if output["completed_batch"]:
            self.policy.reference = runtime["last_refresh_sensor_state"]
            self.policy.last_build = runtime["last_build"]
            self.policy.refresh_count = output["refresh_count"]
        else:
            runtime["cached_projectors"] = experiment.static

    def before(self, batch: int) -> dict:
        start = clock(self.device)
        triggered = self.policy.should_refresh(batch, self.sensor.measure())
        self.runtime.update(
            last_refresh_sensor_state=self.policy.reference,
            last_build=self.policy.last_build,
        )
        return dict(
            yoneda_probe_sec=clock(self.device) - start,
            yoneda_composite_drift=self.policy.composite_drift,
            refresh_triggered=triggered, refresh_count=self.policy.refresh_count,
        )


def record_dev_step(
    sensor: YonedaBehavioralSensor, runtime: dict, output: dict
) -> None:
    """Measure one edit batch relative to its immediate predecessor."""
    live = sensor.measure()
    drift = behavioral_drift(runtime["dev_sensor_state"], live)
    output["dev_drifts"] = [*output.get("dev_drifts", []), drift["composite_drift"]]
    runtime["dev_sensor_state"] = live


class KeySketch:
    """Observe the final layer-zero key pass that updates upstream cache_c."""

    def __init__(self, clean: torch.Tensor, cache: torch.Tensor, runtime: dict):
        self.runtime = runtime
        self.width = min(64, len(clean))
        eye = torch.eye(self.width, dtype=torch.float64)
        self.base = clean[:self.width, :self.width].double() + eye
        self.acc = WoodburyGramAccumulator(
            self.base, cache[:self.width, :self.width]
        )
        if "woodbury_gram" in runtime:
            self.acc.gram = runtime["woodbury_gram"]
            self.acc.inverse = runtime["woodbury_inverse"]
        self.keys: torch.Tensor | None = None

    def observe(self, compute: Any, first_layer: int) -> Any:
        """Wrap the existing key calls without an extra model pass."""
        self.keys = None

        def capture(*args):
            keys = compute(*args)
            if args[4] == first_layer:
                self.keys = keys[:, :self.width].detach().T.double().cpu()
            return keys

        return capture

    def finish(self, cache: torch.Tensor) -> dict[str, float]:
        if self.keys is None:
            raise ValueError("Missing layer-zero key observation")
        self.acc.update(self.keys)
        self.runtime.update(
            woodbury_gram=self.acc.gram, woodbury_inverse=self.acc.inverse
        )
        eye = torch.eye(self.width, dtype=torch.float64)
        errors = self.acc.verify_against_direct_solve(eye)
        # Also quantify drift introduced by the upstream FP32 accumulation.
        actual = self.base + cache[:self.width, :self.width].double()
        direct = torch.linalg.solve(actual, eye)
        delta = (direct - self.acc.inverse).abs().max() / direct.abs().max()
        return dict(
            woodbury_max_rel_diff=errors["max_rel_diff"],
            woodbury_frobenius_rel_diff=errors["frobenius_rel_diff"],
            woodbury_cache_rel_diff=delta.item(),
        )
