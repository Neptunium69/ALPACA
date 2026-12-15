import asyncio
from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class InputChannel:
    """A tensor supplied to component.entry[name], at most rate_hz times per second."""
    name: str
    component: str
    shape: tuple[int, ...]
    rate_hz: float

    def __post_init__(self):
        if not isfinite(self.rate_hz) or self.rate_hz <= 0:
            raise ValueError("Input rate_hz must be finite and positive.")
        if any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("Input dimensions must be positive integers.")


@dataclass(frozen=True)
class OutputChannel:
    """Expose a named cognition readout, outgoing gate or memory port."""
    name: str
    component: str


OutputValue = torch.Tensor | str | tuple[str, ...]


@dataclass(frozen=True)
class OutputSample:
    channel: OutputChannel
    value: OutputValue


async def _worker_step(function, inputs, inference, autocast=None, device_type="cpu"):
    """Finish the active thread before releasing the graph on cancellation."""
    if inference:
        function = torch.no_grad()(function)
    if autocast is not None:
        wrapped = function
        def run_with_autocast(inputs):
            with torch.autocast(device_type=device_type, dtype=autocast):
                return wrapped(inputs)
        function = run_with_autocast
    task = asyncio.create_task(asyncio.to_thread(function, inputs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
