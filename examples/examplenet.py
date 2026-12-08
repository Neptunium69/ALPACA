"""A custom MoC cognition that encodes an observation as tokens."""

import torch
from torch import nn

from alpaca.moc import Cognition


class ExampleNet(Cognition):
    """Write one object-location observation to the memory gate."""
    def __init__(self, observation_width: int, bandwidth: int, embedding_dim: int,interval: float = 0.01) -> None:
        hidden_width = 32
        super().__init__(model=nn.Sequential(nn.Linear(observation_width, hidden_width), nn.ReLU()),name="writer",interval=interval,hidden_shape=hidden_width,gates={"memory": (bandwidth, embedding_dim)})
        self.token_head = nn.Sequential(
            nn.Linear(hidden_width, bandwidth * embedding_dim),
            nn.Unflatten(-1, (bandwidth, embedding_dim)),
        )

    def _fuse(self, inputs: dict[str, torch.Tensor], hidden: object) -> torch.Tensor:
        return inputs["observation"]

    def _unfuse(self, features: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return {"memory": self.token_head(features)}, features
