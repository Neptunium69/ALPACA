import asyncio
from inspect import isawaitable
from .channels import _worker_step
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from math import prod
import math
from typing import Any, cast
from torchvision.models import ViT_B_16_Weights, vit_b_16

import torch
from torch import nn

class Gate(nn.Module):
    def __init__(self, bandwidth: int, dims: int, heads: int):
        super().__init__()
        self.token_shape = (bandwidth, dims)
        self.context_projection = nn.LazyLinear(bandwidth * dims)
        self.slot_embeddings = nn.Parameter(torch.randn(bandwidth, dims) * 0.02)
        self.attention = nn.TransformerEncoderLayer(d_model=dims, nhead=heads, dim_feedforward=4 * dims,dropout=0.0, batch_first=True, norm_first=True)

    def forward(self, tokens, sender_hidden, receiver_hidden):
        if tokens.ndim not in (2, 3) or tokens.shape[-2:] != self.token_shape:
            raise ValueError(f"Expected tokens shaped [..., {self.token_shape[0]}, {self.token_shape[1]}].")
        batch_shape = tokens.shape[:-2]
        sender_hidden = sender_hidden.to(tokens)
        receiver_hidden = receiver_hidden.to(tokens)
        batch = batch_shape[0] if batch_shape else max(hidden.size(0) if hidden.ndim == 2 else 1 for hidden in (sender_hidden, receiver_hidden))
        sender_hidden = sender_hidden.expand(batch, -1)
        receiver_hidden = receiver_hidden.expand(batch, -1)
        context = torch.cat([sender_hidden, receiver_hidden], dim=-1)
        context = self.context_projection(context).unflatten(-1, self.token_shape)
        return self.attention(tokens + context + self.slot_embeddings)


class Cognition(nn.Module):
    """General class for cognitions."""
    hidden: torch.Tensor
    inputs_tokens = True
    outputs_tokens = True
    fixed_publication_rate = False
    readout_ports: tuple[str, ...] = ()

    def __init__(self, model: nn.Module, name: str, interval: float, hidden_shape: int = 1, shape: dict[str, int] | None = None, *, gates: Mapping[str, int | tuple[int, int]] | None = None):
        super().__init__()
        self.model = model
        self.shape: dict[str, int] = {}
        self._gates = nn.ModuleDict()
        self._token_heads = nn.ModuleDict()
        self.entry:dict[str,Any]={}
        self.name=name
        self.interval=interval
        self.y=None
        reference = next(model.parameters(), None)
        hidden = torch.zeros(hidden_shape) if reference is None else reference.new_zeros(hidden_shape)
        self.register_buffer("hidden", hidden)
        self.add_gates(gates if gates is not None else (shape or {}))

    def add_gates(self, gates: Mapping[str, int | tuple[int, int]], *, heads: int = 1) -> None:
        additions = {}
        token_heads = {}
        widths = {}
        for target, layout in gates.items():
            if target.startswith("HIDDEN_"):
                raise ValueError("HIDDEN_ prefix is reserved. Cognition names and gate names must not start with HIDDEN_.")
            if target in self.readout_ports:
                raise ValueError(f"{target!r} is reserved for an external readout.")
            if target in self._gates:
                raise ValueError(f"Gate {target!r} already exists.")
            if type(layout) is not int and (not isinstance(layout, tuple) or len(layout) != 2):
                raise ValueError("Gate layouts must be a width or (token slots, token width).")
            slots, width = layout if isinstance(layout, tuple) else (1, layout)
            if any(type(value) is not int or value <= 0 for value in (slots, width)) or width % heads:
                raise ValueError("Token dimensions must be positive and width divisible by heads.")
            gate = Gate(slots, width, heads)
            gate.to(device=self.hidden.device, dtype=self.hidden.dtype)
            gate.train(self.training)
            additions[target] = gate
            widths[target] = slots * width
            if not self.outputs_tokens:
                token_heads[target] = nn.Sequential(
                    nn.Linear(self.hidden.shape[-1], slots * width),
                    nn.Unflatten(-1, (slots, width)),
                ).to(self.hidden)
        self._gates.update(additions)
        self._token_heads.update(token_heads)
        self.shape.update(widths)

    def external_output(self, target: str):
        """Get the published value for an external consumer. None means a silent tick."""
        return self.y[target]

    def token_shape(self, target: str) -> tuple[int, int]:
        return cast(Gate, self._gates[target]).token_shape

    def remove_gates(self, names: Sequence[str]) -> None:
        """Remove gates and their output ports while MoC is stopped."""
        missing = set(names).difference(self._gates)
        if missing:
            raise KeyError(f"Unknown gates: {sorted(missing)}")
        for name in dict.fromkeys(names):
            del self._gates[name]
            if name in self._token_heads:
                del self._token_heads[name]
            del self.shape[name]
            if self.y is not None:
                self.y.pop(name, None)

    def init_hidden(self, hidden: torch.Tensor | None = None) -> None:
        if hidden is not None and (hidden.ndim not in (1, 2) or hidden.shape[-1] != self.hidden.shape[-1]):
            raise ValueError("Hidden state width must match hidden_shape.")
        self.hidden = torch.zeros_like(self.hidden) if hidden is None else hidden.to(self.hidden)

    @staticmethod
    def _communication_inputs(inputs):
        return {name: value for name, value in inputs.items() if not name.startswith("HIDDEN_")}

    @property
    def channels(self):
        return len(self._gates)

    def _gate_outputs(self, outputs, inputs):
        return {target: self._gates[target](values, inputs["HIDDEN_" + self.name], inputs["HIDDEN_" + target]) for target, values in outputs.items()}
    def _fuse(self,inputs:dict[str,Any],hidden:Any)->torch.Tensor:
        raise NotImplementedError
    def _unfuse(self,input:torch.Tensor)->tuple[dict[str,Any],Any]:
        """Return one token tensor per destination and the next hidden state."""
        raise NotImplementedError
    def forward(self,X:dict[str,Any]):
        y=self._unfuse(self.model(self._fuse(self._communication_inputs(X),self.hidden)))
        self.hidden=y[1]
        return self._gate_outputs(y[0], X)

    async def run(self, stopflag: asyncio.Event, on_step: Callable[[str], Awaitable[None] | None] | None = None, *, inference: bool = False, phase: float = 0.0, worker_lock: asyncio.Lock | None = None, autocast: torch.dtype | None = None, device_type: str = "cpu"):
        if phase:
            try:
                await asyncio.wait_for(stopflag.wait(), timeout=phase)
                return
            except TimeoutError:
                pass
        clock = asyncio.get_running_loop()
        deadline = clock.time() + self.interval if self.fixed_publication_rate else 0.0
        while not stopflag.is_set():
            X=self.entry.copy()
            if worker_lock is None:
                result = await _worker_step(self, X, inference, autocast, device_type)
            else:
                async with worker_lock:
                    if stopflag.is_set():
                        return
                    result = await _worker_step(self, X, inference, autocast, device_type)
            if self.fixed_publication_rate:
                # Publish on the next clock boundary, even if sampling overran a period.
                now = clock.time()
                if now > deadline:
                    deadline += math.ceil((now - deadline) / self.interval) * self.interval
                try:
                    await asyncio.wait_for(stopflag.wait(), timeout=deadline - now)
                    self.y = result
                    return
                except TimeoutError:
                    pass
                deadline += self.interval
            self.y = result
            if on_step is not None:
                publication = on_step(self.name)
                if isawaitable(publication):
                    await publication
            if not self.fixed_publication_rate:
                try:
                    await asyncio.wait_for(stopflag.wait(), timeout=self.interval)
                except TimeoutError:
                    pass

def linstack(layers: Sequence[tuple[int, int, float]],expected_width: int,activation: Callable[[], nn.Module]) -> tuple[list[nn.Module], int]:
    """Creates a stack of nn.Linear."""
    modules: list[nn.Module] = []
    for index, (input_size, output_size, dropout) in enumerate(layers, start=1):
        if input_size <= 0 or output_size <= 0:
            raise ValueError(f"Layer {index} must have positive input and output widths.")
        if input_size != expected_width:
            raise ValueError(f"Layer {index} expects {expected_width} inputs, got {input_size}.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"Layer {index} dropout probability must be between 0 and 1.")

        modules.extend((nn.Linear(input_size, output_size), activation()))
        if dropout > 0:
            modules.append(nn.Dropout(dropout))
        expected_width = output_size
    return modules, expected_width


class Cog1D(Cognition):
    inputs_tokens = False
    outputs_tokens = False

    def _unfuse(self, input: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return {target: head(input) for target, head in self._token_heads.items()}, input

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        for target in self._token_heads:
            for parameter in ("weight", "bias"):
                legacy_key = f"{prefix}_gates.{target}.projection.{parameter}"
                if legacy_key in state_dict:
                    state_dict.setdefault(f"{prefix}_token_heads.{target}.0.{parameter}", state_dict.pop(legacy_key))
        super()._load_from_state_dict(state_dict, prefix, *args)


class MLPCognition(Cog1D):
    """Apply a feedforward stack to the concatenated cognition inputs."""
    def __init__(self,name: str,interval: float,incoming: dict[str, int],outgoing: Mapping[str, int | tuple[int, int]],layers: Sequence[tuple[int, int, float]],activation: Callable[[], nn.Module] = nn.ReLU):
        if not layers:
            raise ValueError("layers must contain at least one layer.")

        modules, output_width = linstack(layers, sum(incoming.values()), activation)
        super().__init__(model=nn.Sequential(*modules),name=name,interval=interval,hidden_shape=output_width,gates=outgoing,)
        self.input_names = tuple(sorted(incoming))

    def _fuse(self, inputs: dict[str, torch.Tensor], hidden: object) -> torch.Tensor:
        return torch.cat([inputs[source] for source in self.input_names], dim=-1)

_SpatialSize = int | tuple[int, int]
_Conv2dLayer = tuple[int, int, _SpatialSize, _SpatialSize, _SpatialSize, float]


class CNNCognition(Cog1D):
    """Inputs [batch, channels, height, width] directly or reshapes a flat vector. Outputs regular MoC compatible tokens."""
    def __init__(self,name: str,interval: float,incoming: dict[str, tuple[int, int, int]],outgoing: Mapping[str, int | tuple[int, int]],conv_layers: Sequence[_Conv2dLayer],layers: Sequence[tuple[int, int, float]] = (),activation: Callable[[], nn.Module] = nn.ReLU,pool_size: tuple[int, int] = (1, 1)) -> None:
        if not incoming or any(len(shape) != 3 or min(shape) <= 0 for shape in incoming.values()):
            raise ValueError("incoming must declare positive (channels, height, width) shapes.")
        if len({shape[1:] for shape in incoming.values()}) != 1:
            raise ValueError("Incoming images must have the same height and width.")
        if not conv_layers:
            raise ValueError("conv_layers must contain at least one convolution.")
        if len(pool_size) != 2 or min(pool_size) <= 0:
            raise ValueError("pool_size must contain a positive height and width.")

        modules: list[nn.Module] = []
        expected_channels = sum(shape[0] for shape in incoming.values())
        for index, spec in enumerate(conv_layers, start=1):
            in_channels, out_channels, kernel, stride, padding, dropout = spec
            if in_channels != expected_channels or out_channels <= 0:
                raise ValueError(f"Convolution {index} requires {expected_channels} input channels and a positive output channel count.")
            if not 0.0 <= dropout <= 1.0:
                raise ValueError(f"Convolution {index} dropout probability must be between 0 and 1.")

            modules.extend((
                nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=padding),
                activation(),
            ))
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
            expected_channels = out_channels

        modules.extend((nn.AdaptiveAvgPool2d(pool_size), nn.Flatten(start_dim=-3)))
        dense_modules, output_width = linstack(layers, expected_channels * prod(pool_size), activation)
        modules.extend(dense_modules)

        super().__init__(nn.Sequential(*modules), name, interval, hidden_shape=output_width, gates=outgoing)
        self.input_shapes: dict[str, tuple[int, int, int]] = dict(sorted(incoming.items()))

    def _fuse(self, inputs: dict[str, torch.Tensor], hidden: object) -> torch.Tensor:
        images: list[torch.Tensor] = []
        for source, shape in self.input_shapes.items():
            image = inputs[source]
            if image.ndim in (1, 2) and image.shape[-1] == prod(shape):
                image = image.reshape(*image.shape[:-1], *shape)
            elif image.ndim not in (3, 4) or image.shape[-3:] != shape:
                raise ValueError(f"Input {source!r} must have image shape {shape} or flat width {prod(shape)}.")
            images.append(image)
        return torch.cat(images, dim=-3)

class GRUCognition(Cog1D):
    def __init__(self, name, interval, incoming, outgoing, hidden_size):
        super().__init__(model=nn.GRUCell(sum(incoming.values()), hidden_size),name=name,interval=interval,hidden_shape=hidden_size,gates=outgoing)
        self.input_names = tuple(sorted(incoming))

    def forward(self, inputs):
        regular = self._communication_inputs(inputs)
        x = torch.cat([regular[source] for source in self.input_names], dim=-1)
        hidden = self.hidden
        if x.ndim == 2 and hidden.ndim == 1:
            hidden = hidden.expand(x.shape[0], -1)
        tokens, self.hidden = self._unfuse(self.model(x, hidden))
        return self._gate_outputs(tokens, inputs)

class ViTCognition(Cog1D):
    """Fuse a ViT-B/16 image embedding with optional auxiliary vectors."""
    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int, int]], outgoing: Mapping[str, int | tuple[int, int]], hidden_size: int, *, weights: ViT_B_16_Weights | None = ViT_B_16_Weights.DEFAULT) -> None:
        if "main" not in incoming:
            raise ValueError("incoming must declare a 'main' image input.")
        image_shape = incoming["main"]
        if not isinstance(image_shape, tuple) or len(image_shape) != 3 or any(type(value) is not int or value <= 0 for value in image_shape):
            raise ValueError("The 'main' input must declare a positive (channels, height, width) shape.")
        if image_shape != (3, 224, 224):
            raise ValueError("ViT-B/16 requires 'main' to have shape (3, 224, 224).")
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer.")

        auxiliary: dict[str, int] = {}
        for source, width in incoming.items():
            if source == "main":
                continue
            if type(width) is not int or width <= 0:
                raise ValueError("Auxiliary ViT inputs must declare positive vector widths.")
            auxiliary[source] = width

        model = vit_b_16(weights=weights)
        feature_size = model.hidden_dim
        model.heads = nn.Sequential(nn.Identity())
        super().__init__(model=model, name=name, interval=interval, hidden_shape=hidden_size, gates=outgoing)
        self.image_shape = image_shape
        self.input_names = tuple(sorted(auxiliary))
        self.fc1 = nn.Linear(feature_size + sum(auxiliary.values()), hidden_size)

    def _fuse(self, inputs: dict[str, torch.Tensor], hidden: object) -> torch.Tensor:
        image = inputs["main"]
        if image.ndim in (1, 2) and image.shape[-1] == prod(self.image_shape):
            image = image.reshape(*image.shape[:-1], *self.image_shape)
        elif image.ndim not in (3, 4) or image.shape[-3:] != self.image_shape:
            raise ValueError(f"Input 'main' must have image shape {self.image_shape} or flat width {prod(self.image_shape)}.")
        return image

    def forward(self, inputs: dict[str, Any]):
        regular = self._communication_inputs(inputs)
        image = self._fuse(regular, self.hidden)
        unbatched = image.ndim == 3
        features = self.model(image.unsqueeze(0) if unbatched else image)
        if unbatched:
            features = features.squeeze(0)
        if self.input_names:
            features = torch.cat([features, *(regular[source].flatten() if unbatched else regular[source] for source in self.input_names)], dim=-1)
        tokens, self.hidden = self._unfuse(self.fc1(features))
        return self._gate_outputs(tokens, inputs)


def _token_layouts(incoming):
    layouts = {source: (1, layout) if type(layout) is int else layout for source, layout in sorted(incoming.items())}
    if not layouts or any(source.startswith("HIDDEN_") or not isinstance(shape, tuple) or len(shape) != 2 or
                          any(type(n) is not int or n <= 0 for n in shape) for source, shape in layouts.items()):
        raise ValueError("Declare at least one ordinary input with a positive width or (slots, width).")
    return layouts


def _input_tokens(inputs, source, shape):
    tokens = inputs[source]
    if tokens.ndim == 1 and shape == (1, tokens.size(0)):
        tokens = tokens.unsqueeze(0)
    if tokens.ndim not in (2, 3) or tokens.shape[-2:] != shape:
        raise ValueError(f"Input {source!r} must have token shape {shape}, optionally batched.")
    return tokens


class SpatialTokenCognition(Cog1D):
    """Contains a vector space hidden state with a new token, token spatial embedding, and a replacement token predicted every feed forward. After prediction is complete, attention is performed on every new token with every existing token and spatial embedding of the new token."""

    _version = 2

    inputs_tokens = True
    fixed_publication_rate = True

    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int]], outgoing: Mapping[str, int | tuple[int, int]], hidden_size: int = 64, *, capacity: int = 16, codebook_size: int = 128, position_dims: int = 3):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive.")
        if any(type(n) is not int or n <= 0 for n in (hidden_size, capacity, codebook_size, position_dims)):
            raise ValueError("Workspace dimensions and codebook size must be positive integers.")
        layouts = _token_layouts(incoming)
        proposal = nn.Sequential(nn.Linear(sum(prod(shape) for shape in layouts.values()) + hidden_size, hidden_size), nn.GELU())
        super().__init__(proposal, name, interval, hidden_shape=hidden_size, gates=outgoing)
        self.input_shapes = layouts
        self.capacity = capacity
        self.codebook = nn.Embedding(codebook_size, hidden_size)
        self.id_head = nn.Linear(hidden_size, codebook_size)
        self.position_head = nn.Linear(hidden_size, position_dims)
        self.position_features = nn.Linear(position_dims, hidden_size, bias=False)
        self.write_query = nn.Linear(hidden_size, hidden_size)
        self.write_content = nn.Linear(2 * hidden_size, hidden_size)
        ids, positions = self._random_tokens((capacity,))
        self.register_buffer("token_ids", ids)
        self.register_buffer("positions", positions)
        self.register_buffer("contents", self.hidden.new_zeros((capacity, hidden_size)))

    def _random_tokens(self, shape):
        ids = torch.randint(self.codebook.num_embeddings, shape, device=self.hidden.device)
        positions = self.hidden.new_empty((*shape, self.position_head.out_features)).normal_()
        return ids, positions

    def init_hidden(self, hidden: torch.Tensor | None = None) -> None:
        """Start a full random workspace for each supplied batch item."""
        super().init_hidden(hidden)
        shape = (*self.hidden.shape[:-1], self.capacity)
        self.token_ids, self.positions = self._random_tokens(shape)
        self.contents = self.hidden.new_zeros((*shape, self.hidden.size(-1)))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # Version 1 stored full embeddings and used -1 for unoccupied slots.
        if local_metadata.get("version", 1) < 2 and prefix + "token_ids" in state_dict:
            ids = state_dict[prefix + "token_ids"]
            empty = ids < 0
            seed_ids, seed_positions = self._random_tokens(ids.shape)
            codebook = state_dict[prefix + "codebook.weight"]
            offsets = state_dict[prefix + "contents"] - codebook[ids.clamp_min(0)]
            state_dict[prefix + "contents"] = offsets.masked_fill(empty.unsqueeze(-1), 0)
            state_dict[prefix + "token_ids"] = torch.where(empty, seed_ids.to(ids), ids)
            positions = state_dict[prefix + "positions"]
            state_dict[prefix + "positions"] = torch.where(empty.unsqueeze(-1), seed_positions.to(positions), positions)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def detach_state(self) -> None:
        """Retain the current occurrences at a truncated training boundary."""
        self.hidden = self.hidden.detach()
        self.positions = self.positions.detach()
        self.contents = self.contents.detach()

    @staticmethod
    def _scores(query, values):
        return (values * query.unsqueeze(-2)).sum(-1) / math.sqrt(values.size(-1))

    @staticmethod
    def _read(scores, values):
        return (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        messages = [_input_tokens(inputs, source, shape).flatten(-2) for source, shape in self.input_shapes.items()]
        batch = torch.broadcast_shapes(self.hidden.shape[:-1], *(message.shape[:-1] for message in messages))
        proposal = self.model(torch.cat([x.expand(*batch, -1) for x in (*messages, self.hidden)], dim=-1))
        ids = self.token_ids.expand(*batch, -1)
        positions = self.positions.expand(*batch, -1, -1)
        offsets = self.contents.expand(*batch, -1, -1)
        contents = self.codebook(ids) + offsets
        values = contents + self.position_features(positions)

        # Choose the victim first, but keep it readable until both predictions finish.
        removal_scores = self._scores(self.write_query(proposal), values)
        victim = removal_scores.argmax(-1, keepdim=True)
        mask = torch.zeros_like(removal_scores).scatter_(-1, victim, 1)
        replace = mask
        if self.training:
            probabilities = removal_scores.softmax(-1)
            replace = mask + (probabilities - probabilities.detach())
        write = proposal + (replace.unsqueeze(-1) * values).sum(-2)

        id_context = self._read(self._scores(write, values), values)
        logits = self.id_head(write + id_context)
        token_id = logits.argmax(-1)
        embedding = self.codebook(token_id)
        embedding_gradient = torch.zeros_like(embedding)
        if self.training:
            probabilities = logits.softmax(-1)
            embedding_gradient = (probabilities - probabilities.detach()) @ self.codebook.weight
            embedding = embedding + embedding_gradient
        position_query = write + embedding
        position_context = self._read(self._scores(position_query, values), values)
        position = self.position_head(position_query + position_context)

        displacement = positions - position.unsqueeze(-2)
        scores = self._scores(position_query, contents) - displacement.square().sum(-1)
        context = self._read(scores, contents + self.position_features(displacement))
        offset = self.write_content(torch.cat([write, context], dim=-1)) + embedding_gradient

        ids = torch.where(mask.bool(), token_id.unsqueeze(-1), ids)
        positions = torch.lerp(positions, position.unsqueeze(-2).to(positions), replace.unsqueeze(-1).to(positions))
        offsets = torch.lerp(offsets, offset.unsqueeze(-2).to(offsets), replace.unsqueeze(-1).to(offsets))
        values = self.codebook(ids) + offsets + self.position_features(positions)
        hidden = self._read(self._scores(proposal, values), values)
        candidates = {}
        for target, head in self._token_heads.items():
            slots = head(values)  # [..., capacity, output slots, output width]
            queries = head(hidden) + self._gates[target].slot_embeddings
            scores = (slots * queries.unsqueeze(-3)).sum(-1) / math.sqrt(slots.size(-1))
            candidates[target] = (scores.softmax(-2).unsqueeze(-1) * slots).sum(-3)
        outputs = self._gate_outputs(candidates, inputs)
        self.token_ids, self.positions, self.contents, self.hidden = ids, positions, offsets, hidden
        return outputs


class SpatialFieldCognition(Cog1D):
    """Maintain a world-fixed 3D feature field and answer learned peer queries.

    field_shape is (depth, height, width), with adjacent cells separated by
    voxel_size world units. write maps sensor coordinates through an optional
    sensor-to-world homogeneous pose. Incoming peer tokens attend to field cells;
    their pooled readout is published through the usual MoC gates.
    """

    inputs_tokens = True

    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int]], outgoing: Mapping[str, int | tuple[int, int]], field_shape: tuple[int, int, int], hidden_size: int = 64, *, origin: Sequence[float] = (0.0, 0.0, 0.0), voxel_size: float = 1.0, updater: nn.Module | None = None) -> None:
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive.")
        if len(field_shape) != 3 or any(type(n) is not int or n <= 0 for n in (*field_shape, hidden_size)):
            raise ValueError("field_shape and hidden_size must contain positive integers.")
        if len(origin) != 3 or any(not math.isfinite(value) for value in origin):
            raise ValueError("origin must contain three finite world coordinates.")
        if not math.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("voxel_size must be finite and positive.")
        layouts = _token_layouts(incoming)
        if updater is None:
            updater = nn.Sequential(
                nn.Conv3d(2 * hidden_size + 2, hidden_size, 3, padding=1),
                nn.GELU(),
                nn.Conv3d(hidden_size, hidden_size, 3, padding=1),
            )
        super().__init__(updater, name, interval, hidden_shape=hidden_size, gates=outgoing)
        self.input_shapes = layouts
        self.field_shape = field_shape
        self.voxel_size = voxel_size
        self.register_buffer("origin", self.hidden.new_tensor(origin))
        self.register_buffer("extent", self.hidden.new_tensor(field_shape) * voxel_size)
        self.register_buffer("field", self.hidden.new_zeros((hidden_size, *field_shape)))
        self.register_buffer("observation_mask", self.hidden.new_zeros((1, *field_shape)))
        self.register_buffer("timestamps", self.hidden.new_zeros((1, *field_shape)))
        axes = [torch.linspace(-1, 1, size, device=self.hidden.device, dtype=self.hidden.dtype) for size in field_shape]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        self.register_buffer("coordinates", coordinates, persistent=False)
        self.state_features = nn.Linear(hidden_size + 1, hidden_size)
        self.position_features = nn.Linear(3, hidden_size, bias=False)
        self.query_projections = nn.ModuleDict({source: nn.Linear(shape[1], hidden_size) for source, shape in layouts.items()})
        self.recurrent = nn.GRUCell(2 * hidden_size, hidden_size)

    def init_hidden(self, hidden: torch.Tensor | None = None) -> None:
        """Clear the field and observation history, optionally restoring a batch."""
        super().init_hidden(hidden)
        self.field = torch.zeros_like(self.field)
        self.observation_mask = torch.zeros_like(self.observation_mask)
        self.timestamps = torch.zeros_like(self.timestamps)

    def detach_state(self) -> None:
        """Retain the field at a truncated training boundary."""
        self.hidden = self.hidden.detach()
        self.field = self.field.detach()
        self.observation_mask = self.observation_mask.detach()
        self.timestamps = self.timestamps.detach()

    def write(self, features: torch.Tensor, coordinates: torch.Tensor, pose: torch.Tensor | None = None, observation_mask: torch.Tensor | None = None, timestamp: float | torch.Tensor | None = None) -> None:
        """Fuse sparse features into observed cells; empty observations may use zero features."""
        if features.ndim < 1 or features.shape[-1] != self.hidden.size(-1):
            raise ValueError(f"features must have shape [..., {self.hidden.size(-1)}].")
        if coordinates.ndim < 1 or coordinates.shape[-1] != 3 or coordinates.shape[:-1] != features.shape[:-1]:
            raise ValueError("coordinates must have the same leading shape as features and a final width of 3.")
        features = features.to(self.field)
        coordinates = coordinates.to(self.field)
        if not torch.isfinite(features).all() or not torch.isfinite(coordinates).all():
            raise ValueError("features and coordinates must be finite.")
        if pose is None:
            pose = torch.eye(4, device=self.field.device, dtype=self.field.dtype)
        else:
            pose = pose.to(self.field)
        if pose.shape != (4, 4) or not torch.isfinite(pose).all():
            raise ValueError("pose must be a finite 4x4 sensor-to-world homogeneous transform.")

        sample_shape = features.shape[:-1]
        if observation_mask is None:
            observation_mask = torch.ones(sample_shape, device=self.field.device, dtype=self.field.dtype)
        else:
            observation_mask = observation_mask.to(self.field).expand(sample_shape)
        if not torch.isfinite(observation_mask).all() or ((observation_mask < 0) | (observation_mask > 1)).any():
            raise ValueError("observation_mask must be broadcastable to the samples and contain values in [0, 1].")
        if timestamp is None:
            timestamp = 0.0
        timestamp = self.field.new_tensor(timestamp).expand(sample_shape)
        if not torch.isfinite(timestamp).all():
            raise ValueError("timestamp must be finite and broadcastable to the samples.")

        world = coordinates @ pose[:3, :3].T + pose[:3, 3]
        indices = ((world - self.origin) / self.voxel_size).floor().to(torch.long)
        shape = self.origin.new_tensor(self.field_shape).to(torch.long)
        valid = (observation_mask > 0) & (indices >= 0).all(-1) & (indices < shape).all(-1)
        flat_indices = (indices[..., 0] * self.field_shape[1] + indices[..., 1]) * self.field_shape[2] + indices[..., 2]
        selected = valid.reshape(-1)
        if not selected.any():
            return
        linear = flat_indices.reshape(-1)[selected]
        values = features.reshape(-1, self.hidden.size(-1))[selected]
        weights = observation_mask.reshape(-1)[selected]
        times = timestamp.reshape(-1)[selected]
        cell_count = prod(self.field_shape)

        sums = self.field.new_zeros((cell_count, self.hidden.size(-1))).index_add_(0, linear, values * weights.unsqueeze(-1))
        weight_sums = self.field.new_zeros((cell_count, 1)).index_add_(0, linear, weights.unsqueeze(-1))
        evidence = (sums / weight_sums.clamp_min(torch.finfo(self.field.dtype).eps)).T.reshape(1, *self.field.shape)
        evidence_mask = self.field.new_zeros(cell_count).index_reduce_(0, linear, weights, "amax", include_self=True).reshape(1, 1, *self.field_shape)
        evidence_time = self.field.new_full((cell_count,), -math.inf).index_reduce_(0, linear, times, "amax", include_self=True).reshape_as(evidence_mask)
        evidence_time = torch.where(evidence_mask > 0, evidence_time, self.field.new_zeros(()))

        previous = self.field.unsqueeze(0)
        proposal = self.model(torch.cat((previous, evidence, evidence_mask, self.observation_mask.unsqueeze(0)), dim=1))
        if proposal.shape != previous.shape:
            raise ValueError(f"updater must return shape {tuple(previous.shape)}, got {tuple(proposal.shape)}.")
        write_mask = evidence_mask > 0
        self.field = torch.where(write_mask, proposal, previous).squeeze(0)
        self.observation_mask = torch.maximum(self.observation_mask, evidence_mask.squeeze(0))
        self.timestamps = torch.where(write_mask.squeeze(0), torch.maximum(self.timestamps, evidence_time.squeeze(0)), self.timestamps)

    def _region(self, minimum: Sequence[float] | torch.Tensor | None, maximum: Sequence[float] | torch.Tensor | None) -> tuple[slice, slice, slice]:
        if minimum is None and maximum is None:
            return tuple(slice(None) for _ in self.field_shape)
        if minimum is None or maximum is None:
            raise ValueError("minimum and maximum must be supplied together.")
        minimum = self.origin.new_tensor(minimum)
        maximum = self.origin.new_tensor(maximum)
        if minimum.shape != (3,) or maximum.shape != (3,) or not torch.isfinite(minimum).all() or not torch.isfinite(maximum).all() or (maximum <= minimum).any():
            raise ValueError("Query bounds must be finite world-space triples with maximum greater than minimum.")
        shape = self.origin.new_tensor(self.field_shape)
        lower = torch.minimum(((minimum - self.origin) / self.voxel_size).floor().clamp_min(0), shape).to(torch.long)
        upper = torch.minimum(((maximum - self.origin) / self.voxel_size).ceil().clamp_min(0), shape).to(torch.long)
        if (upper <= lower).any():
            raise ValueError("The query region does not intersect the field extent.")
        return tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))

    def read_region(self, minimum: Sequence[float] | torch.Tensor, maximum: Sequence[float] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return features, observation weights and timestamps in a world-space box."""
        region = self._region(minimum, maximum)
        return self.field[(slice(None), *region)], self.observation_mask[(slice(None), *region)], self.timestamps[(slice(None), *region)]

    def query(self, inputs: dict[str, torch.Tensor], minimum: Sequence[float] | torch.Tensor | None = None, maximum: Sequence[float] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Read the whole field or a world-space region without changing its contents."""
        regular = self._communication_inputs(inputs)
        projected = []
        for source, shape in self.input_shapes.items():
            tokens = _input_tokens(regular, source, shape)
            projected.append(self.query_projections[source](tokens))
        batch = torch.broadcast_shapes(self.hidden.shape[:-1], *(tokens.shape[:-2] for tokens in projected))
        messages = torch.cat([tokens.expand(*batch, tokens.size(-2), tokens.size(-1)) for tokens in projected], dim=-2)

        region = self._region(minimum, maximum)
        features = self.field[(slice(None), *region)].permute(1, 2, 3, 0).reshape(-1, self.hidden.size(-1))
        observed = self.observation_mask[(slice(None), *region)].permute(1, 2, 3, 0).reshape(-1, 1)
        positions = self.coordinates[region].reshape(-1, 3)
        values = self.state_features(torch.cat((features, observed), dim=-1)) + self.position_features(positions)
        values = values.expand(*batch, values.size(-2), values.size(-1))
        scores = messages @ values.transpose(-1, -2) / math.sqrt(self.hidden.size(-1))
        attended = scores.softmax(-1) @ values
        summary = values.mean(dim=-2)
        recurrent_input = torch.cat((attended.mean(dim=-2), summary.expand(*batch, -1)), dim=-1)
        hidden = self.recurrent(recurrent_input, self.hidden.expand(*batch, -1))
        candidates, hidden = self._unfuse(hidden)
        outputs = self._gate_outputs(candidates, inputs)
        self.hidden = hidden
        return outputs

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.query(inputs)


class DiffusionCognition(Cog1D):
    """Denoise a spatial latent once per publication period and read it with a patch ViT.

    Incoming layouts are (slots, width), or a width for one slot. Messages can
    have a leading batch dimension. The pooled patch readout is the recurrent
    hidden state. A learned projection maps it back to a latent prior next tick.
    """

    inputs_tokens = True
    fixed_publication_rate = True

    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int]], outgoing: Mapping[str, int | tuple[int, int]], hidden_size: int = 64, *, latent_shape: tuple[int, int, int] = (4, 8, 8), patch_size: int = 2, heads: int = 4, denoising_steps: int = 4, noise_scale: float = 1.0):
        if not math.isfinite(interval) or interval <= 0 or not math.isfinite(noise_scale) or noise_scale <= 0:
            raise ValueError("interval and noise_scale must be finite and positive.")
        if len(latent_shape) != 3 or any(type(n) is not int or n <= 0 for n in (*latent_shape, hidden_size, patch_size, heads, denoising_steps)):
            raise ValueError("Latent dimensions, hidden size, patch size, heads and denoising steps must be positive integers.")
        channels, height, width = latent_shape
        if height % patch_size or width % patch_size or hidden_size % heads:
            raise ValueError("Patches must tile the latent grid and heads must divide hidden_size.")
        layouts = _token_layouts(incoming)

        vit = nn.TransformerEncoderLayer(hidden_size, heads, 4 * hidden_size, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        super().__init__(vit, name, interval, hidden_shape=hidden_size, gates=outgoing)
        self.input_shapes = layouts
        self.latent_shape = latent_shape
        self.noise_scale = noise_scale
        self.denoising_steps = denoising_steps
        self.condition = nn.Linear(sum(prod(shape) for shape in layouts.values()), prod(latent_shape))
        self.prior = nn.Linear(hidden_size, prod(latent_shape))
        self.denoiser = nn.Sequential(nn.Conv2d(2 * channels + 1, hidden_size, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(hidden_size, channels, 3, padding=1))
        self.patches = nn.Conv2d(channels, hidden_size, patch_size, stride=patch_size)
        patch_count = (height // patch_size) * (width // patch_size)
        self.patch_positions = nn.Parameter(torch.randn(patch_count, hidden_size) * 0.02)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        features = []
        for source, shape in self.input_shapes.items():
            tokens = _input_tokens(inputs, source, shape)
            features.append(tokens.flatten(-2))

        batch = torch.broadcast_shapes(self.hidden.shape[:-1], *(v.shape[:-1] for v in features))
        message = torch.cat([v.expand(*batch, -1) for v in features], dim=-1)
        condition = self.condition(message).reshape(-1, *self.latent_shape)
        prior = self.prior(self.hidden.expand(*batch, -1)).reshape_as(condition)
        latent = prior + self.noise_scale * torch.randn_like(prior)
        # Additive Gaussian diffusion: estimate epsilon at sigma and transport
        # the sample to sigma - delta using the same conditioning snapshot.
        delta = self.noise_scale / self.denoising_steps
        for step in range(self.denoising_steps, 0, -1):
            sigma = torch.full_like(latent[:, :1], step * delta)
            epsilon = self.denoiser(torch.cat([latent, condition, sigma], dim=1))
            latent = latent - delta * epsilon

        patches = self.patches(latent).flatten(2).transpose(1, 2)
        readout = self.model(patches + self.patch_positions).mean(dim=1).reshape(*batch, -1)
        candidates, hidden = self._unfuse(readout)
        outputs = self._gate_outputs(candidates, inputs)
        self.hidden = hidden
        return outputs

class TextEncoder(Cog1D):
    """Read one queued token per MoC tick and publish the recurrent state through gates.

    submit_text queues a complete message, including its end marker. The default
    tokenizer uses UTF-8 bytes. A custom tokenizer must return IDs in [0, vocab_size).
    Each instance owns one text stream, shared across any batched feedback.
    """

    def __init__(self, name: str, interval: float, incoming: Mapping[str, int], outgoing: Mapping[str, int | tuple[int, int]], hidden_size: int, *, embedding_size: int = 32, vocab_size: int = 256, tokenize: Callable[[str], Iterable[int]] = str.encode):
        if vocab_size <= 0 or embedding_size <= 0 or hidden_size <= 0:
            raise ValueError("Vocabulary, embedding and hidden sizes must be positive.")
        if tokenize is str.encode and vocab_size < 256:
            raise ValueError("The UTF-8 tokenizer requires at least 256 vocabulary entries.")
        if any(width <= 0 or source.startswith("HIDDEN_") for source, width in incoming.items()):
            raise ValueError("Feedback must declare positive widths and ordinary source names.")

        cell = nn.GRUCell(embedding_size + sum(incoming.values()), hidden_size)
        super().__init__(cell, name, interval, hidden_shape=hidden_size, gates=outgoing)
        self.input_names = tuple(sorted(incoming))
        self.tokenize = tokenize
        self.end_id = vocab_size
        self.idle_id = vocab_size + 1
        self.embedding = nn.Embedding(vocab_size + 2, embedding_size)
        self._pending: deque[int] = deque()

    def submit_text(self, text: str) -> None:
        """Append one message atomically, preserving repeated IDs and empty messages."""
        ids = tuple(self.tokenize(text))
        if any(type(token) is not int or not 0 <= token < self.end_id for token in ids):
            raise ValueError(f"Tokenizer IDs must be integers in [0, {self.end_id}).")
        self._pending.extend((*ids, self.end_id))

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Only the cognition worker consumes the queue. Producers append at the tail.
        token = self._pending[0] if self._pending else self.idle_id
        token_id = self.embedding.weight.new_tensor(token, dtype=torch.long)
        feedback = [inputs[source] for source in self.input_names]
        batch = torch.broadcast_shapes(self.hidden.shape[:-1], *(value.shape[:-1] for value in feedback))
        features = torch.cat([value.expand(*batch, -1) for value in (self.embedding(token_id), *feedback)], dim=-1)
        hidden = self.model(features, self.hidden.expand(*batch, -1))
        candidates, hidden = self._unfuse(hidden)
        outputs = self._gate_outputs(candidates, inputs)
        self.hidden = hidden
        if token != self.idle_id:
            self._pending.popleft()
        return outputs


class GeneralDecoderCognition(Cog1D):
    """Attend to incoming tokens and publish a learned readout through MoC gates."""

    inputs_tokens = True

    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int]], outgoing: Mapping[str, int | tuple[int, int]] | None = None, *, token_width: int = 64, heads: int = 4, hidden_size: int = 64):
        if any(type(n) is not int or n <= 0 for n in (token_width, heads, hidden_size)) or token_width % heads:
            raise ValueError("Widths and heads must be positive integers, and heads must divide token_width.")

        layouts = _token_layouts(incoming)
        attention = nn.MultiheadAttention(token_width, heads, batch_first=True)
        super().__init__(attention, name, interval, hidden_shape=hidden_size, gates=outgoing)
        self.input_shapes = layouts
        self.projections = nn.ModuleList(nn.Sequential(nn.Linear(width, token_width), nn.GELU(), nn.Linear(token_width, token_width)) for _, width in layouts.values())
        slots = sum(count for count, _ in layouts.values())
        self.readout = nn.Sequential(nn.Linear(slots * token_width, hidden_size), nn.GELU())

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        projected = [ffn(_input_tokens(inputs, source, shape)) for (source, shape), ffn in zip(self.input_shapes.items(), self.projections)]
        batch = torch.broadcast_shapes(*(tokens.shape[:-2] for tokens in projected))
        tokens = torch.cat([t.expand(*batch, -1, -1) for t in projected], dim=-2)
        attended, _ = self.model(tokens, tokens, tokens, need_weights=False)
        hidden = self.readout(attended.flatten(-2))
        candidates, hidden = self._unfuse(hidden)
        outputs = self._gate_outputs(candidates, inputs)
        self.hidden = hidden
        return outputs


class TextDecoder(GeneralDecoderCognition):
    def __init__(self, name: str, interval: float, incoming: Mapping[str, int | tuple[int, int]], outgoing: Mapping[str, int | tuple[int, int]] | None = None, *, vocabulary: Sequence[str], token_width: int = 64, heads: int = 4, hidden_size: int = 64, text_port: str = "text"):
        if not isinstance(text_port, str) or not text_port or text_port.startswith("HIDDEN_"):
            raise ValueError("text_port must be a nonempty, ordinary output name.")
        if isinstance(vocabulary, str) or not vocabulary or any(not isinstance(piece, str) or not piece for piece in vocabulary):
            raise ValueError("Supply a sequence of nonempty text pieces. The decoder adds its own empty class.")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary pieces must be unique.")

        self.readout_ports = (text_port,)
        super().__init__(name, interval, incoming, outgoing, token_width=token_width, heads=heads, hidden_size=hidden_size)
        self.vocabulary = tuple(vocabulary)
        self.empty_id = len(self.vocabulary)
        self.text_port = text_port
        self.classifier = nn.Linear(hidden_size, self.empty_id + 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = super().forward(inputs)
        outputs[self.text_port] = self.classifier(self.hidden)
        return outputs

    def decode(self, logits: torch.Tensor) -> str | tuple[str, ...]:
        """Greedy text for one tick. A batch retains one string per sample, including blanks."""
        if logits.ndim not in (1, 2) or logits.size(-1) != self.empty_id + 1:
            raise ValueError("Expected one vocabulary-logit vector per sample, including the empty class.")
        ids = logits.argmax(dim=-1).reshape(-1).tolist()
        pieces = tuple("" if index == self.empty_id else self.vocabulary[index] for index in ids)
        return pieces[0] if logits.ndim == 1 else pieces

    def external_output(self, target: str):
        if target != self.text_port:
            return super().external_output(target)
        pieces = self.decode(self.y[target])
        return pieces if any(pieces) else None
