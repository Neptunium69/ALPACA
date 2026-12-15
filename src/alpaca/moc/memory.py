import asyncio
from inspect import isawaitable
from .channels import _worker_step
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import cast
import torch
from torch import nn
from torch.nn import functional as F


class _PlasticityController(nn.Module):
    def __init__(self, hidden_width: int) -> None:
        super().__init__()
        output_layer = nn.Linear(hidden_width, 2)
        self.network = nn.Sequential(nn.Linear(4, hidden_width),nn.Tanh(),output_layer)
        nn.init.zeros_(output_layer.weight)
        with torch.no_grad():
            output_layer.bias.copy_(output_layer.bias.new_tensor([-4.0, 4.0]))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gates = torch.sigmoid(self.network(features))
        return gates[..., 0], gates[..., 1]


class Memory(nn.Module):
    """Distributed token memory with a sparse graph and learned local plasticity."""

    inputs_tokens = True
    outputs_tokens = True

    def __init__(self,high: float,low: float,dims: int,size: int,device,interval: float,shape: Mapping[str, int | tuple[int, int]],name: str,*,connection_radius: float | None = None,token_slots: int = 1,embedding_dims: int | None = None,plasticity_rate: float = 0.01,plasticity_hidden: int = 32,weight_clip: float = 1.0,dtype: torch.dtype | None = None,s: int = 1,m: int = 1,output_ports: Sequence[str] | None = None) -> None:
        super().__init__()
        if high <= low:
            raise ValueError("Position bounds must be finite and high must exceed low.")
        if dims <= 0 or size <= 0:
            raise ValueError("Spatial dimensions and neuron count must be positive.")
        if s <= 0 or m <= 0:
            raise ValueError("Static and memory depths must be positive.")
        if embedding_dims is None:
            embedding_dims = dims
        if embedding_dims <= 0 or token_slots <= 0:
            raise ValueError("Token slots and embedding dimensions must be positive.")
        if connection_radius is None:
            connection_radius = 0.3 * (high - low)
        if not math.isfinite(connection_radius) or connection_radius <= 0:
            raise ValueError("Connection radius must be finite and positive.")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Interval must be finite and positive.")
        if not math.isfinite(plasticity_rate) or plasticity_rate < 0:
            raise ValueError("Plasticity rate must be finite and non-negative.")
        if plasticity_hidden <= 0:
            raise ValueError("Plasticity hidden width must be a positive integer.")
        if not math.isfinite(weight_clip) or weight_clip <= 0:
            raise ValueError("Weight clip must be finite and positive.")
        if dtype is None:
            dtype = torch.get_default_dtype()
        if not dtype.is_floating_point:
            raise ValueError("Memory state requires a floating-point dtype.")

        self.name = name
        self.interval = interval
        self.connection_radius = connection_radius
        self.token_slots = token_slots
        self.embedding_dims = embedding_dims
        self.s = s
        self.m = m
        self.plasticity_rate = plasticity_rate
        self.weight_clip = weight_clip
        self.plasticity_enabled = True
        self.entry: dict[str, torch.Tensor] = {}
        self._running = False
        self._structure_finalized = False
        self._graph_initialized = False

        self.positions = nn.Parameter(torch.rand(size, dims, device=device, dtype=dtype) * (high - low) + low)
        weight_scale = 0.2 / math.sqrt(embedding_dims)
        self.static_neuron_weight = nn.Parameter(weight_scale * torch.randn(s, size, embedding_dims, embedding_dims, device=device, dtype=dtype))
        self.static_neuron_bias = nn.Parameter(torch.zeros(s, size, embedding_dims, device=device, dtype=dtype))
        self.initial_neuron_weight = nn.Parameter(weight_scale * torch.randn(m, size, embedding_dims, embedding_dims, device=device, dtype=dtype))
        self.neuron_bias = nn.Parameter(torch.zeros(m, size, embedding_dims, device=device, dtype=dtype))
        self.send_weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.receive_weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.external_write = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.read_weight = nn.Parameter(torch.full((size,), 1 / size, device=device, dtype=dtype))
        self.edge_weight_init = nn.Parameter(torch.full((), 0.1, device=device, dtype=dtype))
        self.activity_norm = nn.LayerNorm(embedding_dims, device=device, dtype=dtype)
        self.neuron_plasticity = _PlasticityController(plasticity_hidden)
        self.edge_plasticity = _PlasticityController(plasticity_hidden)
        self.neuron_plasticity.to(device=device, dtype=dtype)
        self.edge_plasticity.to(device=device, dtype=dtype)
        self.neuron_plasticity.requires_grad_(False)
        self.edge_plasticity.requires_grad_(False)
        for parameter in (self.initial_neuron_weight, self.neuron_bias, self.send_weight, self.receive_weight, self.edge_weight_init):
            parameter.requires_grad_(False)

        self.register_buffer("token_state", torch.zeros(size, token_slots, embedding_dims, device=device, dtype=dtype))
        self.register_buffer("neuron_weight_state", self.initial_neuron_weight.detach().clone())
        self.register_buffer("edge_index", torch.empty(2, 0, device=device, dtype=torch.long))
        self.register_buffer("edge_proximity", torch.empty(0, device=device, dtype=dtype))
        self.register_buffer("initial_edge_weight", torch.empty(0, device=device, dtype=dtype))
        self.register_buffer("edge_weight_state", torch.empty(0, device=device, dtype=dtype))
        self.register_buffer("context", torch.zeros(token_slots, embedding_dims, device=device, dtype=dtype), persistent=False)

        self.token_encoders = nn.ModuleDict()
        self.token_decoders = nn.ModuleDict()
        self.shape: dict[str, int] = {}
        self.token_shapes: dict[str, tuple[int, int]] = {}
        self.y: dict[str, torch.Tensor] = {}
        self.set_ports(shape, output_ports=output_ports)

    @property
    def channels(self) -> int:
        return len(self.shape)

    @property
    def structure_finalized(self) -> bool:
        return self._structure_finalized

    def token_shape(self, name: str) -> tuple[int, int]:
        return self.token_shapes[name]

    def set_ports(self, shape: Mapping[str, int | tuple[int, int]], *, output_ports: Sequence[str] | None = None) -> None:
        """Configure source encoders and an optional subset of destination decoders."""
        if self._running:
            raise RuntimeError("Stop Memory before changing its token interfaces.")
        token_shapes: dict[str, tuple[int, int]] = {}
        for key, layout in shape.items():
            if not isinstance(key, str) or not key or "." in key:
                raise ValueError("Port names must be non-empty strings without dots.")
            if type(layout) is int:
                if layout <= 0:
                    raise ValueError("Port widths must be positive integers.")
                token_shape = (1, layout)
            elif isinstance(layout, tuple) and len(layout) == 2:
                if any(type(value) is not int or value <= 0 for value in layout):
                    raise ValueError("Token shapes must contain positive integers.")
                token_shape = layout
            else:
                raise ValueError("shape must map cognition names to widths or (token slots, token width).")
            token_shapes[key] = token_shape
        output_names = tuple(token_shapes) if output_ports is None else tuple(output_ports)
        if len(set(output_names)) != len(output_names):
            raise ValueError("Memory output ports must be unique.")
        unknown_outputs = set(output_names).difference(token_shapes)
        if unknown_outputs:
            raise ValueError(f"Unknown memory output ports: {sorted(unknown_outputs)}")
        output_token_shapes = {key: token_shapes[key] for key in output_names}
        if token_shapes == self.token_shapes and output_token_shapes == getattr(self, "output_token_shapes", None):
            return

        encoders = nn.ModuleDict()
        decoders = nn.ModuleDict()
        output_width = self.token_slots * self.embedding_dims
        for key, token_shape in token_shapes.items():
            width = token_shape[0] * token_shape[1]
            if key in self.token_shapes and self.token_shapes[key] == token_shape:
                encoders[key] = self.token_encoders[key]
            else:
                encoders[key] = nn.Linear(width, output_width, device=self.positions.device, dtype=self.positions.dtype)
        for key, token_shape in output_token_shapes.items():
            width = token_shape[0] * token_shape[1]
            if key in self.token_decoders and self.token_shapes[key] == token_shape:
                decoders[key] = self.token_decoders[key]
            else:
                decoders[key] = nn.Linear(output_width, width, device=self.positions.device, dtype=self.positions.dtype)
        self.token_encoders = encoders
        self.token_decoders = decoders
        self.token_shapes = token_shapes
        self.output_token_shapes = output_token_shapes
        self.shape = {key: token_shape[0] * token_shape[1] for key, token_shape in output_token_shapes.items()}
        self.y = {key: self.positions.new_zeros(token_shape) for key, token_shape in output_token_shapes.items()}

    def add_gates(self, gates: Mapping[str, int | tuple[int, int]], *, heads: int = 1):
        """Does not replace all gates."""
        if self._running:
            raise RuntimeError("Stop Memory before changing its token interfaces.")
        token_shapes: dict[str, tuple[int, int]] = {}
        for key, layout in gates.items():
            if not isinstance(key, str) or not key or "." in key:
                raise ValueError("Port names must be non-empty strings without dots.")
            if type(layout) is int:
                if layout <= 0:
                    raise ValueError("Port widths must be positive integers.")
                token_shape = (1, layout)
            elif isinstance(layout, tuple) and len(layout) == 2:
                if any(type(value) is not int or value <= 0 for value in layout):
                    raise ValueError("Token shapes must contain positive integers.")
                token_shape = layout
            else:
                raise ValueError("shape must map cognition names to widths or (token slots, token width).")
            token_shapes[key] = token_shape

        encoders = nn.ModuleDict()
        decoders = nn.ModuleDict()
        output_width = self.token_slots * self.embedding_dims
        for key, token_shape in token_shapes.items():
            width = token_shape[0] * token_shape[1]
            if key in self.token_shapes and self.token_shapes[key] == token_shape:
                encoders[key] = self.token_encoders[key]
            else:
                encoders[key] = nn.Linear(width, output_width, device=self.positions.device, dtype=self.positions.dtype)
            if key in self.token_decoders and self.token_shapes.get(key) == token_shape:
                decoders[key] = self.token_decoders[key]
            else:
                decoders[key] = nn.Linear(output_width, width, device=self.positions.device, dtype=self.positions.dtype)
        for key,encoder in encoders.items():
            self.token_encoders[key] = encoder
        for key,decoder in decoders.items():
            self.token_decoders[key] = decoder
        for key,shape in token_shapes.items():
            self.token_shapes[key] = shape
            self.output_token_shapes[key] = shape
        for key, token_shape in token_shapes.items():
            self.shape[key]=token_shape[0] * token_shape[1]
        for key, token_shape in token_shapes.items():
            self.y[key]=self.positions.new_zeros(token_shape)

    def train(self, mode: bool = True):
        if self.training != mode and not self._structure_finalized:
            self._graph_initialized = False
        super().train(mode)
        for parameter in (self.positions, self.static_neuron_weight, self.static_neuron_bias):
            parameter.requires_grad_(mode and not self._structure_finalized)
            if not mode:
                parameter.grad = None
        return self

    @torch.no_grad()
    def _neighbor_pairs(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        extent = positions.amax(dim=0) - positions.amin(dim=0)
        axis = int(extent.argmax().item())
        coordinates, order = positions[:, axis].sort()
        rows = torch.arange(positions.size(0), device=positions.device)
        ends = torch.searchsorted(coordinates, coordinates + self.connection_radius, right=True)
        counts = ends - rows - 1
        offsets = counts.cumsum(dim=0)
        starts = offsets - counts

        sources: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        batch_size = 65536
        candidate_count = int(offsets[-1].item())
        for start in range(0, candidate_count, batch_size):
            candidates = torch.arange(start, min(start + batch_size, candidate_count), device=positions.device)
            row = torch.searchsorted(offsets, candidates, right=True)
            col = row + 1 + candidates - starts[row]
            source, target = order[row], order[col]
            delta = (positions[source] - positions[target]) / self.connection_radius
            connected = delta.square().sum(dim=-1) <= 1
            sources.append(source[connected])
            targets.append(target[connected])
        if not sources:
            return order[:0], order[:0]
        return torch.cat(sources), torch.cat(targets)

    @torch.no_grad()
    def _directed_edges(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first, second = self._neighbor_pairs(positions)
        source = torch.cat((first, second))
        target = torch.cat((second, first))
        if source.numel() == 0:
            return source, target
        order = (source * self.positions.size(0) + target).argsort()
        return source[order], target[order]

    def _install_graph(self, source: torch.Tensor, target: torch.Tensor, positions: torch.Tensor) -> None:
        previous_index = self.edge_index
        previous_state = self.edge_weight_state
        initial = self.edge_weight_init.expand(source.numel()).contiguous()
        if previous_index.size(1) and previous_state.shape[-1] == previous_index.size(1):
            previous_keys = previous_index[0] * self.positions.size(0) + previous_index[1]
            keys = source * self.positions.size(0) + target
            locations = torch.searchsorted(previous_keys, keys)
            in_bounds = locations < previous_keys.numel()
            safe_locations = locations.clamp(max=previous_keys.numel() - 1)
            matched = in_bounds & (previous_keys[safe_locations] == keys)
            previous = previous_state[:, safe_locations] if previous_state.ndim == 2 else previous_state[safe_locations]
            state = torch.where(matched, previous, initial)
        else:
            state = initial.unsqueeze(0).expand(previous_state.size(0), -1).clone() if previous_state.ndim == 2 else initial.clone()

        delta = (positions[source] - positions[target]) / self.connection_radius
        self.edge_index = torch.stack((source, target))
        self.edge_proximity = torch.exp(-0.5 * delta.square().sum(dim=-1))
        self.initial_edge_weight = initial
        self.edge_weight_state = state
        self._graph_initialized = True

    def _prepare_graph(self) -> None:
        if (self.training and not self._structure_finalized) or not self._graph_initialized:
            source, target = self._directed_edges(self.positions)
            self._install_graph(source, target, self.positions)

    def finalize_structure(self) -> None:
        """Freeze positions and compile stable directed edges for deployment."""
        if self._running:
            raise RuntimeError("Stop Memory before finalizing its structure.")
        self.eval()
        source, target = self._directed_edges(self.positions)
        self._install_graph(source, target, self.positions)
        self.edge_proximity = self.edge_proximity.detach().clone()
        self.initial_edge_weight = self.initial_edge_weight.detach().clone()
        self.edge_weight_state = self.edge_weight_state.detach().clone()
        self.neuron_weight_state = self.neuron_weight_state.detach().clone()
        self.token_state = self.token_state.detach().clone()
        self._structure_finalized = True
        self.positions.requires_grad_(False)
        self.positions.grad = None

    def _fuse(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        unknown = set(inputs).difference(self.token_shapes)
        if unknown:
            raise ValueError(f"Unknown memory input sources: {sorted(unknown)}")
        batch_size = max((data.size(0) for data in inputs.values() if data.ndim == 3), default=0)
        fused = self.positions.new_zeros((batch_size, self.token_slots, self.embedding_dims) if batch_size else (self.token_slots, self.embedding_dims))
        for key, encoder in self.token_encoders.items():
            if key not in inputs:
                continue
            data = inputs[key]
            if not isinstance(data, torch.Tensor):
                raise TypeError(f"Input {key!r} must be a tensor.")
            token_shape = self.token_shapes[key]
            width = token_shape[0] * token_shape[1]
            data = data.to(device=self.positions.device, dtype=self.positions.dtype)
            if data.ndim == 3 and data.shape[-2:] == token_shape:
                encoded = encoder(data.reshape(data.size(0), -1)).reshape(data.size(0), self.token_slots, self.embedding_dims)
                if data.size(0) == 1 and batch_size > 1:
                    encoded = encoded.expand(batch_size, -1, -1)
            else:
                if data.shape == token_shape:
                    pass
                elif data.numel() == width:
                    data = data.reshape(token_shape)
                elif data.numel() == token_shape[1]:
                    data = data.unsqueeze(0).expand(token_shape)
                else:
                    raise ValueError(f"Input {key!r} must have shape {token_shape} or flat width {width}.")
                encoded = encoder(data.reshape(-1)).reshape(self.token_slots, self.embedding_dims)
            fused = fused + encoded
        return fused

    def _common_tokens(self, inputs: torch.Tensor) -> torch.Tensor:
        width = self.token_slots * self.embedding_dims
        if inputs.ndim in (1, 2) and inputs.shape[-1] == width:
            inputs = inputs.reshape(*inputs.shape[:-1], self.token_slots, self.embedding_dims)
        elif inputs.shape[-2:] != (self.token_slots, self.embedding_dims):
            raise ValueError(f"Encoded memory input must have shape [..., {self.token_slots}, {self.embedding_dims}] or flat width {width}.")
        return inputs.to(device=self.positions.device, dtype=self.positions.dtype)

    def _modulation(self, value: float | torch.Tensor, count: int) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            tensor = cast(torch.Tensor, value)
            tensor = tensor.to(device=self.positions.device, dtype=self.positions.dtype)
            if tensor.numel() == 1:
                return tensor.reshape(()).expand(count)
            if tensor.shape != (count,):
                raise ValueError(f"Modulation must be scalar or have shape {(count,)}.")
            return tensor
        if not math.isfinite(value):
            raise ValueError("Modulation must be finite.")
        return self.positions.new_full((count,), value)

    def _apply_neuron_layers(self, inputs: torch.Tensor, weights: torch.Tensor, biases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer_inputs = []
        layer_outputs = []
        for weight, bias in zip(weights, biases):
            layer_inputs.append(inputs)
            if inputs.ndim == 3:
                inputs = torch.einsum("nsd,nde->nse", inputs, weight) + bias[:, None, :]
            elif weight.ndim == 3:
                inputs = torch.einsum("bnsd,nde->bnse", inputs, weight) + bias[None, :, None, :]
            else:
                inputs = torch.einsum("bnsd,bnde->bnse", inputs, weight) + bias[None, :, None, :]
            inputs = F.gelu(inputs)
            layer_outputs.append(inputs)
        return inputs, torch.stack(layer_inputs), torch.stack(layer_outputs)

    @torch.no_grad()
    def _update_neuron_weights(self,local: torch.Tensor,message: torch.Tensor,modulation: float | torch.Tensor) -> torch.Tensor:
        batched = local.ndim == 5
        neuron_axis = 2 if batched else 1
        modulation_values = self._modulation(modulation, local.size(neuron_axis))
        if batched:
            modulation_values = modulation_values[None, None, :].expand(self.m, local.size(1), -1)
        else:
            modulation_values = modulation_values[None, :].expand(self.m, -1)
        features = torch.stack((local.mean(dim=(-2, -1)),message.mean(dim=(-2, -1)),(local - message).abs().mean(dim=(-2, -1)),modulation_values),dim=-1)
        write, retain = self.neuron_plasticity(features)
        if batched:
            correlation = torch.einsum("mbnsd,mbnse->bmnde", local, message) / self.token_slots
            write = write.permute(1, 0, 2)[:, :, :, None, None]
            retain = retain.permute(1, 0, 2)[:, :, :, None, None]
        else:
            correlation = torch.einsum("mnsd,mnse->mnde", local, message) / self.token_slots
            write = write[:, :, None, None]
            retain = retain[:, :, None, None]
        norm = correlation.square().sum(dim=(-2, -1), keepdim=True).sqrt()
        correlation = correlation / norm.clamp_min(torch.finfo(correlation.dtype).eps)
        updated = (retain * self.neuron_weight_state+ (1 - retain) * self.initial_neuron_weight+ self.plasticity_rate * write * correlation)
        return updated.clamp(-self.weight_clip, self.weight_clip)

    @torch.no_grad()
    def _update_edge_weights(self,message: torch.Tensor,activity: torch.Tensor,modulation: float | torch.Tensor) -> torch.Tensor:
        source, target = self.edge_index
        if source.numel() == 0:
            return self.edge_weight_state
        if message.ndim == 4:
            pre = message[:, source].flatten(start_dim=-2)
            post = activity[:, target].flatten(start_dim=-2)
            modulation_values = self._modulation(modulation, source.numel())[None, :].expand(message.size(0), -1)
        else:
            pre = message[source].flatten(start_dim=-2)
            post = activity[target].flatten(start_dim=-2)
            modulation_values = self._modulation(modulation, source.numel())
        features = torch.stack((pre.mean(dim=-1),post.mean(dim=-1),(pre - post).abs().mean(dim=-1),modulation_values),dim=-1,)
        write, retain = self.edge_plasticity(features)
        numerator = (pre * post).sum(dim=-1)
        denominator = pre.norm(dim=-1) * post.norm(dim=-1)
        correlation = numerator / denominator.clamp_min(torch.finfo(pre.dtype).eps)
        updated = (retain * self.edge_weight_state+ (1 - retain) * self.initial_edge_weight+ self.plasticity_rate * write * correlation)
        return updated.clamp(-self.weight_clip, self.weight_clip)

    def step(self, inputs: Mapping[str, torch.Tensor] | torch.Tensor, dt: float = 0.001, *, modulation: float | torch.Tensor = 0.0) -> dict[str, torch.Tensor]:
        if isinstance(inputs, Mapping):
            inputs = {name: value for name, value in inputs.items() if not name.startswith("HIDDEN_")}
            batched = self.token_state.ndim == 4 or any(value.ndim == 3 for value in inputs.values())
        else:
            batched = self.token_state.ndim == 4 or inputs.ndim == 3
        if not batched:
            return self._step_impl(inputs, dt, modulation=modulation)
        batch_size = self.token_state.size(0) if self.token_state.ndim == 4 else next(value.size(0) for value in inputs.values() if value.ndim == 3) if isinstance(inputs, Mapping) else inputs.size(0)
        static_buffers = dict(self.named_buffers())
        state_dims = {
            "token_state": 3,
            "neuron_weight_state": self.initial_neuron_weight.ndim,
            "edge_weight_state": 1,
            "context": 2,
        }
        for key, dims in state_dims.items():
            value = static_buffers[key]
            if value.ndim == dims:
                value = value.unsqueeze(0)
            if value.ndim != dims + 1 or value.size(0) not in (1, batch_size):
                raise ValueError(f"Batched memory state {key!r} has incompatible shape {tuple(value.shape)}.")
            setattr(self, key, value.expand(batch_size, *([-1] * dims)))
        return self._step_impl(inputs, dt=dt, modulation=modulation)

    def _step_impl(self, inputs: Mapping[str, torch.Tensor] | torch.Tensor, dt: float = 0.001, *, modulation: float | torch.Tensor = 0.0) -> dict[str, torch.Tensor]:
        """Advance one discrete memory step and return destination token tensors."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")
        external = self._fuse(inputs) if isinstance(inputs, Mapping) else self._common_tokens(inputs)
        self._prepare_graph()

        batched = self.token_state.ndim == 4
        if batched and external.ndim == 2:
            external = external.unsqueeze(0).expand(self.token_state.size(0), -1, -1)
        if batched:
            local = self.token_state + self.external_write[None, :, None, None] * external[:, None, :, :]
        else:
            local = self.token_state + self.external_write[:, None, None] * external[None, :, :]
        static_message, _, _ = self._apply_neuron_layers(local, self.static_neuron_weight, self.static_neuron_bias)
        message, memory_inputs, memory_outputs = self._apply_neuron_layers(static_message, self.neuron_weight_state, self.neuron_bias)
        source, target = self.edge_index
        strength = (self.edge_proximity* self.send_weight[source]* self.receive_weight[target]* self.edge_weight_state)
        recurrent = torch.zeros_like(local)
        if batched:
            recurrent.index_add_(1, target, strength[:, :, None, None] * message[:, source])
        else:
            recurrent.index_add_(0, target, strength[:, None, None] * message[source])
        activity = self.activity_norm(local + recurrent)

        if self.plasticity_enabled:
            neuron_weight_state = self._update_neuron_weights(memory_inputs, memory_outputs, modulation)
            edge_weight_state = self._update_edge_weights(message, activity, modulation)
        else:
            neuron_weight_state = self.neuron_weight_state
            edge_weight_state = self.edge_weight_state

        if batched:
            readout = (self.read_weight[None, :, None, None] * activity).sum(dim=1)
            outputs = {key: self.token_decoders[key](readout.reshape(readout.size(0), -1)).reshape(readout.size(0), *token_shape) for key, token_shape in self.output_token_shapes.items()}
        else:
            readout = (self.read_weight[:, None, None] * activity).sum(dim=0)
            outputs = {key: self.token_decoders[key](readout.reshape(-1)).reshape(token_shape) for key, token_shape in self.output_token_shapes.items()}
        self.token_state = activity
        self.neuron_weight_state = neuron_weight_state
        self.edge_weight_state = edge_weight_state
        self.context = readout
        self.y = outputs
        return outputs

    def forward(self,inputs: Mapping[str, torch.Tensor] | torch.Tensor,dt: float = 0.001,*,modulation: float | torch.Tensor = 0.0,) -> dict[str, torch.Tensor]:
        return self.step(inputs, dt, modulation=modulation)

    @torch.no_grad()
    def detach_state(self) -> None:
        """Stop gradient propagation through state while preserving its values."""
        self.token_state = self.token_state.detach()
        self.neuron_weight_state = self.neuron_weight_state.detach()
        self.edge_weight_state = self.edge_weight_state.detach()
        self.context = self.context.detach()
        self.y = {key: value.detach() for key, value in self.y.items()}

    @torch.no_grad()
    def reset_activity(self) -> None:
        """Clear short-term activity while retaining acquired connection weights."""
        self.token_state = torch.zeros_like(self.token_state)
        self.context = torch.zeros_like(self.context)
        self.y = {key: torch.zeros_like(value) for key, value in self.y.items()}

    @torch.no_grad()
    def reset_all(self) -> None:
        """Clear activity and restore initial neuron and edge weights."""
        self.reset_activity()
        self.neuron_weight_state = self.initial_neuron_weight.detach().clone()
        self.edge_weight_state = self.initial_edge_weight.detach().clone()

    def get_extra_state(self) -> dict[str, bool]:
        return {
            "structure_finalized": self._structure_finalized,
            "graph_initialized": self._graph_initialized,
        }

    def set_extra_state(self, state) -> None:
        self._structure_finalized = bool(state["structure_finalized"])
        self._graph_initialized = bool(state["graph_initialized"])
        trainable = self.training and not self._structure_finalized
        self.positions.requires_grad_(trainable)
        self.static_neuron_weight.requires_grad_(trainable)
        self.static_neuron_bias.requires_grad_(trainable)

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs) -> None:
        for name in ("edge_index", "edge_proximity", "initial_edge_weight", "edge_weight_state"):
            key = prefix + name
            value = state_dict.get(key)
            current = getattr(self, name)
            if value is not None and value.shape != current.shape:
                setattr(self, name, torch.empty_like(value, device=self.positions.device))
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    async def run(self, stopflag: asyncio.Event, on_step: Callable[[str], Awaitable[None] | None] | None = None, *, inference: bool = False, phase: float = 0.0, worker_lock: asyncio.Lock | None = None, autocast: torch.dtype | None = None, device_type: str = "cpu"):
        if self._running:
            raise RuntimeError("Memory is already running.")
        self._running = True
        try:
            if phase:
                try:
                    await asyncio.wait_for(stopflag.wait(), timeout=phase)
                    return
                except TimeoutError:
                    pass
            while not stopflag.is_set():
                inputs = self.entry.copy()
                if worker_lock is None:
                    await _worker_step(self.step, inputs, inference, autocast, device_type)
                else:
                    async with worker_lock:
                        if stopflag.is_set():
                            return
                        await _worker_step(self.step, inputs, inference, autocast, device_type)
                if on_step is not None:
                    publication = on_step(self.name)
                    if isawaitable(publication):
                        await publication
                try:
                    await asyncio.wait_for(stopflag.wait(), timeout=self.interval)
                except TimeoutError:
                    pass
        finally:
            self._running = False
