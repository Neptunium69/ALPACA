import asyncio
from collections.abc import Awaitable, Callable, Mapping
from .channels import InputChannel, OutputChannel, OutputSample
from .moc import MoC
from .memory import Memory
from .cognition import Cognition
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from contextlib import nullcontext
from zipfile import ZIP_STORED, ZipFile
from datetime import datetime
import shutil

_EDGE_BUFFERS = ("edge_index", "edge_proximity", "initial_edge_weight", "edge_weight_state")
_STATIC_MEMORY_PARAMETERS = ("static_neuron_weight", "static_neuron_bias")


def _part_tensors(component, memory_part):
    if not isinstance(component, Memory):
        return {} if memory_part else dict(component.named_parameters())
    if not memory_part:
        return {name: getattr(component, name) for name in ("positions", *_STATIC_MEMORY_PARAMETERS)}
    values = dict(component.named_parameters())
    for name in ("positions", *_STATIC_MEMORY_PARAMETERS):
        del values[name]
    values.update({name: getattr(component, name) for name in (*_EDGE_BUFFERS, "neuron_weight_state")})
    return values


def _restore_graph_flags(memory, state, flags):
    if not isinstance(flags, dict) or flags.keys() != memory.get_extra_state().keys() or any(type(v) is not bool for v in flags.values()):
        raise ValueError(f"Invalid memory graph flags for {memory.name}.")
    edges = state["edge_index"]
    if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
        raise ValueError(f"Invalid edge index for {memory.name}.")
    if edges.numel() and (edges.min() < 0 or edges.max() >= memory.positions.size(0)):
        raise ValueError(f"Edge index outside the neuron range for {memory.name}.")
    if any(state[key].shape != (edges.size(1),) for key in _EDGE_BUFFERS[1:]):
        raise ValueError(f"Edge weights must match the connection count for {memory.name}.")
    state["_extra_state"] = flags


class MoCManager:
    def __init__(self, model: MoC | None = None):
        self.model = model
        self.output_port: asyncio.Queue[OutputSample] = asyncio.Queue(maxsize=64)

    @property
    def connections(self) -> list[InputChannel | OutputChannel]:
        """External channel declarations on the currently attached graph."""
        return [] if self.model is None else [*self.model.input_channels, *self.model.output_channels]

    @property
    def model_name(self)->str:
        if self.model is None:
            raise ValueError("No model loaded yet.")
        return self.model.name

    async def run(self, sources: Mapping[str, Callable[[], Awaitable[torch.Tensor]]] | None = None):
        """Read each source at its model-declared rate and publish completed outputs in FIFO order.

        Consume samples with await output_port.get(). A full port pauses the publishing
        component until space is available. Unread samples stay available after stop().
        """
        if self.model is None:
            raise ValueError("Supply a MoC graph before running inference.")

        async def publish(channel, value):
            if isinstance(value, torch.Tensor):
                value = value.detach().clone()
            await self.output_port.put(OutputSample(channel, value))

        await self.model.run(sources=sources, on_output=publish, inference=True)

    async def stop(self):
        """Signal shutdown. Await the run task to join all channel and model workers."""
        if self.model is not None:
            await self.model.stop()

    def export_weights(self, path:str):
        if self.model is None:
            raise ValueError("No model loaded yet.")
        weights = {}

        for component_name, component in self.model._models.items():
            for name, parameter in _part_tensors(component, False).items():
                key = f"{component_name}.{name}"
                weights[key] = parameter.detach().to("cpu", copy=True).contiguous()

        save_file(weights, path, metadata={"format": "alpaca.wp.v1"})

    def export_memory(self, path: str):
        if self.model is None:
            raise ValueError("No model loaded yet.")
        tensors = {}
        graph_flags = {}
        for name, memory in self.model._models.items():
            if not isinstance(memory, Memory):
                continue

            for key, value in _part_tensors(memory, True).items():
                if (key == "neuron_weight_state" and value.ndim == memory.initial_neuron_weight.ndim + 1) or (key == "edge_weight_state" and value.ndim == 2):
                    value = value[0]
                tensors[f"{name}.{key}"] = value.detach().to("cpu", copy=True).contiguous()

            graph_flags[name] = memory.get_extra_state()

        if not graph_flags:
            raise ValueError("This MoC has no Memory component.")

        save_file(tensors, path, metadata={
            "format": "alpaca.mem.v1",
            "graph_flags": json.dumps(graph_flags),
        })

    def export_model(self, path: str, delete_temp: bool):
        if self.model is None:
            raise ValueError("Model does not exist.")
        archive_path = Path(path)
        if archive_path.suffix.lower() != ".moc":
            raise ValueError("Path must be a .moc file.")
        prefix = f"{archive_path.stem}_{datetime.now():%H%M%S}_"
        staging = TemporaryDirectory(prefix=prefix) if delete_temp else nullcontext(mkdtemp(prefix=prefix, dir="."))
        with staging as directory:
            root = Path(directory)
            weights = root / "weights.safetensors"
            memory = root / "memory.safetensors"
            self.export_weights(str(weights))
            self.export_memory(str(memory))
            manifest = {
                "format": "alpaca.moc.v1",
                "weights": weights.name,
                "memory": memory.name,
            }
            with ZipFile(path, "x", compression=ZIP_STORED) as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
                archive.write(weights, arcname=weights.name)
                archive.write(memory, arcname=memory.name)

    def _read_part(self, path, *, memory_part):
        if self.model is None:
            raise ValueError("Supply a matching MoC graph before loading weights.")
        if self.model._running:
            raise RuntimeError("Stop MoC before loading weights.")

        expected_format = "alpaca.mem.v1" if memory_part else "alpaca.wp.v1"
        states = {}
        with safe_open(path, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            if metadata.get("format") != expected_format:
                raise ValueError(f"Expected {expected_format} in {path}.")
            keys = set(source.keys())
            for name, component in self.model._models.items():
                targets = _part_tensors(component, memory_part)
                if not targets:
                    continue
                state = {}
                for key, target in targets.items():
                    full_key = f"{name}.{key}"
                    if full_key not in keys:
                        raise ValueError(f"Missing tensor {full_key}.")
                    keys.remove(full_key)
                    value = source.get_tensor(full_key)
                    if memory_part and key in {"neuron_weight_state", "edge_weight_state"} and value.ndim == target.ndim + 1:
                        value = value[0]
                    if memory_part and key in _EDGE_BUFFERS:
                        value = value.to(dtype=target.dtype) if key != "edge_index" else value
                    elif torch.nn.parameter.is_lazy(target):
                        if not isinstance(component, Cognition):
                            raise ValueError(f"Unexpected lazy parameter {full_key}.")
                        if key.startswith("_gates.") and ".context_projection." in key:
                            _, peer_name, _, parameter = key.split(".")
                            if any(ch.component == name and ch.name == peer_name for ch in self.model.output_channels):
                                peer_width = 0
                            else:
                                peer = self.model._models[peer_name]
                                peer_width = peer.context.numel() if isinstance(peer, Memory) else peer.hidden.shape[-1]
                            width = component.shape[peer_name]
                            shape = (width, component.hidden.shape[-1] + peer_width) if parameter == "weight" else (width,)
                            if value.shape != shape:
                                raise ValueError(f"Incompatible lazy projection {full_key}.")
                    elif value.shape != target.shape:
                        raise ValueError(f"Shape mismatch for {full_key}: expected {tuple(target.shape)}, got {tuple(value.shape)}.")
                    state[key] = value
                states[name] = state
            if keys:
                raise ValueError(f"Unexpected tensors: {sorted(keys)}")
            if memory_part:
                flags = json.loads(metadata.get("graph_flags", "null"))
                if not isinstance(flags, dict) or flags.keys() != states.keys():
                    raise ValueError("Memory graph flags must match the memory components.")
                for name, state in states.items():
                    _restore_graph_flags(self.model._models[name], state, flags[name])
        return states

    def _apply_parts(self, *parts):
        if self.model is None:
            raise ValueError("Supply a matching MoC graph before loading weights.")
        for name, component in self.model._models.items():
            state = {}
            for part in parts:
                state.update(part.get(name, {}))
            if state:
                # Each part intentionally omits transient state and the other part's tensors.
                component.load_state_dict(state, strict=False)

    def load_weight(self, path: str | Path) -> None:
        """Restore cognition parameters, memory positions and static neuron weights from export_weights."""
        self._apply_parts(self._read_part(path, memory_part=False))

    def load_memory(self, path: str | Path) -> None:
        """Restore Memory parameters, directed connections, plastic weights and graph flags."""
        self._apply_parts(self._read_part(path, memory_part=True))

    def load_model(self, path: str | Path) -> MoC:
        """Restore both parts of a v1 archive into the supplied graph."""
        if self.model is None:
            raise ValueError("Supply a matching MoC graph before loading a v1 archive.")
        if Path(path).suffix.lower() != ".moc":
            raise ValueError("Path must be a .moc file.")
        with ZipFile(path) as archive, TemporaryDirectory() as staging:
            manifest = json.loads(archive.read("manifest.json"))
            if not isinstance(manifest, dict) or manifest.get("format") != "alpaca.moc.v1":
                raise ValueError("Expected an alpaca.moc.v1 manifest.")
            parts = []
            for role in ("weights", "memory"):
                member = manifest.get(role)
                if not isinstance(member, str) or archive.namelist().count(member) != 1:
                    raise ValueError(f"Expected one archive member for {role}.")
                local_path = Path(staging) / role
                with archive.open(member) as source, local_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                parts.append(self._read_part(local_path, memory_part=role == "memory"))
            self._apply_parts(*parts)
        return self.model
