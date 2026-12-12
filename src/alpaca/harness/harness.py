from collections.abc import Mapping, Sequence
from inspect import isawaitable
from pathlib import Path
import asyncio
import copy

import torch

from ..moc import MoC, MoCManager
from ..moc.channels import InputChannel, OutputChannel, OutputValue
from ..oalpaca import InferenceShell

from abc import ABC,abstractmethod


class Plugin(ABC):
    """Declare model inputs provided by the plugin and model outputs it consumes."""

    def __init__(self, inputs: Sequence[InputChannel] = (), outputs: Sequence[OutputChannel] = ()) -> None:
        super().__init__()
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        if not self.inputs and not self.outputs:
            raise ValueError("A plugin must declare at least one channel.")
        if any(not isinstance(channel, InputChannel) for channel in self.inputs):
            raise TypeError("Plugin inputs must be InputChannel declarations.")
        if any(not isinstance(channel, OutputChannel) for channel in self.outputs):
            raise TypeError("Plugin outputs must be OutputChannel declarations.")
        names = [channel.name for channel in (*self.inputs, *self.outputs)]
        if len(set(names)) != len(names):
            raise ValueError("Plugin channel names must be unique.")

    @abstractmethod
    def provide_input(self, name: str) -> torch.Tensor:
        pass

    @abstractmethod
    def handle_output(self, name: str, value: OutputValue) -> None:
        pass


class Harness:
    def __init__(self) -> None:
        self.models: dict[str, InferenceShell] = {}
        self.plugins: dict[str, dict[str, Plugin]] = {}
        self._plugin_routes: dict[str, dict[str, dict[str, str]]] = {}
        self._relay_tasks: dict[tuple[str, int], list[asyncio.Task]] = {}

    def add_model(self, path: str | Path, tshell: str, graph: MoC):
        """Adds model to inference shell."""
        if type(path) is not str:
            path_name = str(path)
        else:
            path_name = copy.copy(path)
            path = Path(path_name)
        self.models[tshell] = InferenceShell(MoCManager(graph), Path(path).with_suffix(".sessions"))
        self.plugins[tshell] = {}
        self._plugin_routes[tshell] = {}
        try:
            self.models[tshell].load_model(path_name)
        except Exception as error:
            print(error)
            del self.models[tshell]
            del self.plugins[tshell]
            del self._plugin_routes[tshell]

    def make_session(self, tshell: str, name: str):
        try:
            return self.models[tshell].create_session(name)
        except Exception as error:
            print(error)

    @staticmethod
    def _has_running_sessions(shell: InferenceShell) -> bool:
        return any(session.running for session in shell.live_sessions.values())

    def add_plugin(self, tshell: str, name: str, plugin: Plugin, connections: Mapping[str, str]) -> None:
        """Route plugin-local channel names to channels on a model shell."""
        shell = self.models.get(tshell)
        if shell is None:
            raise ValueError(f"Inference shell {tshell!r} does not exist.")
        if not isinstance(plugin, Plugin):
            raise TypeError("plugin must be a Plugin instance.")
        if self._has_running_sessions(shell):
            raise RuntimeError("Stop sessions before changing plugins.")
        plugins = self.plugins.setdefault(tshell, {})
        if name in plugins:
            raise ValueError(f"Plugin {name!r} is already attached to {tshell!r}.")

        declarations = {channel.name: channel for channel in (*plugin.inputs, *plugin.outputs)}
        routes = dict(connections)
        if routes.keys() != declarations.keys():
            raise ValueError("Connections must map every declared plugin channel exactly once.")

        used_channels = {
            model_channel
            for binding in self._plugin_routes.get(tshell, {}).values()
            for model_channel in binding.values()
        }
        for plugin_channel, model_channel in routes.items():
            declaration = declarations[plugin_channel]
            channel = shell.channels.get(model_channel)
            if channel is None:
                raise ValueError(f"Model channel {model_channel!r} does not exist.")
            target = channel.declaration
            if isinstance(declaration, InputChannel):
                if not isinstance(target, InputChannel):
                    raise ValueError(f"Plugin input {plugin_channel!r} requires a model input channel.")
                if declaration.shape != target.shape or declaration.rate_hz != target.rate_hz:
                    raise ValueError(f"Plugin input {plugin_channel!r} is incompatible with {model_channel!r}.")
            elif not isinstance(target, OutputChannel):
                raise ValueError(f"Plugin output {plugin_channel!r} requires a model output channel.")
            if model_channel in used_channels:
                raise ValueError(f"Model channel {model_channel!r} already has a plugin.")
            used_channels.add(model_channel)

        plugins[name] = plugin
        self._plugin_routes.setdefault(tshell, {})[name] = routes

    def remove_plugin(self, tshell: str, name: str) -> None:
        shell = self.models.get(tshell)
        if shell is None:
            return
        if self._has_running_sessions(shell):
            raise RuntimeError("Stop sessions before changing plugins.")
        self.plugins.get(tshell, {}).pop(name, None)
        self._plugin_routes.get(tshell, {}).pop(name, None)

    @staticmethod
    def _validate_input(channel: InputChannel, value: torch.Tensor) -> None:
        if not isinstance(value, torch.Tensor) or value.shape != channel.shape:
            shape = getattr(value, "shape", None)
            raise ValueError(f"Plugin input {channel.name!r} requires a tensor of shape {channel.shape}, got {shape}.")

    async def _relay_input(self, plugin: Plugin, channel: InputChannel, shell: InferenceShell, model_channel: str) -> None:
        while True:
            value = plugin.provide_input(channel.name)
            if isawaitable(value):
                value = await value
            self._validate_input(channel, value)
            await shell.send(model_channel, value)

    async def _relay_output(self, plugin: Plugin, channel: OutputChannel, shell: InferenceShell, model_channel: str) -> None:
        while True:
            value = await shell.receive(model_channel)
            result = plugin.handle_output(channel.name, value)
            if isawaitable(result):
                await result

    def _start_relays(self, tshell: str, session_id: int, shell: InferenceShell) -> None:
        tasks = []
        for name, plugin in self.plugins.get(tshell, {}).items():
            declarations = {channel.name: channel for channel in (*plugin.inputs, *plugin.outputs)}
            for plugin_channel, model_channel in self._plugin_routes[tshell][name].items():
                declaration = declarations[plugin_channel]
                if isinstance(declaration, InputChannel):
                    relay = self._relay_input(plugin, declaration, shell, model_channel)
                else:
                    relay = self._relay_output(plugin, declaration, shell, model_channel)
                tasks.append(asyncio.create_task(relay, name=f"{tshell}:{session_id}:{name}:{plugin_channel}"))
        self._relay_tasks[(tshell, session_id)] = tasks

    async def _stop_relays(self, tshell: str, session_id: int) -> None:
        tasks = self._relay_tasks.pop((tshell, session_id), [])
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_session(self, tshell: str, session_id: int):
        shell = self.models.get(tshell)
        if shell is not None:
            shell.start_channels()
            await shell.start(session_id)
            self._start_relays(tshell, session_id, shell)

    async def stop_session(self, tshell: str, session_id: int):
        shell = self.models.get(tshell)
        if shell is None:
            return
        session = shell.live_sessions.get(session_id)
        if session is not None and session.running:
            await self._stop_relays(tshell, session_id)
            try:
                await shell.stop(session_id)
            finally:
                if not self._has_running_sessions(shell):
                    shell.stop_channels()
