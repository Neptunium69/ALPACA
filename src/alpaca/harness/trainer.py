from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Mapping, Sequence
from inspect import isawaitable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from ..moc import Cognition, Memory, MoC, MoCManager
from ..moc.channels import OutputValue
from .harness import Harness, Plugin


class Environment(ABC):
    @abstractmethod
    def routes(self, session_id: int) -> Mapping[str, tuple[Plugin, Mapping[str, str]]]:
        pass

    @abstractmethod
    async def reset(self, task: Mapping[str, Any], *, seed: int, session_id: int) -> Mapping[str, Any]:
        pass

    @abstractmethod
    async def next_actions(self, session_id: int, *, tick: int) -> Mapping[str, OutputValue]:
        pass

    @abstractmethod
    async def step(self, actions: Mapping[str, OutputValue], *, tick: int, action_id: str, session_id: int) -> Mapping[str, Any]:
        """Return observations, reward, termination flags, and optional metrics."""

    async def finish(self, session_id: int) -> None:
        return None


class Algorithm(ABC):
    @abstractmethod
    def update(self, trajectories: Sequence[Mapping[str, Any]], *, graph: MoC) -> Mapping[str, float] | Awaitable[Mapping[str, float]]:
        pass


class Trainer:
    def __init__(self, environment: Environment, algorithm: Algorithm, graph: MoC, *, shell: str | None = None, checkpoint: str | Path | None = None, checkpoint_dir: str | Path | None = None, seed: int = 0, initialization_timeout: float = 30.0, tick_timeout: float | None = None) -> None:
        if initialization_timeout <= 0:
            raise ValueError("initialization_timeout must be positive.")
        if tick_timeout is not None and tick_timeout <= 0:
            raise ValueError("tick_timeout must be positive when supplied.")
        self.environment = environment
        self.algorithm = algorithm
        self.graph = graph
        self.harness = Harness()
        self.tshell = shell or graph.name
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.seed = int(seed)
        self.initialization_timeout = float(initialization_timeout)
        self.tick_timeout = tick_timeout
        self._model_loaded = False
        self._scratch_directory: TemporaryDirectory | None = None

    async def _initialize_random_graph(self) -> None:
        if not any(isinstance(component, Memory) for component in self.graph._models.values()):
            raise ValueError("A random .moc checkpoint requires at least one Memory component.")
        await self.graph.initialize(timeout=self.initialization_timeout)
        for component in self.graph._models.values():
            if isinstance(component, Memory):
                component.reset_all()

    def _attach_model(self, checkpoint: Path) -> None:
        self.harness.add_model(str(checkpoint), self.tshell, self.graph)
        if self.tshell not in self.harness.models:
            raise RuntimeError(f"Harness could not load {checkpoint}.")
        self._model_loaded = True

    async def _load_model(self, checkpoint: str | Path | None) -> None:
        if self._model_loaded:
            return
        selected = Path(checkpoint) if checkpoint is not None else self.checkpoint
        if selected is not None:
            if selected.suffix.lower() != ".moc" or not selected.is_file():
                raise ValueError(f"Checkpoint must be an existing .moc file: {selected}.")
            self._attach_model(selected)
            return
        await self._initialize_random_graph()
        self._scratch_directory = TemporaryDirectory(prefix="alpaca-trainer-")
        initial = Path(self._scratch_directory.name) / "random.moc"
        MoCManager(self.graph).export_model(str(initial), delete_temp=True)
        self._attach_model(initial)

    def close(self) -> None:
        if self._scratch_directory is not None:
            self._scratch_directory.cleanup()
            self._scratch_directory = None

    async def _next_actions(self, session_id: int, tick: int) -> Mapping[str, OutputValue]:
        pending = self.environment.next_actions(session_id, tick=tick)
        if self.tick_timeout is not None:
            return await asyncio.wait_for(pending, timeout=self.tick_timeout)
        return await pending

    def _detach_runtime_state(self) -> None:
        for component in self.graph._models.values():
            detach = getattr(component, "detach_state", None)
            if detach is not None:
                detach()
            if isinstance(component, Cognition):
                component.hidden = component.hidden.detach()
                if component.y is not None:
                    component.y = {name: value.detach() if isinstance(value, torch.Tensor) else value for name, value in component.y.items()}
            if isinstance(component, Memory):
                component.edge_proximity = component.edge_proximity.detach()
                component.initial_edge_weight = component.initial_edge_weight.detach()
            component.entry = {name: value.detach() if isinstance(value, torch.Tensor) else value for name, value in component.entry.items()}
        self.graph._stopflag = asyncio.Event()

    async def run_episode(self, task: Mapping[str, Any], *, seed: int, max_ticks: int) -> dict[str, Any]:
        if not self._model_loaded:
            raise RuntimeError("Load a checkpoint or start training before running an episode.")
        if type(max_ticks) is not int or max_ticks <= 0:
            raise ValueError("max_ticks must be a positive integer.")
        self._detach_runtime_state()
        session_id = self.harness.make_session(self.tshell, f"episode-{seed}")
        if type(session_id) is not int:
            raise RuntimeError("Harness could not create a session.")
        trajectory = {"task": dict(task), "seed": int(seed), "session_id": session_id, "transitions": []}
        attached: list[str] = []
        try:
            for name, (plugin, connections) in self.environment.routes(session_id).items():
                self.harness.add_plugin(self.tshell, name, plugin, connections)
                attached.append(name)
            observations = await self.environment.reset(task, seed=int(seed), session_id=session_id)
            await self.harness.run_session(self.tshell, session_id)
            for tick in range(max_ticks):
                actions = await self._next_actions(session_id, tick)
                step = await self.environment.step(actions, tick=tick, action_id=f"{session_id}:{seed}:{tick}", session_id=session_id)
                if not isinstance(step, Mapping) or "observations" not in step or "reward" not in step:
                    raise TypeError("Environment.step() must return a mapping with observations and reward.")
                trajectory["transitions"].append({"observations": observations, "actions": dict(actions), "step": step, "tick": tick})
                observations = step["observations"]
                if step.get("terminated") or step.get("truncated"):
                    break
            return trajectory
        finally:
            try:
                await self.harness.stop_session(self.tshell, session_id)
            finally:
                try:
                    await self.environment.finish(session_id)
                finally:
                    for name in attached:
                        self.harness.remove_plugin(self.tshell, name)

    def _export_checkpoint(self, iteration: int) -> str | None:
        if self.checkpoint_dir is None:
            return None
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f"step-{iteration:07d}.moc"
        MoCManager(self.graph).export_model(str(path), delete_temp=True)
        return str(path)

    async def train_async(self, tasks: Sequence[Mapping[str, Any]], *, iterations: int = 1, episodes_per_task: int = 1, max_ticks: int = 256, checkpoint: str | Path | None = None) -> dict[str, Any]:
        if not tasks:
            raise ValueError("Supply at least one task.")
        if type(iterations) is not int or iterations <= 0:
            raise ValueError("iterations must be a positive integer.")
        if type(episodes_per_task) is not int or episodes_per_task <= 0:
            raise ValueError("episodes_per_task must be a positive integer.")
        await self._load_model(checkpoint)
        trajectories: list[dict[str, Any]] = []
        metrics: list[dict[str, float]] = []
        checkpoints: list[str] = []
        for iteration in range(iterations):
            iteration_trajectories: list[dict[str, Any]] = []
            for task_index, task in enumerate(tasks):
                for episode in range(episodes_per_task):
                    seed = self.seed + iteration * 1_000_003 + task_index * 1_009 + episode
                    trajectory = await self.run_episode(task, seed=seed, max_ticks=max_ticks)
                    trajectories.append(trajectory)
                    iteration_trajectories.append(trajectory)
            update = self.algorithm.update(iteration_trajectories, graph=self.graph)
            if isawaitable(update):
                update = await update
            metrics.append(dict(update))
            exported = self._export_checkpoint(iteration + 1)
            if exported is not None:
                checkpoints.append(exported)
        return {"iterations": iterations, "trajectories": trajectories, "metrics": metrics, "checkpoints": checkpoints}

    def train(self, tasks: Sequence[Mapping[str, Any]], *, iterations: int = 1, episodes_per_task: int = 1, max_ticks: int = 256, checkpoint: str | Path | None = None) -> dict[str, Any]:
        return asyncio.run(self.train_async(tasks, iterations=iterations, episodes_per_task=episodes_per_task, max_ticks=max_ticks, checkpoint=checkpoint))


__all__ = ["Algorithm", "Environment", "Trainer"]
