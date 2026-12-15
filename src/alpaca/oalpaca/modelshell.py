import asyncio
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

from ..moc import MoCManager
from ..moc.channels import InputChannel, OutputChannel


class CommunicationChannel:
    def __init__(self, declaration) -> None:
        self.declaration = declaration
        self.name = declaration.name
        self.queue = asyncio.Queue()
        self.running = False
        self._stopped = asyncio.Event()

    @property
    def metadata(self):
        metadata = {
            "name": self.declaration.name,
            "component": self.declaration.component,
            "direction": "input" if isinstance(self.declaration, InputChannel) else "output",
        }
        if isinstance(self.declaration, InputChannel):
            metadata["shape"] = list(self.declaration.shape)
            metadata["rate_hz"] = self.declaration.rate_hz
        return metadata

    def start(self) -> None:
        self._stopped.clear()
        self.running = True

    def stop(self) -> None:
        self.running = False
        self._stopped.set()

    async def read(self):
        if not self.running:
            raise RuntimeError(f"Communication channel {self.name!r} is stopped.")
        read_task = asyncio.create_task(self.queue.get())
        stop_task = asyncio.create_task(self._stopped.wait())
        try:
            done, _ = await asyncio.wait((read_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
            if read_task in done:
                return read_task.result()
            raise RuntimeError(f"Communication channel {self.name!r} is stopped.")
        finally:
            read_task.cancel()
            stop_task.cancel()
            await asyncio.gather(read_task, stop_task, return_exceptions=True)

    async def write(self, value) -> None:
        if not self.running:
            raise RuntimeError(f"Communication channel {self.name!r} is stopped.")
        self.queue.put_nowait(value)


class Session:
    """Class representing one session."""

    def __init__(self, root_dir: Path, model: MoCManager, name: str, parent_model: str, channels: dict[str, CommunicationChannel]) -> None:
        self.path = root_dir
        self.running = False
        self.model = model
        self.channels = channels
        self._run_task = None
        self._output_task = None
        self.path.mkdir(parents=True, exist_ok=True)
        cfg_path = self.path / "moc_session_metadata.json"
        memory = self.path / "memory.safetensors"
        self.config: dict[str, object]
        if cfg_path.exists():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            self.config = {
                "name": name,
                "parent_model": parent_model,
            }
        self.config["channels"] = [channel.metadata for _, channel in sorted(self.channels.items())]
        cfg_path.write_text(json.dumps(self.config, indent=4, ensure_ascii=False), encoding="utf-8")
        if memory.exists():
            self.model.load_memory(memory)

    async def _forward_outputs(self) -> None:
        while True:
            sample = await self.model.output_port.get()
            channel = self.channels.get(sample.channel.name)
            if channel is None or not isinstance(channel.declaration, OutputChannel):
                raise RuntimeError(f"Unknown output channel {sample.channel.name!r}.")
            await channel.write(sample.value)

    async def start(self) -> None:
        if self.running:
            raise RuntimeError("Session is already running.")
        if any(not channel.running for channel in self.channels.values()):
            raise RuntimeError("Start communication channels before starting the session.")
        sources = {
            name: channel.read
            for name, channel in self.channels.items()
            if isinstance(channel.declaration, InputChannel)
        }
        self.running = True
        self._output_task = asyncio.create_task(self._forward_outputs())
        self._run_task = asyncio.create_task(self.model.run(sources=sources))

    async def stop(self) -> None:
        if not self.running or self._run_task is None:
            return
        run_task = self._run_task
        output_task = self._output_task
        try:
            await self.model.stop()
            await run_task
        finally:
            if output_task is not None:
                output_task.cancel()
                await asyncio.gather(output_task, return_exceptions=True)
            self._run_task = None
            self._output_task = None
            self.running = False
            self.model.export_memory(str(self.path / "memory.safetensors"))


class InferenceShell:
    def __init__(self, model: MoCManager, root_dir) -> None:
        self.model = model  # This is the base model, not per session. Every session stores its own session memory.
        self.root = Path(root_dir)
        self.live_sessions: dict[int, Session] = {}
        self.session_names: dict[int, Path] = {}
        self.model_name=self.model.model_name
        self.next_id = 0
        self.channels = {
            declaration.name: CommunicationChannel(declaration)
            for declaration in self.model.connections
        }
        if len(self.channels) != len(self.model.connections):
            raise ValueError("Communication channel names must be unique across inputs and outputs.")

    def start_channels(self) -> None:
        for channel in self.channels.values():
            channel.start()

    def stop_channels(self) -> None:
        for channel in self.channels.values():
            channel.stop()

    async def send(self, name: str, value) -> None:
        channel = self.channels.get(name)
        if channel is None or not isinstance(channel.declaration, InputChannel):
            raise ValueError(f"Unknown input channel {name!r}.")
        await channel.write(value)

    async def receive(self, name: str):
        channel = self.channels.get(name)
        if channel is None or not isinstance(channel.declaration, OutputChannel):
            raise ValueError(f"Unknown output channel {name!r}.")
        return await channel.read()

    def _session(self, session_id: int) -> Session:
        session = self.live_sessions.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} is not loaded.")
        return session

    async def start(self, session_id: int) -> None:
        await self._session(session_id).start()

    async def stop(self, session_id: int) -> None:
        await self._session(session_id).stop()

    def load_model(self, path: str):
        """Loads the base model."""
        directory = Path(path)
        if directory.suffix.lower() != ".moc":
            raise ValueError("Path entered is not a MoC model.")
        self.model.load_model(path)

    def create_session(self, name: str):
        session_id = self.next_id
        self.next_id += 1
        now = datetime.now()
        creation_time = now.strftime("%Y%m%d%H%M%S")
        session_root = self.root / f"session_{creation_time}_{session_id}"
        self.session_names[session_id] = session_root
        self.live_sessions[session_id] = Session(
            session_root,
            MoCManager(deepcopy(self.model.model)),
            name,
            self.model.model_name,
            self.channels,
        )
        return session_id

    def load_session(self, id: int):
        directory = self.session_names.get(id)
        if directory is None:
            raise ValueError("Directory non existent.")
        if self._session(id).running:
            raise RuntimeError("Stop the session before loading it again.")
        now = datetime.now()
        creation_time = now.strftime("%Y%m%d%H%M%S")
        session = Session(
            directory,
            MoCManager(deepcopy(self.model.model)),
            f"session_{creation_time}_{self.next_id}",
            self.model.model_name,
            self.channels,
        )
        self.live_sessions[id] = session
