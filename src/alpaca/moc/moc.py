import torch
from .cognition import Cognition
from .memory import Memory
import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from .channels import InputChannel, OutputChannel, OutputValue

class MoC():
    def __init__(self,cogs:list[Cognition | Memory],tokens:int,embedding_dims:int,n_batches:int,name:str, *, inputs: Sequence[InputChannel] = (), outputs: Sequence[OutputChannel] = ()) -> None:
        self._models:dict[str,Cognition | Memory]={cog.name: cog for cog in cogs}
        if len(self._models) != len(cogs):
            raise ValueError("Cognition names must be unique.")
        self.connections:dict[str,dict[str,int]]={}
        self._stopflag=asyncio.Event()
        self.initflag=False
        self._running=False
        self.name=name
        self.input_channels = tuple(inputs)
        self.output_channels = tuple(outputs)
        self._validate_channels()
        self._fc_token_shape = (tokens, embedding_dims)

    def autobuild_moc(self,cogs:tuple[list[Cognition|Memory],list[Cognition|Memory],list[Cognition|Memory]], ir_bidrectional:bool, ro_bidirectional:bool, token_dims_ir:int=64, token_dims_ro:int=64, token_dims_r:int=128, bandwidth_ir:int=64, bandwidth_ro:int=64, bandwidth_r:int=128, r_heads:int=1,ir_heads:int=1, ro_heads:int=1):
        """Automatically create a 3 layer sandwich MoC following a gradient shortcut free design."""
        assert token_dims_ir>0 and token_dims_ro>0 and token_dims_r>0 and bandwidth_ir>0 and bandwidth_ro>0 and bandwidth_r>0, "Token dimensions and bandwidth must be positive."
        input, reason, output=cogs
        for cog in input+reason+output:
            if cog.channels!=0:
                raise ValueError("Do not configure gates for autobuild.")
        for cog in input:
            cog.add_gates({c.name:(bandwidth_ir,token_dims_ir) for c in reason}, heads=ir_heads)
        for cog in reason:
            cog.add_gates({c.name:(bandwidth_r,token_dims_r) for c in reason if c != cog}, heads=r_heads)
        for cog in reason:
            cog.add_gates({c.name:(bandwidth_ro,token_dims_ro) for c in output}, heads=ro_heads)

        if ro_bidirectional:
            for cog in output:
                cog.add_gates({c.name:(bandwidth_ro,token_dims_ro) for c in reason}, heads=ro_heads)
        if ir_bidrectional:
            for cog in reason:
                cog.add_gates({c.name:(bandwidth_ir,token_dims_ir) for c in input}, heads=ir_heads)

        self.add_cogs(input)
        self.add_cogs(reason)
        self.add_cogs(output)

        self._validate_channels()

    def _validate_channels(self):
        for channels, kind in ((self.input_channels, InputChannel), (self.output_channels, OutputChannel)):
            if any(not isinstance(ch, kind) for ch in channels):
                raise TypeError(f"Expected {kind.__name__} declarations.")
            if len({ch.name for ch in channels}) != len(channels):
                raise ValueError("Channel names must be unique within each direction.")
            for ch in channels:
                if not ch.name or ch.name.startswith("HIDDEN_") or ch.name in self._models:
                    raise ValueError(f"Invalid external channel name {ch.name!r}.")
                if ch.component not in self._models:
                    raise ValueError(f"Unknown channel component {ch.component!r}.")
                component = self._models[ch.component]
                if (isinstance(ch, OutputChannel) and ch.name not in component.shape) and (not isinstance(component, Cognition) or ch.name not in component.readout_ports):
                        raise ValueError(f"Missing output port {ch.component}.{ch.name}.")
                if isinstance(ch, InputChannel) and isinstance(component, Memory) and component.token_shapes.get(ch.name) != ch.shape:
                        raise ValueError(f"Input {ch.name!r} must match the declared memory port.")

    async def _read_input(self, channel, read):
        receiver = self._models[channel.component]
        reference = receiver.entry[channel.name]
        clock = asyncio.get_running_loop()
        period = 1 / channel.rate_hz
        next_entry = clock.time()
        while not self._stopflag.is_set():
            started = clock.time()
            value = await read()
            if not isinstance(value, torch.Tensor) or value.shape[-len(channel.shape):] != channel.shape:
                raise ValueError(f"Input {channel.name!r} requires a tensor of shape {channel.shape}.")
            if value.ndim > len(channel.shape):
                for component in self._models.values():
                    if isinstance(component, Cognition) and component.hidden.ndim == 1:
                        component.hidden = component.hidden.unsqueeze(0).expand(value.size(0), -1).contiguous()
            # A delayed read followed by an immediate one must still respect the entry rate.
            if clock.time() < next_entry:
                await asyncio.sleep(next_entry - clock.time())
            receiver.entry[channel.name] = value.detach().to(reference, copy=True)
            next_entry = clock.time() + period
            await asyncio.sleep(max(0, started + period - clock.time()))

    def add_cogs(self,cogs:list[Cognition | Memory]) -> None:
        if self._running:
            raise RuntimeError("Stop MoC before changing its cognitions.")
        for cog in cogs:
            self._models[cog.name]=cog
        self.initflag=False
    def rm_cogs(self, cogs:list[str]):
        if self._running:
            raise RuntimeError("Stop MoC before changing its cognitions.")
        for cog in cogs:
            self._models.pop(cog)
        self.initflag=False
    async def initialize(self, *, timeout: float = 30.0) -> None:
        if self._running:
            raise RuntimeError("Stop MoC before initializing it.")
        if timeout <= 0:
            raise ValueError("Initialization timeout must be positive.")
        sources = {}
        for channel in self.input_channels:
            async def source(channel=channel):
                return torch.zeros(channel.shape)
            sources[channel.name] = source
        run_task = asyncio.create_task(self.run(sources=sources))

        async def published():
            while True:
                if run_task.done():
                    await run_task
                    raise RuntimeError("MoC stopped before every cognition published.")
                if self.initflag and all(not isinstance(component, Cognition) or component.y is not None for component in self._models.values()):
                    return
                await asyncio.sleep(0.001)

        try:
            await asyncio.wait_for(published(), timeout=timeout)
        finally:
            await self.stop()
            await run_task

    async def run(self, *, sources: Mapping[str, Callable[[], Awaitable[torch.Tensor]]] | None = None,on_output: Callable[[OutputChannel, OutputValue], Awaitable[None]] | None = None, inference: bool = False, autocast: torch.dtype | None = None):
        """Run the graph and its external input readers until stopped."""

        if self._running:
            raise RuntimeError("MoC is already running.")
        self._validate_channels()
        sources = {} if sources is None else dict(sources)
        if sources.keys() != {ch.name for ch in self.input_channels}:
            raise ValueError("Supply one asynchronous reader for each declared input channel.")
        external_inputs = {(ch.component, ch.name) for ch in self.input_channels}
        external_outputs = {(ch.component, ch.name) for ch in self.output_channels}
        self._running=True
        try:
            if self.initflag is False:
                connections:dict[str,dict[str,int]]={name:{} for name in sorted(self._models)}
                incoming:dict[str,dict[str,int]]={name:{} for name in self._models}
                for _,cog in self._models.items():
                    if cog.name.startswith("HIDDEN_"):
                        raise ValueError("Cognition names cannot start with HIDDEN_.")
                    # Each component declares outgoing destinations and widths.
                    if any(not isinstance(target, str) or type(width) is not int or width <= 0 for target, width in cog.shape.items()):
                        raise ValueError(f"Invalid output schema for {cog.name!r}.")
                    for target, width in sorted(cog.shape.items()):
                        if (cog.name, target) in external_outputs or (isinstance(cog, Memory) and (cog.name, target) in external_inputs):
                            continue
                        if target not in self._models:
                            raise ValueError(f"{cog.name!r} targets unknown cognition {target!r}.")
                        receiver = self._models[target]
                        if isinstance(receiver, Memory) and (receiver.token_shapes.get(cog.name) is None or receiver.token_shapes[cog.name][0] * receiver.token_shapes[cog.name][1] != width):
                            raise ValueError(f"{cog.name!r} -> {target!r} must match Memory's declared input width.")
                        connections[cog.name][target] = width
                        incoming[target][cog.name] = width

                # Allocate each input separately, on its receiver's device/dtype.
                entries:dict[str,dict[str,torch.Tensor]]={}
                for name,cog in self._models.items():
                    layout = {k: shape[0] * shape[1] for k, shape in cog.token_shapes.items() if k in self._models} if isinstance(cog, Memory) else incoming[name]
                    reference = next(cog.parameters(), None)
                    if reference is None:
                        reference = next((buffer for buffer in cog.buffers() if buffer.is_floating_point()), None)
                    entries[name] = {}
                    for source, width in sorted(layout.items()):
                        sender = self._models[source]
                        input_shape = (width,)
                        if isinstance(cog, Memory):
                            input_shape = cog.token_shape(source)
                        elif isinstance(cog, Cognition) and cog.inputs_tokens:
                            if isinstance(sender, (Cognition, Memory)):
                                input_shape = sender.token_shape(name)
                            elif source in cog.shape:
                                input_shape = cog.token_shape(source)
                            else:
                                input_shape = (1, width)
                        entries[name][source] = reference.new_zeros(input_shape) if reference is not None else torch.zeros(input_shape)
                for ch in self.input_channels:
                    receiver = self._models[ch.component]
                    reference = receiver.positions if isinstance(receiver, Memory) else receiver.hidden
                    entries[ch.component][ch.name] = reference.new_zeros(ch.shape)
                for ch in self.output_channels:
                    sender = self._models[ch.component]
                    if isinstance(sender, Cognition) and ch.name in sender.shape:
                        # External consumers have no recurrent hidden state to condition a gate.
                        entries[ch.component]["HIDDEN_" + ch.name] = sender.hidden.new_empty(0)
                for name,cog in self._models.items():
                    cog.entry = entries[name]
                self.connections = connections
                self.initflag=True

            for name, component in self._models.items():
                if inference:
                    component.eval()
                self._refresh_entries(name)
            self._stopflag.clear()
            by_sender = {}
            for ch in self.output_channels:
                by_sender.setdefault(ch.component, []).append(ch)

            channel_tasks = set()

            async def publish(source):
                self._refresh_entries(source)
                if self._stopflag.is_set():
                    return
                worker = asyncio.current_task()
                channel_tasks.add(worker)
                try:
                    sender = self._models[source]
                    for ch in by_sender[source]:
                        value = sender.external_output(ch.name) if isinstance(sender, Cognition) else sender.y[ch.name]
                        if value is not None:
                            await on_output(ch, value)
                finally:
                    channel_tasks.discard(worker)

            async with asyncio.TaskGroup() as group:
                options = {"inference": True} if inference else {}
                if autocast is not None:
                    options["autocast"] = autocast
                worker_lock = asyncio.Lock()
                component_count = len(self._models)
                for index, (name, cog) in enumerate(self._models.items()):
                    callback = publish if on_output is not None and name in by_sender else self._refresh_entries
                    phase = index * cog.interval / component_count
                    device_type = cog.hidden.device.type if isinstance(cog, Cognition) else cog.positions.device.type
                    group.create_task(cog.run(self._stopflag, on_step=callback, phase=phase, worker_lock=worker_lock, device_type=device_type, **options), name=name)
                for ch in self.input_channels:
                    channel_tasks.add(group.create_task(self._read_input(ch, sources[ch.name]), name=f"input:{ch.name}"))
                if self.input_channels or (self.output_channels and on_output is not None):
                    await self._stopflag.wait()
                    # Readers and backpressured publishers can be waiting indefinitely.
                    # Workers still computing finish and publish their internal state.
                    for task in channel_tasks:
                        task.cancel()
        finally:
            self._running=False
            self.initflag=False

    def _refresh_entries(self, source: str) -> None:
        """Publish one component's token outputs and context on the event loop."""
        sender = self._models[source]
        outputs = sender.y
        updates: dict[str, torch.Tensor] = {}
        if outputs is not None:
            for target, width in self.connections[source].items():
                if target not in outputs:
                    continue
                value = outputs[target]
                receiver = self._models[target]
                output_shape = sender.token_shape(target) if isinstance(sender, (Cognition, Memory)) else (width,)
                if value.shape[-len(output_shape):] != output_shape:
                    raise ValueError(f"Invalid output shape for {source!r} -> {target!r}.")
                reference = receiver.entry[source]
                if isinstance(receiver, Memory) or (isinstance(receiver, Cognition) and receiver.inputs_tokens):
                    if value.shape[-2:] != reference.shape[-2:]:
                        value = value.reshape(*value.shape[:-2], *reference.shape[-2:])
                elif len(output_shape) == 2:
                    value = value.flatten(start_dim=-2)
                updates[target] = value.to(reference)
        for target, value in updates.items():
            self._models[target].entry[source] = value

        hidden_key = "HIDDEN_" + source
        hidden = sender.hidden if isinstance(sender, Cognition) else sender.context.flatten(start_dim=-2)
        for cog in self._models.values():
            if isinstance(cog, Cognition):
                cog.entry[hidden_key] = hidden

    async def stop(self):
        self._stopflag.set()
        self.initflag=False
