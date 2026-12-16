from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights

from ..moc import DiffusionCognition,InputChannel,Memory,MoC,OutputChannel,SpatialFieldCognition,ViTCognition


class Field(SpatialFieldCognition):
    readout_ports = ("free", "occupied", "unknown")

    def __init__(self,name: str,interval: float,incoming: Mapping[str, int | tuple[int, int]],outgoing: Mapping[str, int | tuple[int, int]],field_shape: tuple[int, int, int],hidden_size: int = 64,*,origin: Sequence[float] = (0.0, 0.0, 0.0),voxel_size: float = 1.0,updater: nn.Module | None = None) -> None:
        super().__init__(name=name,interval=interval,incoming=incoming,outgoing=outgoing,field_shape=field_shape,hidden_size=hidden_size,origin=origin,voxel_size=voxel_size,updater=updater)
        self.output_heads = nn.ModuleDict({port: nn.Conv3d(hidden_size, 1, kernel_size=3, padding=1) for port in self.readout_ports})

    def field_logits(self) -> torch.Tensor:
        return torch.cat([head(self.field) for head in self.output_heads.values()], dim=0)

    def decode(self) -> torch.Tensor:
        probabilities = self.field_logits().softmax(dim=0)
        unknown = torch.zeros_like(probabilities)
        unknown[2] = 1.0
        return torch.where(self.observation_mask.expand_as(probabilities) > 0,probabilities,unknown)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = super().forward(inputs)
        fields = self.decode()
        outputs.update({port: fields[index] for index, port in enumerate(self.readout_ports)})
        return outputs


def mocvision(name: str,tokens: int,embedding_dims: int,n_batches: int,vit_size: int,device: torch.device,*,field_shape: tuple[int, int, int] = (4, 32, 32),field_hidden_size: int = 64,voxel_size: float = 1.0,vit_weights: ViT_B_16_Weights | None = ViT_B_16_Weights.DEFAULT) -> MoC:
    input_layout = (64, 64)
    reasoning_layout = (128, 128)
    output_layout = (64, 64)
    feedback_width = input_layout[0] * input_layout[1]

    vit = ViTCognition(name="vit",interval=0.25,incoming={"main": (3, 224, 224),"diffusion": feedback_width,"memory": feedback_width},outgoing={},hidden_size=vit_size,weights=vit_weights).to(device)
    diffusion = DiffusionCognition(name="diffusion",interval=0.1,incoming={"vit": input_layout,"memory": reasoning_layout,"field": output_layout},outgoing={}).to(device)
    memory = Memory(high=1.0,low=-1.0,dims=3,size=256,device=device,interval=0.05,shape={},name="memory",connection_radius=0.3,token_slots=tokens,embedding_dims=embedding_dims,s=1,)
    field = Field(name="field",interval=0.1,incoming={"diffusion": output_layout, "memory": output_layout},outgoing={},field_shape=field_shape,hidden_size=field_hidden_size,voxel_size=voxel_size).to(device)

    model = MoC(cogs=[vit, diffusion, memory, field],tokens=tokens,embedding_dims=embedding_dims,n_batches=n_batches,name=name,inputs=(InputChannel(name="main", component="vit", shape=(3, 224, 224), rate_hz=4.0),),outputs=tuple(OutputChannel(name=port, component="field") for port in Field.readout_ports))
    model.autobuild_moc(([vit], [diffusion, memory], [field]),ir_bidrectional=True,ro_bidirectional=True,token_dims_ir=input_layout[1],token_dims_ro=output_layout[1],token_dims_r=reasoning_layout[1],bandwidth_ir=input_layout[0],bandwidth_ro=output_layout[0],bandwidth_r=reasoning_layout[0])
    return model
