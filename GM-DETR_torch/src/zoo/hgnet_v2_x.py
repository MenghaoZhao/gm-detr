"""PyTorch port of PPHGNetV2 X backbone variants."""

from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import register
from src.nn.backbone.common import FrozenBatchNorm2d


__all__ = ["PPHGNetV2X6"]


class LearnableAffineBlock(nn.Module):
    """Scale-and-shift block used in Paddle implementation to stabilize activations."""

    def __init__(self, scale_value: float = 1.0, bias_value: float = 0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale_value], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor([bias_value], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x + self.bias


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Union[int, str, None] = None,
        groups: int = 1,
        use_act: bool = True,
        use_lab: bool = False,
        act: str = "relu",
    ) -> None:
        super().__init__()
        if isinstance(padding, str):
            padding = padding.lower()
            if padding != "same":
                raise ValueError("Only 'same' padding string is supported")
        else:
            padding = (kernel_size - 1) // 2 if padding is None else padding

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.use_act = use_act
        self.act = nn.ReLU(inplace=True) if use_act and act == "relu" else nn.Identity()
        self.use_lab = use_lab and use_act
        if self.use_lab:
            self.lab = LearnableAffineBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        if self.use_act:
            x = self.act(x)
            if self.use_lab:
                x = self.lab(x)
        return x


class LightConvBNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_lab: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            use_act=False,
            use_lab=use_lab,
        )
        self.conv2 = ConvBNAct(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=out_channels,
            use_act=True,
            use_lab=use_lab,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class StemBlock(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, use_lab: bool) -> None:
        super().__init__()
        self.stem1 = ConvBNAct(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=3,
            stride=2,
            use_lab=use_lab,
        )
        self.stem2a = ConvBNAct(
            in_channels=mid_channels,
            out_channels=mid_channels // 2,
            kernel_size=2,
            stride=1,
            padding="same",
            use_lab=use_lab,
        )
        self.stem2b = ConvBNAct(
            in_channels=mid_channels // 2,
            out_channels=mid_channels,
            kernel_size=2,
            stride=1,
            padding="same",
            use_lab=use_lab,
        )
        self.stem3 = ConvBNAct(
            in_channels=mid_channels * 2,
            out_channels=mid_channels,
            kernel_size=3,
            stride=2,
            use_lab=use_lab,
        )
        self.stem4 = ConvBNAct(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            use_lab=use_lab,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem1(x)
        x2 = self.stem2a(x)
        x2 = self.stem2b(x2)
        x1 = self._same_pad_maxpool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x

    @staticmethod
    def _same_pad_maxpool(x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        return F.max_pool2d(x, kernel_size=2, stride=1)


class HGBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        layer_num: int = 6,
        identity: bool = False,
        light_block: bool = True,
        use_lab: bool = False,
    ) -> None:
        super().__init__()
        self.identity = identity
        block_cls = LightConvBNAct if light_block else ConvBNAct
        layers = []
        for i in range(layer_num):
            layers.append(
                block_cls(
                    in_channels=in_channels if i == 0 else mid_channels,
                    out_channels=mid_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    use_lab=use_lab,
                )
            )
        self.layers = nn.ModuleList(layers)
        total_channels = in_channels + layer_num * mid_channels
        self.agg_squeeze = ConvBNAct(
            in_channels=total_channels,
            out_channels=out_channels // 2,
            kernel_size=1,
            use_lab=use_lab,
        )
        self.agg_excitation = ConvBNAct(
            in_channels=out_channels // 2,
            out_channels=out_channels,
            kernel_size=1,
            use_lab=use_lab,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        feats = [x]
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        x = torch.cat(feats, dim=1)
        x = self.agg_squeeze(x)
        x = self.agg_excitation(x)
        if self.identity:
            x = x + identity
        return x


class HGStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        block_num: int,
        layer_num: int = 6,
        downsample: bool = True,
        light_block: bool = True,
        kernel_size: int = 3,
        use_lab: bool = False,
    ) -> None:
        super().__init__()
        self.downsample = None
        if downsample:
            self.downsample = ConvBNAct(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=2,
                groups=in_channels,
                use_act=False,
                use_lab=use_lab,
            )
        blocks = []
        for i in range(block_num):
            blocks.append(
                HGBlock(
                    in_channels=in_channels if i == 0 else out_channels,
                    mid_channels=mid_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    layer_num=layer_num,
                    identity=i != 0,
                    light_block=light_block,
                    use_lab=use_lab,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample is not None:
            x = self.downsample(x)
        x = self.blocks(x)
        return x


def _freeze_norm(module: nn.Module) -> nn.Module:
    if isinstance(module, nn.BatchNorm2d):
        frozen = FrozenBatchNorm2d(module.num_features)
        frozen.weight.data.copy_(module.weight.data)
        frozen.bias.data.copy_(module.bias.data)
        frozen.running_mean.data.copy_(module.running_mean.data)
        frozen.running_var.data.copy_(module.running_var.data)
        return frozen
    for name, child in module.named_children():
        new_child = _freeze_norm(child)
        if new_child is not child:
            setattr(module, name, new_child)
    return module


@register
class PPHGNetV2X6(nn.Module):
    arch_configs = {
        "L": {
            "stem_channels": [3, 32, 48],
            "stage_config": {
                "stage1": [48, 48, 128, 1, False, False, 3, 6],
                "stage2": [128, 96, 512, 1, True, False, 3, 6],
                "stage3": [512, 192, 1024, 3, True, True, 5, 6],
                "stage4": [1024, 384, 2048, 1, True, True, 5, 6],
            },
        },
        "X": {
            "stem_channels": [3, 32, 64],
            "stage_config": {
                "stage1": [64, 64, 128, 1, False, False, 3, 6],
                "stage2": [128, 128, 512, 2, True, False, 3, 6],
                "stage3": [512, 256, 1024, 5, True, True, 5, 6],
                "stage4": [1024, 512, 2048, 2, True, True, 5, 6],
            },
        },
    }

    def __init__(
        self,
        arch: str = "X",
        use_lab: bool = False,
        return_idx: Sequence[int] = (1, 2, 3),
        freeze_stem_only: bool = True,
        freeze_at: int = 0,
        freeze_norm: bool = True,
    ) -> None:
        super().__init__()
        if arch not in self.arch_configs:
            raise ValueError(f"Unsupported arch {arch}")
        self.return_idx = tuple(return_idx)
        config = self.arch_configs[arch]
        stem_in, stem_mid, stem_out = config["stem_channels"]
        self.stem = StemBlock(stem_in, stem_mid, stem_out, use_lab=use_lab)

        stage_cfg = config["stage_config"]
        self.stages = nn.ModuleList()
        for key in stage_cfg:
            in_c, mid_c, out_c, block_num, downsample, light_block, kernel_size, layer_num = stage_cfg[key]
            self.stages.append(
                HGStage(
                    in_channels=in_c,
                    mid_channels=mid_c,
                    out_channels=out_c,
                    block_num=block_num,
                    layer_num=layer_num,
                    downsample=downsample,
                    light_block=light_block,
                    kernel_size=kernel_size,
                    use_lab=use_lab,
                )
            )

        self.out_strides = [4, 8, 16, 32]
        self.out_channels = [stage_cfg[k][2] for k in stage_cfg]

        if freeze_at >= 0:
            self._freeze_parameters(self.stem)
            if not freeze_stem_only:
                for i in range(min(freeze_at + 1, len(self.stages))):
                    self._freeze_parameters(self.stages[i])

        if freeze_norm:
            _freeze_norm(self)

        self._init_weights()

    def _freeze_parameters(self, module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = False

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, x1: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x = self.stem(x)
        x1 = self.stem(x1)
        outs0: List[torch.Tensor] = []
        outs1: List[torch.Tensor] = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            x1 = stage(x1)
            if idx in self.return_idx:
                outs0.append(x)
                outs1.append(x1)
        return outs0, outs1
