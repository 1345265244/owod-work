"""
Self-contained wrapper for the CLIP ResNet visual backbone used in OV-DQUO.

This file copies the relevant pieces from:
 - models/backbone/base.py      (BackboneBase, FrozenBatchNorm2d)
 - models/backbone/ov_backbone.py (ResNetCLIP, build_backbone, Joiner)

Goal: expose a build_backbone(config_like) 接口，与源码行为一致，用于独立复用视觉分支。
"""

from typing import Dict, List
from pathlib import Path

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models._utils import IntermediateLayerGetter

from .nested_tensor import NestedTensor
from .clip_download import _MODELS, _download, available_models
from .clip_resnet import ModifiedResNet


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.
    拷贝自 models/backbone/base.py
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):
    """
    与 models/backbone/base.py 中一致：冻结 CLIP ResNet，抽取多层特征并打包成 NestedTensor。
    """

    def __init__(self, backbone: nn.Module, num_channels: int, out_indices: List[int]):
        super().__init__()
        for _, parameter in backbone.named_parameters():
            parameter.requires_grad_(False)
        self.out_indices = out_indices
        return_layers: Dict[str, str] = {}
        indices = [0, 1, 2, 3]
        for indice in indices:
            if indice in out_indices:
                return_layers.update({f"layer{indice+1}": f"layer{indice+1}"})
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)

        # Infer channels/strides from a dummy forward to avoid relying on
        # hardcoded assumptions across variants.
        self.num_channels: List[int] = []
        self.strides: List[int] = []
        if return_layers:
            with torch.no_grad():
                dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
                dummy_mask = torch.zeros((1, 224, 224), dtype=torch.bool)
                xs = self.body(dummy)
                # Keep ordering consistent with indices (layer1->layer4).
                for indice in indices:
                    if indice not in out_indices:
                        continue
                    name = f"layer{indice+1}"
                    feat = xs[name]
                    self.num_channels.append(int(feat.shape[1]))
                    stride_h = 224 // int(feat.shape[-2])
                    self.strides.append(int(stride_h))

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class ResNetCLIP(BackboneBase):
    """
    ResNet backbone with frozen BatchNorm, 复用 CLIP JIT 权重。
    拷贝自 models/backbone/ov_backbone.py::ResNetCLIP
    """

    def __init__(self, model_name: str, out_indices: List[int], region_prompt_path: str, pretrained: str = None):
        self.out_indices = out_indices

        if pretrained:
            model_path = pretrained
        elif model_name.replace("CLIP_", "") in _MODELS:
            raw_model_name = model_name.replace("CLIP_", "")
            model_path = _download(
                _MODELS[raw_model_name],
                os.path.expanduser("~/.cache/clip"),
            )
        else:
            raise RuntimeError(
                f"Model {model_name.replace('CLIP_', '')} not found; "
                f"available models = {available_models()}"
            )

        with open(model_path, "rb") as opened_file:
            model = torch.jit.load(opened_file, map_location="cpu")
            state_dict = model.state_dict()

        counts: List[int] = [
            len(
                set(
                    k.split(".")[2]
                    for k in state_dict
                    if k.startswith(f"visual.layer{b}")
                )
            )
            for b in [1, 2, 3, 4]
        ]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_dim, embed_dim = state_dict["visual.attnpool.c_proj.weight"].shape
        vision_heads = vision_width * 32 // 64
        image_resolution = round(
            (state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5
        ) * 32

        backbone = ModifiedResNet(
            layers=vision_layers,
            output_dim=output_dim,
            heads=vision_heads,
            input_resolution=image_resolution,
            width=vision_width,
            bn=FrozenBatchNorm2d,
        )

        new_state_dict = dict()
        num_channels = embed_dim
        new_state_dict.update(
            {k.replace("visual.", ""): v for k, v in state_dict.items() if k.startswith("visual.")}
        )
        num_channels = state_dict["visual.attnpool.c_proj.weight"].size(0)

        if region_prompt_path:
            rp_path = Path(region_prompt_path)
            if rp_path.is_file():
                region_prompt = torch.load(str(rp_path), map_location="cpu")
                new_state_dict.update(region_prompt)

        backbone.load_state_dict(new_state_dict)
        super().__init__(backbone, num_channels, out_indices)
        self.attn_pool = backbone.attnpool
        self.layer4 = backbone.layer4


class Joiner(nn.Sequential):
    """
    与 models/backbone/ov_backbone.py 中一致：backbone + position_encoding 的组合。
    这里只保留 backbone 部分（position_encoding 由上层自己处理，如果需要，可直接套用原项目的实现）。
    """

    def __init__(self, backbone: nn.Module):
        super().__init__(backbone)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        return xs


def build_resnet_clip_backbone(
    backbone_name: str = "CLIP_RN50",
    out_indices: List[int] = None,
    region_prompt_path: str = "",
    pretrained: str = "",
) -> ResNetCLIP:
    """
    构建与源码一致的 ResNetCLIP 视觉 backbone。

    参数:
      - backbone_name: 如 \"CLIP_RN50\"
      - out_indices: 与 config 里的 backbone_out_indice 一致，例如 [1,2,3]
      - region_prompt_path: region_prompt_R50.pth 路径，可为空
      - pretrained: 显式指定 CLIP .pt 路径，默认为空则用 _MODELS 下载
    """
    if out_indices is None:
        out_indices = [1, 2, 3]
    backbone = ResNetCLIP(
        model_name=backbone_name,
        out_indices=out_indices,
        region_prompt_path=region_prompt_path,
        pretrained=pretrained or None,
    )
    return backbone

