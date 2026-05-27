from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import nn

from detectron2.modeling import BACKBONE_REGISTRY
from detectron2.modeling.backbone import Backbone
from detectron2.layers import ShapeSpec

from my_clip_visionbackbone import build_resnet_clip_backbone
from my_clip_visionbackbone.nested_tensor import NestedTensor

from .local_fpn import FPN, LastLevelMaxPool


class ResNetCLIPBottomUp(Backbone):
    """
    Detectron2-compatible wrapper over `my_clip_visionbackbone`'s ResNetCLIP.

    Input: Tensor[B,3,H,W]
    Output: Dict[str, Tensor] with keys typically {"res3","res4","res5"}.
    """

    def __init__(
        self,
        *,
        backbone_name: str,
        out_indices: List[int],
        region_prompt_path: str,
        pretrained: str,
        out_features: List[str],
    ):
        super().__init__()
        self._out_features = out_features

        self.clip_backbone = build_resnet_clip_backbone(
            backbone_name=backbone_name,
            out_indices=out_indices,
            region_prompt_path=region_prompt_path,
            pretrained=pretrained,
        )

        # Map CLIP stage names to Detectron2 stage names.
        # ResNetCLIP returns: layer1/layer2/layer3/layer4 (for out_indices [0,1,2,3])
        self._name_map = {
            "layer1": "res2",
            "layer2": "res3",
            "layer3": "res4",
            "layer4": "res5",
        }

        # Infer channels/strides from a dummy forward, to keep output_shape() consistent
        # with forward() and match Detectron2 FPN's expectations.
        self._channels: Dict[str, int] = {}
        self._strides: Dict[str, int] = {}
        with torch.no_grad():
            dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
            dummy_mask = torch.zeros((1, 224, 224), dtype=torch.bool)
            xs = self.clip_backbone(NestedTensor(dummy, dummy_mask))
            for k, v in xs.items():
                d2_name = self._name_map.get(k)
                if d2_name is None:
                    continue
                feat = v.tensors
                self._channels[d2_name] = int(feat.shape[1])
                stride_h = 224 // int(feat.shape[-2])
                self._strides[d2_name] = int(stride_h)

        self._size_divisibility = 32

    @property
    def size_divisibility(self) -> int:
        return self._size_divisibility

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"Expected input NCHW tensor, got shape {tuple(x.shape)}")

        # my_clip_visionbackbone expects NestedTensor with a bool mask.
        b, _, h, w = x.shape
        mask = torch.zeros((b, h, w), dtype=torch.bool, device=x.device)
        xs = self.clip_backbone(NestedTensor(x, mask))

        out: Dict[str, torch.Tensor] = {}
        for k, v in xs.items():
            d2_name = self._name_map.get(k)
            if d2_name is None or d2_name not in self._out_features:
                continue
            out[d2_name] = v.tensors

        return out

    def output_shape(self) -> Dict[str, ShapeSpec]:
        return {
            name: ShapeSpec(
                channels=self._channels[name],
                stride=self._strides[name],
            )
            for name in self._out_features
        }


@BACKBONE_REGISTRY.register()
def build_resnetclip_fpn_backbone(cfg, input_shape: Optional[ShapeSpec] = None) -> Backbone:
    """
    FPN backbone whose bottom_up is CLIP ResNet (ResNetCLIP).
    Configure which features to use via:
      - MODEL.RESNETS.OUT_FEATURES (e.g. ["res3","res4","res5"])
      - MODEL.FPN.IN_FEATURES (same keys as above)
      - MODEL.ROI_HEADS.IN_FEATURES (e.g. ["p3","p4","p5"])
    """

    out_features = list(cfg.MODEL.RESNETS.OUT_FEATURES)

    bottom_up = ResNetCLIPBottomUp(
        backbone_name=cfg.MODEL.CLIP_BACKBONE.NAME,
        out_indices=list(cfg.MODEL.CLIP_BACKBONE.OUT_INDICES),
        region_prompt_path=cfg.MODEL.CLIP_BACKBONE.REGION_PROMPT_PATH,
        pretrained=cfg.MODEL.CLIP_BACKBONE.PRETRAINED,
        out_features=out_features,
    )

    in_features = list(cfg.MODEL.FPN.IN_FEATURES)
    out_channels = int(cfg.MODEL.FPN.OUT_CHANNELS)
    norm = cfg.MODEL.FPN.NORM
    fuse_type = cfg.MODEL.FPN.FUSE_TYPE
    return_bottom_up = bool(getattr(cfg.MODEL.FPN, "RETURN_BOTTOM_UP", False))

    return FPN(
        bottom_up=bottom_up,
        bottom_up_clip=None,
        in_features=in_features,
        out_channels=out_channels,
        norm=norm,
        top_block=LastLevelMaxPool(),
        fuse_type=fuse_type,
        return_bottom_up=return_bottom_up,
    )


@BACKBONE_REGISTRY.register()
def build_switchable_fpn_backbone(cfg, input_shape: Optional[ShapeSpec] = None) -> Backbone:
    """
    Switch between CLIP-bottom_up FPN and Detectron2's default ResNet-FPN.

    Control via:
      - MODEL.CLIP_BACKBONE.ENABLED: bool
        - True  -> build_resnetclip_fpn_backbone
        - False -> detectron2.modeling.backbone.build_resnet_fpn_backbone
    """

    use_clip = bool(getattr(cfg.MODEL, "CLIP_BACKBONE", None) and cfg.MODEL.CLIP_BACKBONE.ENABLED)
    if use_clip:
        return build_resnetclip_fpn_backbone(cfg, input_shape)

    from detectron2.modeling.backbone import build_resnet_fpn_backbone

    return build_resnet_fpn_backbone(cfg, input_shape)


@BACKBONE_REGISTRY.register()
def build_resnet_fpn_with_clip_backbone(cfg, input_shape: Optional[ShapeSpec] = None) -> Backbone:
    """
    Detectron2 ResNet-FPN for detection features + an additional CLIP ResNet visual backbone.

    Forward returns:
      - fpn_features: Dict[str, Tensor] (e.g. {"p2","p3","p4","p5","p6"})
      - clip_features: Dict[str, Tensor] (e.g. {"res2","res3","res4","res5"}) or None

    Enable tuple-return via cfg.MODEL.FPN.RETURN_BOTTOM_UP = True (recommended for this project),
    otherwise behaves like a normal backbone and returns only fpn_features.
    """
    from detectron2.modeling.backbone import build_resnet_backbone

    # Bottom-up for detection (standard Detectron2 ResNet).
    bottom_up = build_resnet_backbone(cfg, input_shape)

    # Bottom-up for CLIP visual features.
    clip_out_features = ["res2", "res3", "res4", "res5"]
    clip_bottom_up = ResNetCLIPBottomUp(
        backbone_name=cfg.MODEL.CLIP_BACKBONE.NAME,
        out_indices=list(cfg.MODEL.CLIP_BACKBONE.OUT_INDICES),
        region_prompt_path=cfg.MODEL.CLIP_BACKBONE.REGION_PROMPT_PATH,
        pretrained=cfg.MODEL.CLIP_BACKBONE.PRETRAINED,
        out_features=clip_out_features,
    )

    in_features = list(cfg.MODEL.FPN.IN_FEATURES)
    out_channels = int(cfg.MODEL.FPN.OUT_CHANNELS)
    norm = cfg.MODEL.FPN.NORM
    fuse_type = cfg.MODEL.FPN.FUSE_TYPE
    return_bottom_up = bool(getattr(cfg.MODEL.FPN, "RETURN_BOTTOM_UP", False))

    return FPN(
        bottom_up=bottom_up,
        bottom_up_clip=clip_bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=norm,
        top_block=LastLevelMaxPool(),
        fuse_type=fuse_type,
        return_bottom_up=return_bottom_up,
    )

