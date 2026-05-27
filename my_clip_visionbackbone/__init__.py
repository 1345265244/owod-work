from .backbone import build_resnet_clip_backbone, ResNetCLIP

__all__ = [
    "ResNetCLIP",
    "build_resnet_clip_backbone",
    "build_from_config",
]


def build_from_config(cfg_module):
    """
    Build ResNetCLIP backbone from a config module that contains the same
    attribute names as OV-DQUO configs (backbone, backbone_out_indice, region_prompt_path, pretrained).

    Example:
        from my_clip_visionbackbone.configs import OVDQUO_RN50 as cfg
        backbone = build_from_config(cfg)
    """
    backbone_name = getattr(cfg_module, "backbone")
    out_indices = getattr(cfg_module, "backbone_out_indice")
    region_prompt_path = getattr(cfg_module, "region_prompt_path", "")
    pretrained = getattr(cfg_module, "pretrained", "")
    return build_resnet_clip_backbone(
        backbone_name=backbone_name,
        out_indices=out_indices,
        region_prompt_path=region_prompt_path,
        pretrained=pretrained,
    )

