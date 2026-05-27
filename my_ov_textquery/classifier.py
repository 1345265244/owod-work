"""
Classifier packaging: keep behavior consistent with OV-DQUO build_classifier for RN backbones.

This module delegates to `my_clip` (self-contained CLIP text tower) to guarantee
the same prompt->tokenize->encode pipeline and pretrained weights behavior.
"""

from typing import List, Optional
import torch

from .config import TextQueryConfig, get_default_config


def build_classifier(cfg: Optional[TextQueryConfig] = None):
    """
    Build the CLIP text encoder (Classifier).
    Equivalent to models/backbone/ov_backbone.py build_classifier for RN branch.
    """
    from my_clip import build_encoder
    cfg = cfg or get_default_config()
    # my_clip.build_encoder expects CLIPTextConfig; we use my_clip's defaults and override.
    from my_clip import get_default_config as _get_text_cfg

    text_cfg = _get_text_cfg()
    text_cfg.backbone = cfg.backbone
    text_cfg.text_len = cfg.text_len
    text_cfg.pretrained = cfg.pretrained
    # device is decided by caller via .to(...)
    encoder = build_encoder(text_cfg)
    return encoder


@torch.no_grad()
def encode_text_features(
    classifier,
    categories: List[str],
    *,
    add_wildcard: bool = False,
    wildcard: str = "object",
) -> torch.Tensor:
    """
    Returns text_feature like OV_DQUO.forward:
      - RN branch: text_feature = classifier(categories [+ wildcard])
    """
    if add_wildcard:
        categories = list(categories) + [wildcard]
    return classifier(categories)

