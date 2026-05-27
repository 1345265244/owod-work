from dataclasses import dataclass
from typing import List


@dataclass
class TextQueryConfig:
    """
    Config fields keep the same names as OV-DQUO args/config for compatibility.
    Defaults follow config/OV_COCO/OVDQUO_RN50.py.
    """

    # backbone / text encoder
    backbone: str = "CLIP_RN50"
    text_len: int = 15
    pretrained: str = ""
    wildcard: str = "object"
    text_dim: int = 1024  # RN50 text embed dim

    # query assign / inference knobs
    target_class_factor: float = 3.0
    pseudo_box: str = None  # None means no pseudo box
    num_label_sampled: int = 48

    # transformer dims for text_proj
    hidden_dim: int = 256


def get_default_config() -> TextQueryConfig:
    return TextQueryConfig()

