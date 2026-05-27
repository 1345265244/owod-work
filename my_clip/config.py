# Copyright (c) OV-DQUO. Same parameter names as in project config / backbone.
# Defaults aligned with config/OV_COCO/OVDQUO_RN50.py and models/backbone/base.py.

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CLIPTextConfig:
    """Config for CLIP text embedding pipeline. Names match source (backbone, text_len, etc.)."""

    # Model / backbone (Classifier uses model_name = backbone, e.g. CLIP_RN50)
    backbone: str = "CLIP_RN50"
    # Context length for tokenizer; Classifier uses this as token_len (default 77 in Classifier, 15 in OVDQUO_RN50)
    text_len: int = 15
    # Pretrained .pt path; empty string = download from _MODELS
    pretrained: str = ""
    # Template list for "a photo of a {}" style; None = use default imagenet_templates
    templates: Optional[List[str]] = None
    # Tokenizer: truncate if longer than context_length
    tokenize_truncate: bool = True
    # Batch size for encode_text (source uses 3000)
    batch_step: int = 3000
    # Device to run encoder on
    device: str = "cuda:0"
    # Optional cache: if True, encoder caches per-category embeddings (same as Classifier.forward)
    use_cache: bool = True


def get_default_config() -> CLIPTextConfig:
    """Default config matching OVDQUO_RN50 and source Classifier/forward_feature."""
    return CLIPTextConfig(
        backbone="CLIP_RN50",
        text_len=15,
        pretrained="",
        templates=None,
        tokenize_truncate=True,
        batch_step=3000,
        device="cuda:0",
        use_cache=True,
    )
