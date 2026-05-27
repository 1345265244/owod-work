# CLIP text embedding pipeline: text -> templates -> tokenize -> encode -> normalized embeddings.
# Config names aligned with source (backbone, text_len, pretrained, etc.).

from .config import CLIPTextConfig, get_default_config
from .prompts import imagenet_templates
from .text_encoder import encode_categories, get_text_embeddings
from .clip_text_encoder import Classifier as _Classifier

__all__ = [
    "CLIPTextConfig",
    "get_default_config",
    "imagenet_templates",
    "encode_categories",
    "get_text_embeddings",
    "build_encoder",
]


def build_encoder(config: CLIPTextConfig = None):
    """Build CLIP text encoder from config (same params as source Classifier)."""
    cfg = config or get_default_config()
    encoder = _Classifier(
        model_name=cfg.backbone,
        token_len=cfg.text_len,
        pretrained=cfg.pretrained or None,
    )
    return encoder.to(cfg.device)
