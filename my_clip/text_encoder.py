# Full pipeline: text -> templates -> tokenize -> encode -> normalize -> mean over templates.
# Uses same Classifier (text tower) and tokenize as source; config drives templates and batching.

import torch
from typing import List, Optional

from .config import CLIPTextConfig, get_default_config
from .prompts import imagenet_templates
from .clip_text import tokenize
from .clip_text_encoder import Classifier


def _build_encoder_from_config(cfg: CLIPTextConfig):
    """Build CLIP text encoder (Classifier) with source-aligned params, self-contained in my_clip."""
    encoder = Classifier(
        model_name=cfg.backbone,
        token_len=cfg.text_len,
        pretrained=cfg.pretrained if cfg.pretrained else None,
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder = encoder.to(cfg.device)
    return encoder


def _texts_from_templates(category_list: List[str], templates: List[str]) -> List[str]:
    """Build [template.format(category) for category in ... for template in ...] (same order as source)."""
    return [
        template.format(category)
        for category in category_list
        for template in templates
    ]


def encode_categories(
    encoder,
    category_list: List[str],
    cfg: Optional[CLIPTextConfig] = None,
    *,
    templates: Optional[List[str]] = None,
    context_length: Optional[int] = None,
    truncate: Optional[bool] = None,
    batch_step: Optional[int] = None,
    device: Optional[str] = None,
) -> torch.Tensor:
    """
    From category names to final text embeddings:
      1) Expand with templates -> list of strings
      2) Tokenize (context_length, truncate)
      3) Encode in batches -> normalize -> mean over templates -> normalize again

    Uses config defaults for any omitted argument.
    """
    cfg = cfg or get_default_config()
    templates = templates if templates is not None else (cfg.templates or imagenet_templates)
    context_length = context_length if context_length is not None else cfg.text_len
    truncate = truncate if truncate is not None else cfg.tokenize_truncate
    batch_step = batch_step if batch_step is not None else cfg.batch_step
    dev = device or cfg.device

    # 1) Templates -> texts
    texts = _texts_from_templates(category_list, templates)
    # 2) Tokenize
    tokens = tokenize(texts, context_length=context_length, truncate=truncate).to(dev)
    # 3) Encode in batches
    class_embeddings = []
    cursor = 0
    while cursor < tokens.shape[0]:
        end = min(cursor + batch_step, tokens.shape[0])
        class_embeddings.append(encoder.encode_text(tokens[cursor:end]))
        cursor = end
    class_embeddings = torch.cat(class_embeddings, dim=0)
    # Normalize
    class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
    # Unflatten: (num_categories * num_templates, dim) -> (num_categories, num_templates, dim)
    class_embeddings = class_embeddings.unflatten(0, (len(category_list), len(templates)))
    # Mean over templates, then normalize again (same as source forward_feature)
    class_embedding = class_embeddings.mean(dim=1)
    class_embedding = class_embedding / class_embedding.norm(dim=-1, keepdim=True)
    return class_embedding


# Optional cache keyed by (tuple(category_list), tuple(templates), context_length, truncate)
_encode_cache = {}


def get_text_embeddings(
    category_list: List[str],
    config: Optional[CLIPTextConfig] = None,
    *,
    encoder=None,
    use_cache: Optional[bool] = None,
) -> torch.Tensor:
    """
    Single entry point: category names -> text embeddings.
    Builds encoder from config if not provided. If use_cache (default from config),
    caches result for (category_list, templates, text_len, truncate).
    """
    cfg = config or get_default_config()
    use_cache = use_cache if use_cache is not None else cfg.use_cache

    if encoder is None:
        encoder = _build_encoder_from_config(cfg)

    templates = cfg.templates or imagenet_templates
    cache_key = (tuple(category_list), tuple(templates), cfg.text_len, cfg.tokenize_truncate)
    if use_cache and cache_key in _encode_cache:
        return _encode_cache[cache_key].to(cfg.device)

    with torch.no_grad():
        out = encode_categories(encoder, category_list, cfg)

    if use_cache:
        _encode_cache[cache_key] = out.cpu()

    return out
