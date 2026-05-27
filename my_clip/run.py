# Example: run full pipeline (text -> templates -> tokenize -> embed) with default config.
# Usage (from repo root): python -m my_clip.run [optional: comma-separated categories]

import sys
import torch

from .config import get_default_config
from .text_encoder import get_text_embeddings


def main():
    cfg = get_default_config()
    if len(sys.argv) > 1:
        categories = [s.strip() for s in sys.argv[1].split(",")]
    else:
        categories = ["dog", "cat", "car"]
    print("Config:", cfg.backbone, cfg.text_len, cfg.pretrained, cfg.batch_step)
    print("Categories:", categories)
    emb = get_text_embeddings(categories, cfg)
    print("Embeddings shape:", emb.shape)
    print("Norm per row:", emb.norm(dim=-1).tolist())


if __name__ == "__main__":
    main()
