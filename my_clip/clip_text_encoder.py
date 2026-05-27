"""
Self-contained CLIP text encoder (Classifier) for my_clip.
Copied and simplified from models/backbone/base.py, but only keeps the text tower.
"""

from typing import List
import os

import torch
import torch.nn as nn

from .clip_text import _MODELS, _download, available_models, tokenize
from .prompts import imagenet_templates
from .clip_transformer import Transformer

from .clip_layers import LayerNorm
import json
import time
import hashlib


class Classifier(torch.nn.Module):
    def __init__(self, model_name: str, token_len: int = 77, pretrained: str = None):
        super().__init__()
        self.cache = {}
        self._debug_printed_categories = False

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
        embed_dim = state_dict["text_projection"].shape[1]
        self.context_length = token_len
        self.vocab_size = state_dict["token_embedding.weight"].shape[0]
        transformer_width = state_dict["ln_final.weight"].shape[0]
        transformer_heads = transformer_width // 64
        transformer_layers = len(
            set(
                k.split(".")[2]
                for k in state_dict
                if k.startswith("transformer.resblocks")
            )
        )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
        )

        self.token_embedding = nn.Embedding(self.vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, transformer_width)
        )
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(
            torch.empty(transformer_width, embed_dim)
        )

        # load weights from CLIP state_dict
        self.transformer.load_state_dict(
            {
                k.replace("transformer.", ""): v
                for k, v in state_dict.items()
                if k.startswith("transformer.")
            }
        )
        self.token_embedding.load_state_dict(
            {
                k.replace("token_embedding.", ""): v
                for k, v in state_dict.items()
                if "token_embedding" in k
            }
        )
        self.ln_final.load_state_dict(
            {
                k.replace("ln_final.", ""): v
                for k, v in state_dict.items()
                if "ln_final" in k
            }
        )
        self.positional_embedding.data = state_dict["positional_embedding"]
        self.text_projection.data = state_dict["text_projection"]

        for v in self.parameters():
            v.requires_grad_(False)

    def build_attention_mask(self):
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(text)
        x = x + self.positional_embedding[: self.context_length]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection.to(
            x.dtype
        )
        return x

    def forward_feature(self, category_list: List[str]) -> torch.Tensor:
        templates = imagenet_templates
        texts = [
            template.format(category)
            for category in category_list
            for template in templates
        ]
        tokens = tokenize(
            texts, context_length=self.context_length, truncate=True
        ).to(self.positional_embedding.device)
        class_embeddings = []
        cursor = 0
        step = 3000
        while cursor < tokens.shape[0]:
            class_embeddings.append(self.encode_text(tokens[cursor : cursor + step]))
            cursor += step
        class_embeddings = torch.cat(class_embeddings)
        class_embeddings = class_embeddings / class_embeddings.norm(
            dim=-1, keepdim=True
        )
        class_embeddings = class_embeddings.unflatten(
            0, (len(category_list), len(templates))
        )
        class_embedding = class_embeddings.mean(dim=1)
        class_embedding = class_embedding / class_embedding.norm(
            dim=-1, keepdim=True
        )
        return class_embedding

    def forward(self, category_list: List[str]) -> torch.Tensor:
        new_category = [
            category for category in category_list if category not in self.cache
        ]
        with torch.no_grad():
            if new_category:
                new_class_embedding = self.forward_feature(new_category)
                for category, feat in zip(new_category, new_class_embedding):
                    self.cache[category] = feat.to("cpu")
        class_embedding = torch.stack(
            [self.cache[category] for category in category_list]
        ).to(self.positional_embedding.device)

        return class_embedding

