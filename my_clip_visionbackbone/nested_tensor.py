"""
Minimal NestedTensor for vision backbone portability.
Matches the subset used by BackboneBase/Joiner:
 - tensors: Tensor[B,C,H,W]
 - mask: BoolTensor[B,H,W]
 - decompose() -> (tensors, mask)
"""

from dataclasses import dataclass
import torch


@dataclass
class NestedTensor:
    tensors: torch.Tensor
    mask: torch.Tensor

    def to(self, device):
        cast_mask = self.mask.to(device)
        return NestedTensor(self.tensors.to(device), cast_mask)

    def decompose(self):
        return self.tensors, self.mask

