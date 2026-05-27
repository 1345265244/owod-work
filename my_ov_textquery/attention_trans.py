"""
Minimal attention helper used by sample_feature_rn in OV-DQUO.
Copied from models/transformer/attention.py: multi_head_attention_forward_trans.
"""

import torch
from torch import Tensor
from torch.nn.functional import linear, softmax, dropout


def multi_head_attention_forward_trans(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    embed_dim_to_check: int,
    num_heads: int,
    in_proj_weight: Tensor,
    in_proj_bias: Tensor,
    bias_k,
    bias_v,
    add_zero_attn: bool,
    dropout_p: float,
    out_proj_weight: Tensor,
    out_proj_bias: Tensor,
    training: bool = True,
    key_padding_mask=None,
    need_weights: bool = True,
    attn_mask=None,
    use_separate_proj_weight: bool = False,
    q_proj_weight=None,
    k_proj_weight=None,
    v_proj_weight=None,
    static_k=None,
    static_v=None,
    out_dim: int = None,
    gaussian=None,
):
    # OV-DQUO's usage passes tensors shaped: query/key/value = [bs, embed_dim, len]
    bsz, embed_dim, tgt_len = query.size()
    assert embed_dim == embed_dim_to_check
    assert key.size(0) == value.size(0) and key.size(2) == value.size(2)

    head_dim = embed_dim // num_heads
    v_head_dim = out_dim // num_heads
    assert head_dim * num_heads == embed_dim
    scaling = float(head_dim) ** -0.5

    q = query * scaling
    k = key
    v = value

    q = q.contiguous().view(bsz * num_heads, head_dim, tgt_len)
    k = k.contiguous().view(bsz * num_heads, head_dim, -1)
    v = v.contiguous().view(bsz * num_heads, v_head_dim, -1)

    src_len = k.size(0)
    attn_output_weights = torch.bmm(q.transpose(1, 2), k)
    attn_output_weights = softmax(attn_output_weights, dim=-1)
    if dropout_p > 0:
        attn_output_weights = dropout(attn_output_weights, p=dropout_p, training=training)

    attn_output = torch.bmm(attn_output_weights, v.transpose(1, 2))
    attn_output = attn_output.transpose(0, 1).contiguous().view(tgt_len, bsz, out_dim)
    attn_output = linear(attn_output, out_proj_weight, out_proj_bias)

    if need_weights:
        attn_output_weights = attn_output_weights.view(bsz, num_heads, tgt_len, src_len)
        return attn_output, attn_output_weights.sum(dim=1) / num_heads
    return attn_output, None

