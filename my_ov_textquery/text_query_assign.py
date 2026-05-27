"""
Packaging of OVDeformableTransformer.text_query_assign (models/transformer/ov_deformable_transformer.py:179-238)
with its required helpers, so it can be migrated.

Behavior and parameter names follow the original source.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from .attention_trans import multi_head_attention_forward_trans as MHA_woproj
from .box_ops import box_cxcywh_to_xyxy, box_iou
from .config import TextQueryConfig, get_default_config


# Copied from models/transformer/base.py
COCO_INDEX = [4, 5, 11, 12, 15, 16, 21, 23, 27, 29, 32, 34, 45, 47, 54, 58, 63]

# LVIS_INDEX is long; keep identical list as source by importing from file at runtime if needed.
# Here we embed the full list for portability.
LVIS_INDEX = [
    12, 13, 16, 19, 20, 29, 30, 37, 38, 39, 41, 48, 50, 51, 62, 68, 70, 77,
    81, 84, 92, 104, 105, 112, 116, 118, 122, 125, 129, 130, 135, 139, 141,
    143, 146, 150, 154, 158, 160, 163, 166, 171, 178, 181, 195, 201, 208,
    209, 213, 214, 221, 222, 230, 232, 233, 235, 236, 237, 239, 243, 244,
    246, 249, 250, 256, 257, 261, 264, 265, 268, 269, 274, 280, 281, 286,
    290, 291, 293, 294, 299, 300, 301, 303, 306, 309, 312, 315, 316, 320,
    322, 325, 330, 332, 347, 348, 351, 352, 353, 354, 356, 361, 363, 364,
    365, 367, 373, 375, 380, 381, 387, 388, 396, 397, 399, 404, 406, 409,
    412, 413, 415, 419, 425, 426, 427, 430, 431, 434, 438, 445, 448, 455,
    457, 466, 477, 478, 479, 480, 481, 485, 487, 490, 491, 502, 505, 507,
    508, 512, 515, 517, 526, 531, 534, 537, 540, 541, 542, 544, 550, 556,
    559, 560, 566, 567, 570, 571, 573, 574, 576, 579, 581, 582, 584, 593,
    596, 598, 601, 602, 605, 609, 615, 617, 618, 619, 624, 631, 633, 634,
    637, 639, 645, 647, 650, 656, 661, 662, 663, 664, 670, 671, 673, 677,
    685, 687, 689, 690, 692, 701, 709, 711, 713, 721, 726, 728, 729, 732,
    742, 751, 753, 754, 757, 758, 763, 768, 771, 777, 778, 782, 783, 784,
    786, 787, 791, 795, 802, 804, 807, 810, 815, 817, 819, 820, 821, 822,
    824, 825, 826, 827, 829, 832, 837, 840, 841, 842, 844, 847, 850, 854,
    856, 857, 860, 861, 863, 865, 866, 868, 869, 872, 873, 874, 876, 879,
    880, 882, 887, 888, 892, 894, 897, 898, 900, 901, 905, 907, 913, 914,
    916, 917, 918, 919, 922, 925, 929, 930, 932, 933, 934, 935, 936, 937,
    938, 941, 942, 943, 944, 945, 946, 947, 948, 949, 950, 951, 952, 953,
    954, 955, 956, 957, 958, 959, 960, 961, 962, 963, 964, 965, 966, 967,
    968, 969, 970, 971, 972, 973, 974, 975, 976, 977, 978, 979, 980, 981,
    982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995,
    996, 997, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007,
    1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018,
    1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029,
    1030, 1031, 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039, 1040,
    1041, 1042, 1043, 1044, 1045, 1046, 1047, 1048, 1049, 1050, 1051,
    1052, 1053, 1054, 1055, 1056, 1057, 1074, 1079, 1083, 1115, 1117,
    1118, 1123, 1125, 1128, 1134, 1143, 1144, 1145, 1147, 1149, 1156,
    1157, 1158, 1164, 1166, 1192
]


class MLP(nn.Module):
    """Copied from models/ov_dquo/utils.py (MLP)."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


@torch.no_grad()
def sample_feature_vit(sizes, pred_boxes, features, unflatten=True):
    rpn_boxes = [box_cxcywh_to_xyxy(pred) for pred in pred_boxes]
    for i in range(len(rpn_boxes)):
        rpn_boxes[i][:, [0, 2]] = rpn_boxes[i][:, [0, 2]] * sizes[i][0]
        rpn_boxes[i][:, [1, 3]] = rpn_boxes[i][:, [1, 3]] * sizes[i][1]
        rpn_boxes[i] = rpn_boxes[i].to(dtype=features.dtype)
    roi_features = torchvision.ops.roi_align(
        features,
        rpn_boxes,
        output_size=(1, 1),
        spatial_scale=1.0,
        aligned=True,
    )[..., 0, 0]
    normalized_roi_features = F.normalize(roi_features, dim=-1, p=2)
    if unflatten:
        normalized_roi_features = normalized_roi_features.unflatten(
            0, (features.size(0), -1)
        )
    return normalized_roi_features


def _get_backbone0(backbone):
    # OV-DQUO passes Joiner (nn.Sequential) so backbone[0] is ResNetCLIP.
    # Accept either Sequential or ResNetCLIP-like directly.
    try:
        return backbone[0]
    except Exception:
        return backbone


@torch.no_grad()
def sample_feature_rn(
    sizes,
    pred_boxes,
    features,
    cfg: TextQueryConfig,
    backbone,
    extra_conv: bool = False,
    source_level: str = "res5",
    unflatten: bool = True,
):
    rpn_boxes = [box_cxcywh_to_xyxy(pred) for pred in pred_boxes]
    for i in range(len(rpn_boxes)):
        rpn_boxes[i][:, [0, 2]] = rpn_boxes[i][:, [0, 2]] * sizes[i][0]
        rpn_boxes[i][:, [1, 3]] = rpn_boxes[i][:, [1, 3]] * sizes[i][1]
    reso = 18 if "RN50x4" in cfg.backbone else 14

    backbone0 = _get_backbone0(backbone)

    # roi_align requires rois dtype == input dtype
    roi_dtype = features.dtype
    rpn_boxes = [b.to(dtype=roi_dtype) for b in rpn_boxes]

    if extra_conv:
        # Keep the spatial size compatible with CLIP attn_pool after extra stages.
        # - res4 -> layer4(stride2): need input ~2x final grid => reso
        # - res3 -> layer3(stride2) + layer4(stride2): need input ~4x final grid => reso*2
        roi_out = reso * 2 if source_level == "res3" else reso
        roi_features = torchvision.ops.roi_align(
            features,
            rpn_boxes,
            output_size=(roi_out, roi_out),
            spatial_scale=1.0,
            aligned=True,
        )
        # Bring lower-stage features to res5 space before attn_pool.
        if source_level == "res3":
            roi_features = backbone0.layer3(roi_features)
            roi_features = backbone0.layer4(roi_features)
        elif source_level == "res4":
            roi_features = backbone0.layer4(roi_features)
        else:
            # res5 already in correct stage; keep as-is
            pass
        roi_features = backbone0.attn_pool(roi_features, None)
    else:
        features_hwcn = features.permute(0, 2, 3, 1)
        attn_pool = backbone0.attn_pool
        q_feat = attn_pool.q_proj(features_hwcn)
        k_feat = attn_pool.k_proj(features_hwcn)
        v_feat = attn_pool.v_proj(features_hwcn)

        positional_emb = attn_pool.positional_embedding
        q_pe = F.linear(positional_emb[:1], attn_pool.q_proj.weight)
        k_pe = F.linear(positional_emb[1:], attn_pool.k_proj.weight)
        v_pe = F.linear(positional_emb[1:], attn_pool.v_proj.weight)
        if q_pe.dim() == 3:
            q_pe = q_pe[0]

        q, k, v = (
            q_feat.permute(0, 3, 1, 2),
            k_feat.permute(0, 3, 1, 2),
            v_feat.permute(0, 3, 1, 2),
        )
        q = torchvision.ops.roi_align(
            q,
            rpn_boxes,
            output_size=(reso // 2, reso // 2),
            spatial_scale=1.0,
            aligned=True,
        )
        k = torchvision.ops.roi_align(
            k,
            rpn_boxes,
            output_size=(reso // 2, reso // 2),
            spatial_scale=1.0,
            aligned=True,
        )
        v = torchvision.ops.roi_align(
            v,
            rpn_boxes,
            output_size=(reso // 2, reso // 2),
            spatial_scale=1.0,
            aligned=True,
        )

        q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
        q = q.mean(-1)  # NC
        q = q + q_pe  # NC

        if k_pe.dim() == 3:
            k = k + k_pe.permute(1, 2, 0)
            v = v + v_pe.permute(1, 2, 0)
        else:
            k = k + k_pe.permute(1, 0).unsqueeze(0).contiguous()
            v = v + v_pe.permute(1, 0).unsqueeze(0).contiguous()

        q = q.unsqueeze(-1)
        roi_features = MHA_woproj(
            q,
            k,
            v,
            k.size(-2),
            attn_pool.num_heads,
            in_proj_weight=None,
            in_proj_bias=None,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=attn_pool.c_proj.weight,
            out_proj_bias=attn_pool.c_proj.bias,
            training=False,
            out_dim=k.size(-2),
            need_weights=False,
        )[0][0]
        roi_features = roi_features.float()

    roi_features = roi_features / roi_features.norm(dim=-1, keepdim=True)
    if unflatten:
        roi_features = roi_features.unflatten(0, (features.size(0), -1))
    return roi_features


@torch.no_grad()
def get_match_pseudo_idx(query, targets, thr: float = 0.5):
    bs, nq = query.shape[:2]
    device = query.device
    pseudo_gt_box = []
    sizes = []
    mask = []
    proposal = query.clone()
    proposal = box_cxcywh_to_xyxy(proposal.flatten(0, 1))
    for t in targets:
        pseudo_mask = t["pseudo_mask"].to(torch.bool)
        bbox = box_cxcywh_to_xyxy(t["boxes"][pseudo_mask])
        pseudo_gt_box.append(bbox)
        sizes.append(len(bbox))
    pseudo_gt_box = torch.cat(pseudo_gt_box, dim=0) if pseudo_gt_box else torch.zeros((0, 4), device=device)
    if pseudo_gt_box.numel() == 0:
        return torch.zeros((bs, nq), dtype=torch.bool, device=device)
    ious = box_iou(proposal, pseudo_gt_box)[0]
    ious = ious.view(bs, nq, -1)
    for i, iou in enumerate(ious.split(sizes, -1)):
        if iou.numel() > 0:
            bs_i_iou = iou[i]
            bs_i_miou = bs_i_iou.max(-1)[0]
            mask.append(bs_i_miou > thr)
        else:
            mask.append(torch.zeros(nq, dtype=torch.bool, device=device))
    return torch.stack(mask, dim=0)


class TextQueryAssigner(nn.Module):
    """
    Drop-in module that implements OVDeformableTransformer.text_query_assign.
    """

    def __init__(self, cfg: Optional[TextQueryConfig] = None):
        super().__init__()
        self.cfg = cfg or get_default_config()
        self.text_proj = MLP(self.cfg.text_dim, 128, self.cfg.hidden_dim, 2)

    def forward(
        self,
        *,
        region_proposals: torch.Tensor,
        raw_visual_feats: Dict[str, Any],
        raw_text_feats: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]] = None,
        backbone=None,
        training: bool = True,
        is_rn: bool = True,
        images_whwh: Optional[torch.Tensor] = None,
        use_level_assign: bool = False,
    ):
        """
        Mirrors original signature semantics:
          - region_proposals: unsigmoid boxes [B, Nq, 4]
          - raw_visual_feats: dict with keys like 'layer4' (ResNet) or 'dense' (ViT)
          - raw_text_feats: text_feature from CLIP text encoder
          - targets: list of dicts, must include 'boxes' and 'pseudo_mask' when pseudo_box enabled
          - backbone: visual backbone (Joiner or ResNetCLIP) used by sample_feature_rn
        """
        use_level_assign = False
        visual_feats = raw_visual_feats
        if isinstance(raw_visual_feats, dict):
            # Normalize possible key styles to Detectron2-like names.
            # - CLIP wrapper may output res{2,3,4,5}
            # - Some paths may still expose layer{1,2,3,4}
            visual_feats = dict(raw_visual_feats)
            if "res3" not in visual_feats and "layer2" in visual_feats:
                visual_feats["res3"] = visual_feats["layer2"]
            if "res4" not in visual_feats and "layer3" in visual_feats:
                visual_feats["res4"] = visual_feats["layer3"]
            if "res5" not in visual_feats and "layer4" in visual_feats:
                visual_feats["res5"] = visual_feats["layer4"]
        if is_rn:
            # Strict switch:
            # - use_level_assign=True  -> multi-scale (res3/res4/res5)
            # - use_level_assign=False -> single-scale (res5)
            if bool(use_level_assign):
                need = ("res3", "res4", "res5")
                missing = [k for k in need if k not in visual_feats]
                if missing:
                    raise KeyError(
                        f"use_level_assign=True requires raw_visual_feats contain {need}, missing={missing}"
                    )
                src_feature = None
            else:
                src_feature = visual_feats["res5"]
        else:
            src_feature = visual_feats["dense"]

        # text_feature: [K, D] coming from CLIP text encoder.
        # In OV-DQUO 源码里，视觉/文本特征都是做了 L2 norm 后再点乘，相当于余弦相似度。
        # This code path extracts the useful "projected_text/query_features" logic
        # without enabling pseudo-box or class-factor branches.
        text_feature = raw_text_feats

        # In this codebase, visual feats are plain Tensor[B,C,Hf,Wf] (no padding mask).
        # `region_proposals` is normalized cxcywh in [0,1] (caller already normalized).
        if is_rn:
            if src_feature is not None:
                B, _, Hf, Wf = src_feature.shape
                sizes = [(Wf, Hf) for _ in range(B)]
                roi_features = sample_feature_rn(
                    sizes,
                    region_proposals,
                    src_feature,
                    self.cfg,
                    backbone,
                )
            else:
                # Level assignment between res3/res4/res5 using Detectron2 pooler rule:
                # level = floor(canonical_level + log2(box_size / canonical_box_size))
                # with canonical_level=4, canonical_box_size=224, clamped to [3,5].
                if images_whwh is None:
                    raise RuntimeError("images_whwh is required when use_level_assign=True")
                if images_whwh.dim() != 2 or images_whwh.size(-1) != 4:
                    raise RuntimeError(f"Expected images_whwh shape [B,4], got {tuple(images_whwh.shape)}")

                B, Nq, _ = region_proposals.shape
                # Compute sqrt(area) in input pixels (use padded size from caller).
                W = images_whwh[:, 0].clamp_min(1e-6)  # [B]
                H = images_whwh[:, 1].clamp_min(1e-6)  # [B]
                w_pix = region_proposals[..., 2] * W[:, None]
                h_pix = region_proposals[..., 3] * H[:, None]
                s = (w_pix * h_pix).clamp_min(1e-6).sqrt()  # [B,Nq]

                # Detectron2 assign_boxes_to_levels equivalent.
                canonical_scale = 224.0
                canonical_level = 4.0
                eps = 1e-8
                lvl = torch.floor(canonical_level + torch.log2(s / canonical_scale + eps)).to(torch.int64)
                lvl = lvl.clamp(min=3, max=5)  # 3->res3, 4->res4, 5->res5

                # Pool features per-level then stitch back.
                # res3 -> extra_conv=True (layer3+layer4+attn_pool)
                res3 = visual_feats["res3"]
                B3, _, H3, W3 = res3.shape
                assert B3 == B
                sizes3 = [(W3, H3) for _ in range(B)]
                # res4 -> extra_conv=True (layer4+attn_pool)
                res4 = visual_feats["res4"]
                B4, _, H4, W4 = res4.shape
                assert B4 == B
                sizes4 = [(W4, H4) for _ in range(B)]
                # res5 -> extra_conv=False
                res5 = visual_feats["res5"]
                B5, _, H5, W5 = res5.shape
                assert B5 == B
                sizes5 = [(W5, H5) for _ in range(B)]

                # Detectron2 pooler style: only pool queries assigned to each level.
                # This avoids computing 3 full branches (f3/f4/f5) for all queries.
                B, Nq, _ = region_proposals.shape
                roi_features = None

                level_cfg = {
                    3: (res3, sizes3, True, "res3"),
                    4: (res4, sizes4, True, "res4"),
                    5: (res5, sizes5, False, "res5"),
                }

                for b in range(B):
                    lvl_b = lvl[b]  # [Nq]
                    for lev in (3, 4, 5):
                        q_idx = torch.where(lvl_b == lev)[0]
                        if q_idx.numel() == 0:
                            continue
                        feat_l, sizes_l, extra_l, src_l = level_cfg[lev]
                        # Pool only selected proposals of current image+level.
                        props_sel = region_proposals[b : b + 1, q_idx, :]  # [1, n_sel, 4]
                        feat_sel = feat_l[b : b + 1]  # [1, C, H, W]
                        pooled = sample_feature_rn(
                            [sizes_l[b]],
                            props_sel,
                            feat_sel,
                            self.cfg,
                            backbone,
                            extra_conv=extra_l,
                            source_level=src_l,
                        )  # [1, n_sel, D]
                        if roi_features is None:
                            roi_features = pooled.new_zeros((B, Nq, pooled.shape[-1]))
                        roi_features[b, q_idx] = pooled[0]

                if roi_features is None:
                    # No proposals edge-case.
                    roi_features = region_proposals.new_zeros((B, Nq, text_feature.shape[-1]))
        else:
            B, _, Hf, Wf = src_feature.shape
            sizes = [(Wf, Hf) for _ in range(B)]
            roi_features = sample_feature_vit(
                sizes,
                region_proposals,
                src_feature,
            )

        # Cosine-similarity logits between region features and text features.
        # Shape: [B, Nq, K]
        outputs_class = roi_features @ text_feature.t()

        # ---- Extracted useful parts from OV-DQUO (projected_text / query_features) ----
        # projected_text: [K, hidden_dim]
        projected_text = self.text_proj(text_feature)

        # classes_: [B, Nq] from temperature-scaled softmax (matches earlier debug logic)
        with torch.no_grad():
            probs = (outputs_class * 100.0).softmax(dim=-1)
            classes_ = probs.max(dim=-1)[1]

        # query_features: [B, Nq, hidden_dim]
        query_features = (
            F.one_hot(classes_, num_classes=text_feature.size(0)).to(projected_text.dtype)
            @ projected_text
        )

        # Cache for downstream debug/consumption without changing return signature.


        return outputs_class,query_features

