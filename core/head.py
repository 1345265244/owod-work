import copy
import math
import os
import re
import time

import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torchvision.utils import make_grid
from einops import rearrange
import cv2

try:
    import cmapy
except ImportError:
    cmapy = None

from detectron2.modeling.poolers import ROIPooler
from detectron2.structures import Boxes
from detectron2.data import MetadataCatalog
from .util.box_ops import box_xyxy_to_cxcywh, box_cxcywh_to_xyxy, box_iou

_DEFAULT_SCALE_CLAMP = math.log(100000.0 / 16)


def _record_pred_iou_reg_corr(
    pred_bboxes_flat: torch.Tensor,
    reg_obj_feature: torch.Tensor,
    targets,
    N: int,
    nr_boxes: int,
    *,
    iou_thr: float = 0.3,
) -> None:
    """
    Max IoU per proposal vs GT (boxes_xyxy), keep pairs with IoU > iou_thr.
    Append CSV rows (batch, box_idx, max_iou, reg_obj_feature) and batch Pearson r when n>=2.
    """
    if targets is None or not isinstance(targets, (list, tuple)):
        return
    log_path = os.getenv("REG_IOU_CORR_LOG", "reg_iou_corr_log.csv")
    pred_bboxes_flat = pred_bboxes_flat.detach()
    reg_obj_feature = reg_obj_feature.detach()
    pred_v = pred_bboxes_flat.view(N, nr_boxes, -1)
    reg_v = reg_obj_feature.view(N, nr_boxes, -1)[..., 0]
    rows = []
    iou_list = []
    reg_list = []
    for b in range(N):
        if b >= len(targets):
            break
        tgt = targets[b]
        if not isinstance(tgt, dict):
            continue
        gt = tgt.get("boxes_xyxy", None)
        if gt is None or (not isinstance(gt, torch.Tensor)) or gt.numel() == 0:
            continue
        gt = gt.to(device=pred_v.device, dtype=pred_v.dtype)
        pred_b = pred_v[b]
        iou_mat, _ = box_iou(pred_b, gt)
        max_iou, _ = iou_mat.max(dim=1)
        mask = max_iou > float(iou_thr)
        if not mask.any():
            continue
        for bi in torch.where(mask)[0].tolist():
            iouv = float(max_iou[bi].item())
            rv = float(reg_v[b, bi].item())
            rows.append((b, bi, iouv, rv))
            iou_list.append(iouv)
            reg_list.append(rv)
    if not rows:
        return
    corr = None
    if len(iou_list) >= 2:
        a = np.asarray(iou_list, dtype=np.float64)
        r = np.asarray(reg_list, dtype=np.float64)
        if np.std(a) > 1e-12 and np.std(r) > 1e-12:
            corr = float(np.corrcoef(a, r)[0, 1])
    try:
        write_header = not os.path.exists(log_path)
        with open(log_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("batch,box_idx,max_iou,reg_obj_feature\n")
            for b, bi, iouv, rv in rows:
                f.write(f"{b},{bi},{iouv:.6f},{rv:.6f}\n")
            if corr is not None:
                f.write(f"# batch_pearson_r,{corr:.6f},n={len(rows)}\n")
    except Exception:
        pass


def _record_pred_iou_objness_stats(
    pred_bboxes_flat: torch.Tensor,
    objectness: torch.Tensor,
    targets,
    uk_targets,
    N: int,
    nr_boxes: int,
    *,
    iou_pos_thr: float = 0.4,
) -> None:
    """
    For each proposal, compute IoU against both `targets` and `uk_targets`.
    - If max IoU with all boxes (targets + uk_targets) is <= 0, record only objectness.
    - If max IoU >= iou_pos_thr, record max IoU and objectness.
    """
    if targets is None or not isinstance(targets, (list, tuple)):
        return

    log_path = os.getenv("OBJ_IOU_LOG", "obj_iou_objness_log.csv")

    pred_v = pred_bboxes_flat.detach().view(N, nr_boxes, -1)
    obj_v = objectness.detach().view(N, nr_boxes, -1)[..., 0]

    rows = []

    has_uk = isinstance(uk_targets, (list, tuple)) and len(uk_targets) == len(targets)

    for b in range(N):
        if b >= len(targets):
            break

        gt_boxes_list = []

        tgt = targets[b]
        if isinstance(tgt, dict):
            gt = tgt.get("boxes_xyxy", None)
            if gt is not None and isinstance(gt, torch.Tensor) and gt.numel() > 0:
                gt_boxes_list.append(gt)

        if has_uk:
            uk_tgt = uk_targets[b]
            if isinstance(uk_tgt, dict):
                uk_gt = uk_tgt.get("boxes_xyxy", None)
                if uk_gt is not None and isinstance(uk_gt, torch.Tensor) and uk_gt.numel() > 0:
                    gt_boxes_list.append(uk_gt)

        if not gt_boxes_list:
            continue

        gt_all = torch.cat(gt_boxes_list, dim=0).to(device=pred_v.device, dtype=pred_v.dtype)
        pred_b = pred_v[b]

        iou_mat, _ = box_iou(pred_b, gt_all)
        max_iou, _ = iou_mat.max(dim=1)

        for bi in range(pred_b.shape[0]):
            iouv = float(max_iou[bi].item())
            obj = float(obj_v[b, bi].item())

            if iouv <= 0.0:
                # IoU <= 0 with both gt and uk boxes: record only objectness (IoU stored as 0.0).
                rows.append((b, bi, 0.0, obj, "bg"))
            elif iouv >= float(iou_pos_thr):
                # High-overlap positives: record IoU and objectness.
                rows.append((b, bi, iouv, obj, "pos"))

    if not rows:
        return

    try:
        write_header = not os.path.exists(log_path)
        with open(log_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("batch,box_idx,max_iou,objectness,tag\n")
            for b, bi, iouv, obj, tag in rows:
                f.write(f"{b},{bi},{iouv:.6f},{obj:.6f},{tag}\n")
    except Exception:
        pass


class Dense(nn.Module):
    """A fully connected layer that reshapes outputs to feature maps."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.dense = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.dense(x)


class DynamicHead(nn.Module):

    def __init__(self, cfg, roi_input_shape):
        super().__init__()

        # Optional: OV-DQUO style CLIP text classifier (text -> embedding only).
        self.text_classifier = None
        self.textquery_cfg = None
        self.text_categories = None
        self.thing_classes_full = None
        self.text_features = None
        self.text_categories_runtime = None
        self.text_query_assigner = None
        # Cache for VOC-only attribute phrases (M-OWOD-attributes.txt or legacy 属性文本.txt)
        self._voc_attribute_list = None
        if bool(getattr(cfg.MODEL, "OV_TEXTQUERY", None) and cfg.MODEL.OV_TEXTQUERY.ENABLED):
            try:
                from my_ov_textquery import get_default_config as _get_tq_cfg
                from my_ov_textquery import build_classifier as _build_classifier
            except Exception:
                _get_tq_cfg = None
                _build_classifier = None

            if _get_tq_cfg is not None:
                tq_cfg = _get_tq_cfg()
                tq_cfg.backbone = str(cfg.MODEL.CLIP_BACKBONE.NAME)
                tq_cfg.text_len = int(cfg.MODEL.OV_TEXTQUERY.TEXT_LEN)
                tq_cfg.pretrained = str(cfg.MODEL.OV_TEXTQUERY.PRETRAINED)
                tq_cfg.wildcard = str(cfg.MODEL.OV_TEXTQUERY.WILDCARD)
                self.textquery_cfg = tq_cfg
                if _build_classifier is not None:
                    self.text_classifier = _build_classifier(tq_cfg)
                    # Keep consistent with OV-DQUO usage: eval + frozen
                    # self.text_classifier.eval()
                    # for p in self.text_classifier.parameters():
                    #     p.requires_grad_(False)
                    # Move to model device
                    try:
                        dev = torch.device(cfg.MODEL.DEVICE)
                        self.text_classifier.to(dev)
                    except Exception:
                        pass

                    # Categories come from the registered dataset metadata (e.g. core/pascal_voc.py sets thing_classes).
                    # 这里只保留“当前 task 中的已知类”，依据 TEST.PREV_INTRODUCED_CLS / TEST.CUR_INTRODUCED_CLS，
                    # 并显式排除最后那个 unknown 类。
                    try:
                        dataset_names = list(getattr(cfg.DATASETS, "TRAIN", []))
                        if dataset_names:
                            meta = MetadataCatalog.get(dataset_names[0])
                            thing_classes = list(getattr(meta, "thing_classes", []))
                            self.thing_classes_full = thing_classes
                            num_all = len(thing_classes)
                            # 最后一个通常是 unknown
                            last_valid = max(num_all - 1, 1)

                            prev_introduced = int(getattr(cfg.TEST, "PREV_INTRODUCED_CLS", 0))
                            cur_introduced = int(getattr(cfg.TEST, "CUR_INTRODUCED_CLS", last_valid))
                            mask_flag = int(getattr(cfg.TEST, "MASK", 1))

                            if mask_flag == 1:
                                # 与 pascal_voc.load_voc_instances 中 allowed_class 的逻辑保持一致
                                end = min(prev_introduced + cur_introduced, last_valid)
                                allowed_idx = list(range(0, end))
                            else:
                                start = min(prev_introduced, last_valid)
                                end = min(prev_introduced + cur_introduced, last_valid)
                                allowed_idx = list(range(start, end))

                            self.text_categories = [thing_classes[i] for i in allowed_idx]
                        else:
                            self.text_categories = None
                    except Exception:
                        self.text_categories = None

        # Build RoI.
        box_pooler = self._init_box_pooler(cfg, roi_input_shape)
        self.box_pooler = box_pooler

        # Build heads.
        num_classes = cfg.MODEL.NUM_CLASSES
        d_model = cfg.MODEL.HIDDEN_DIM
        dim_feedforward = cfg.MODEL.DIM_FEEDFORWARD
        nhead = cfg.MODEL.NHEADS
        dropout = cfg.MODEL.DROPOUT
        activation = cfg.MODEL.ACTIVATION
        num_heads = cfg.MODEL.NUM_HEADS
        self.head_series = nn.ModuleList([
            RCNNHead(cfg, d_model, num_classes, dim_feedforward, nhead, dropout, activation)
            for i in range(num_heads)
        ])
        self.num_heads = num_heads
        self.return_intermediate = cfg.MODEL.DEEP_SUPERVISION

        # Gaussian random feature embedding layer for time
        self.d_model = d_model

        # Init parameters.
        self.num_classes = num_classes
        prior_prob = cfg.MODEL.PRIOR_PROB
        self.bias_value = -math.log((1 - prior_prob) / prior_prob)
        self._reset_parameters()

        # Also init TextQueryAssigner here (projection head lives inside it).
        # Put it AFTER `_reset_parameters()` to avoid being re-initialized by DynamicHead's init.
        if self.textquery_cfg is not None:
            try:
                from my_ov_textquery import TextQueryAssigner
            except Exception:
                TextQueryAssigner = None

            if TextQueryAssigner is not None:
                # Align assigner's hidden_dim with detector hidden dim
                self.textquery_cfg.hidden_dim = int(self.d_model)
                self.text_query_assigner = TextQueryAssigner(self.textquery_cfg)
                # Default: treat assigner as a frozen helper module.
                # Otherwise its params may be unused in loss and break DDP reduction.
                self.text_query_assigner.eval()
                for p in self.text_query_assigner.parameters():
                    p.requires_grad_(False)
                try:
                    dev = torch.device(cfg.MODEL.DEVICE)
                    self.text_query_assigner.to(dev)
                except Exception:
                    pass

    def _reset_parameters(self):
        # init parameters for detector heads only.
        # IMPORTANT: do NOT re-init pretrained modules (e.g. CLIP text tower).
        for name, p in self.named_parameters():
            if name.startswith("text_classifier."):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

            if p.shape[-1] == self.num_classes or p.shape[-1] == self.num_classes + 1:
                nn.init.constant_(p, self.bias_value)

    @staticmethod
    def _init_box_pooler(cfg, input_shape):

        in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pooler_scales = tuple(1.0 / input_shape[k].stride for k in in_features)
        sampling_ratio = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        pooler_type = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE

        # If StandardROIHeads is applied on multiple feature maps (as in FPN),
        # then we share the same predictors and therefore the channel counts must be the same
        in_channels = [input_shape[f].channels for f in in_features]
        # Check all channel counts are equal
        assert len(set(in_channels)) == 1, in_channels

        box_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        return box_pooler

    def forward(
        self,
        features,
        init_bboxes,
        t,
        init_features,
        vision_backboneft=None,
        backbone=None,
        images_whwh=None,
        images_whwh_padded=None,
        targets=None,
        imagetensor=None,
        sam_prior_boxes=None,
        sam_prior_features=None,
        uk_targets=None,
    ):

        inter_class_logits = []
        inter_objectness = []
        inter_pred_bboxes = []

        bs = len(features[0])
        bboxes = init_bboxes
        num_boxes = bboxes.shape[1]

        if init_features is not None:
            init_features = init_features[None].repeat(1, bs, 1)
            proposal_features = init_features.clone()
        else:
            proposal_features = None

        # Text-query / attribute logic is handled in detector-side visualization only.
        text_features = None

        for head_idx, rcnn_head in enumerate(self.head_series):
            # Multi-modal interaction (vision-text) using current proposals `bboxes`.
            # Intentionally placed here (before rcnn_head) as the insertion point
            class_logits, objectness, pred_bboxes, proposal_features = rcnn_head(
                features, bboxes, proposal_features, self.box_pooler, sam_prior_boxes, sam_prior_features,targets=targets,uk_targets=uk_targets
            )  # 是否在这里插入判断条件，将多模态交互在此进行？

            if self.return_intermediate:
                inter_class_logits.append(class_logits)
                inter_objectness.append(objectness)
                inter_pred_bboxes.append(pred_bboxes)
            bboxes = pred_bboxes.detach()

        if self.return_intermediate:
            return torch.stack(inter_class_logits), torch.stack(inter_objectness), torch.stack(inter_pred_bboxes),proposal_features

        return class_logits[None], objectness[None], pred_bboxes[None]

    @staticmethod
    def _parse_attribute_text_file(
        txt_path: str,
        section_name: str = "VOC_CLASS_NAMES",
        *,
        all_sections: bool = False,
    ):
        """
        Parse attribute phrases from a text file (e.g. `M-OWOD-attributes.txt` or `属性文本.txt`).

        - If all_sections=False: reads only the `section_name` block and stops at the next
          "*_CLASS_NAMES" header (legacy behavior).
        - If all_sections=True: scans the whole file; every bullet line
          "•   class: phrase1; phrase2, ..." contributes phrases (M-OWOD uses ';' separators).

        Splits phrases on both ',' and ';'. Returns a de-duplicated list in first-seen order.
        """
        if not txt_path or not os.path.exists(txt_path):
            return []

        def _is_section_header(s: str) -> bool:
            s = s.strip()
            return ("_CLASS_NAMES" in s) and (":" not in s)

        def _is_bullet_attr_line(s: str) -> bool:
            s = s.strip()
            return s.startswith("•") and ":" in s

        def _split_phrases(right: str):
            right = right.rstrip().rstrip(".").strip()
            if not right:
                return []
            # M-OWOD: "a; b; c" — also keep comma splits for older 属性文本.txt
            parts = re.split(r"[;,]+", right)
            out = []
            for a in parts:
                a = a.strip().rstrip(".").strip()
                if a:
                    out.append(a)
            return out

        attrs = []
        seen = set()
        in_section = bool(all_sections)

        with open(txt_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue

                if all_sections:
                    if not _is_bullet_attr_line(line):
                        continue
                    _, right = line.split(":", 1)
                    right = right.strip()
                    for a in _split_phrases(right):
                        if a not in seen:
                            seen.add(a)
                            attrs.append(a)
                    continue

                if not in_section:
                    if line.startswith(section_name):
                        in_section = True
                    continue

                if _is_section_header(line) and not line.startswith(section_name):
                    break

                if ":" not in line:
                    continue

                _, right = line.split(":", 1)
                right = right.strip()
                if not right:
                    continue

                for a in _split_phrases(right):
                    if a not in seen:
                        seen.add(a)
                        attrs.append(a)

        return attrs


class RCNNHead(nn.Module):

    def __init__(self, cfg, d_model, num_classes, dim_feedforward=2048, nhead=8, dropout=0.1, activation="relu",
                 scale_clamp: float = _DEFAULT_SCALE_CLAMP, bbox_weights=(2.0, 2.0, 1.0, 1.0)):
        super().__init__()


        self.d_model = d_model
        # Keep track of the "base" proposal count (e.g. x_boxes length from detector).
        # We use it to avoid repeatedly appending sam_prior_boxes across multiple head layers.
        self.base_num_boxes = int(getattr(cfg.MODEL, "NUM_PROPOSALS", 0) or 0)
        self.disentangled = cfg.MODEL.DISENTANGLED
        self.reg_aug = bool(getattr(cfg.MODEL, "REG_AUG", True))

        # dynamic.
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Cross-attention used in disentangled==2 to inject cls features into reg features.
        # query=reg, key/value=cls
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.inst_interact = DynamicConv(cfg)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # cls.
        num_cls = cfg.MODEL.NUM_CLS
        cls_module = list()
        for _ in range(num_cls):
            cls_module.append(nn.Linear(d_model, d_model, False))
            cls_module.append(nn.LayerNorm(d_model))
            if self.disentangled != 2:  # avoid partial sphere
                cls_module.append(nn.ReLU(inplace=True))
        self.cls_module = nn.ModuleList(cls_module)

        # reg.
        num_reg = cfg.MODEL.NUM_REG
        reg_module = list()
        for _ in range(num_reg):
            reg_module.append(nn.Linear(d_model, d_model, False))
            reg_module.append(nn.LayerNorm(d_model))
            reg_module.append(nn.ReLU(inplace=True))
        self.reg_module = nn.ModuleList(reg_module)

        # pred.
        self.class_logits = nn.Linear(d_model, num_classes)
        if self.disentangled == 1:  # separate head
            self.object_logit = nn.Linear(d_model, 1)
        elif self.disentangled == 2:  # feature orthogonality
            self.norm4 = nn.LayerNorm(d_model)
            # Cross-attn residual + norm (used when computing obj_feature in disentangled==2).
            self.cross_dropout = nn.Dropout(dropout)
            self.norm_cross = nn.LayerNorm(d_model)
            self.object_logit = nn.BatchNorm1d(1)

            # initialize class splits and calibration layer
            self.classes = list(cfg.TEST.PREV_CLASSES)
            if len(self.classes) > 0:
                self.calibration = [nn.Linear(d_model, d_model) for _ in self.classes]
                for ly in self.calibration:
                    nn.init.eye_(ly.weight)
                    nn.init.zeros_(ly.bias)
                self.calibration = nn.ModuleList(self.calibration + [nn.Identity()])
            self.classes += [cfg.MODEL.NUM_CLASSES - sum(self.classes)]
        self.bboxes_delta = nn.Linear(d_model, 4)
        self.scale_clamp = scale_clamp
        self.bbox_weights = bbox_weights

    def forward(self, features, bboxes, pro_features, pooler, sam_prior_boxes=None, sam_prior_features=None,targets=None,uk_targets=None):
        """
        :param bboxes: (N, nr_boxes, 4)
        :param pro_features: (N, nr_boxes, d_model)
        """

        N, nr_boxes = bboxes.shape[:2]
        base_nr_boxes = nr_boxes
        use_cat = sam_prior_boxes is not None and (self.base_num_boxes <= 0 or nr_boxes == self.base_num_boxes)
        sam_nr_boxes = int(sam_prior_boxes.shape[1]) if use_cat else 0
        sam_feat_tensor = None
        if sam_prior_features is not None:
            if isinstance(sam_prior_features, nn.Embedding):
                sam_feat_tensor = sam_prior_features.weight
            else:
                sam_feat_tensor = sam_prior_features
        if use_cat:
            # Only append SAM priors when `bboxes` is in its base form.
            # DynamicHead will reuse `bboxes` across multiple RCNNHead layers,
            # so without this guard we'd append SAM priors repeatedly.
            bboxes = torch.cat([bboxes, sam_prior_boxes], dim=1)
            nr_boxes = bboxes.shape[1]

        # roi_feature.
        proposal_boxes = list()


        for b in range(N):
            proposal_boxes.append(Boxes(bboxes[b]))
        roi_features = pooler(features, proposal_boxes)
    
        roi_features_4d = roi_features.view(N, nr_boxes, self.d_model, -1)
        if pro_features is None:
            # Default: use pooled ROI features for all queries (base + appended sam priors).
            pro_features = roi_features_4d.mean(-1)  # [N, nr_boxes, C]
            # Optional: override appended SAM part with provided prior features.
            if use_cat and sam_nr_boxes > 0 and sam_feat_tensor is not None:
                sam_pf = sam_feat_tensor.to(device=pro_features.device, dtype=pro_features.dtype)
                if sam_pf.dim() == 2:
                    sam_pf = sam_pf.unsqueeze(0).expand(N, -1, -1)
                elif sam_pf.dim() == 3 and sam_pf.size(0) == 1 and N > 1:
                    sam_pf = sam_pf.expand(N, -1, -1)
                sam_pf = sam_pf[:, :sam_nr_boxes, :]
                if sam_pf.size(1) < sam_nr_boxes:
                    pad = torch.zeros(
                        (N, sam_nr_boxes - sam_pf.size(1), pro_features.size(-1)),
                        device=pro_features.device,
                        dtype=pro_features.dtype,
                    )
                    sam_pf = torch.cat([sam_pf, pad], dim=1)
                pro_features[:, base_nr_boxes:base_nr_boxes + sam_nr_boxes, :] = sam_pf
            if not self.training and sam_feat_tensor is not None and sam_nr_boxes > 0:
                # In eval mode, ensure the appended SAM part uses the provided
                # `sam_prior_features` (tied to `sam_prior_boxes` order).
                sam_pf = sam_feat_tensor.to(device=pro_features.device, dtype=pro_features.dtype)
                if sam_pf.dim() == 2:
                    sam_pf = sam_pf.unsqueeze(0).expand(N, -1, -1)
                elif sam_pf.dim() == 3 and sam_pf.size(0) == 1 and N > 1:
                    sam_pf = sam_pf.expand(N, -1, -1)
                sam_pf = sam_pf[:, :sam_nr_boxes, :]
                if sam_pf.size(1) < sam_nr_boxes:
                    pad = torch.zeros(
                        (N, sam_nr_boxes - sam_pf.size(1), pro_features.size(-1)),
                        device=pro_features.device,
                        dtype=pro_features.dtype,
                    )
                    sam_pf = torch.cat([sam_pf, pad], dim=1)
                pro_features[:, base_nr_boxes:base_nr_boxes + sam_nr_boxes, :] = sam_pf

        roi_features = roi_features.view(N * nr_boxes, self.d_model, -1).permute(2, 0, 1)

        # self_att.
        pro_features = pro_features.view(N, nr_boxes, self.d_model).permute(1, 0, 2)
        pro_features2 = self.self_attn(pro_features, pro_features, value=pro_features)[0]
        pro_features = pro_features + self.dropout1(pro_features2)
        pro_features = self.norm1(pro_features)

        # inst_interact.
        pro_features = pro_features.view(nr_boxes, N, self.d_model).permute(1, 0, 2).reshape(1, N * nr_boxes,
                                                                                             self.d_model)
        pro_features2 = self.inst_interact(pro_features, roi_features)
        pro_features = pro_features + self.dropout2(pro_features2)
        obj_features = self.norm2(pro_features)

        # obj_feature.
        obj_features2 = self.linear2(self.dropout(self.activation(self.linear1(obj_features))))
        obj_features = obj_features + self.dropout3(obj_features2)
        obj_features = self.norm3(obj_features)

        fc_feature = obj_features.transpose(0, 1).reshape(N * nr_boxes, -1)

        cls_feature = fc_feature.clone()
        reg_feature = fc_feature.clone()
        for cls_layer in self.cls_module:
            cls_feature = cls_layer(cls_feature)
        for reg_layer in self.reg_module:
            reg_feature = reg_layer(reg_feature)
        reg_obj_feature = None
        if self.disentangled == 0:
            class_logits = self.class_logits(cls_feature)
            objectness = torch.sigmoid(class_logits).sum(dim=-1)  # actually not used
        elif self.disentangled == 1:  # separate head
            class_logits = self.class_logits(cls_feature)
            objectness = torch.sigmoid(self.object_logit(cls_feature))
        else:  # feature orthogonality
            # apply calibration layer to maintain orthogonality
            if len(self.classes) > 1:
                cls_features = [self.calibration[i](cls_feature) for i in range(len(self.classes))]
                cls_feature = torch.stack(cls_features, dim=1)
                cls_feature = rearrange(cls_feature, 'b n c -> (b n) c')

            # reg_aug==True: compute obj_feature using cross-attention injection.
            # We make cls_feature dominate by using it as key/value source.
            #点1：回归增强的objectness 相对baseline为else部分
            if self.reg_aug:
                print("RCNNHead ablation: REG_AUG=True (cross-attn objectness)")
                b = N * nr_boxes
                # [nr_boxes, N, d_model]
                query_seq = reg_feature.view(N, nr_boxes, self.d_model).permute(1, 0, 2)

                if len(self.classes) > 1:
                    obj_feature_list = []
                    for i in range(len(self.classes)):
                        # cls_features[i]: (b, d_model)
                        cls_i_seq = cls_features[i].view(N, nr_boxes, self.d_model).permute(1, 0, 2)
                        attn_out = self.cross_attn(query_seq, cls_i_seq, cls_i_seq, need_weights=False)[0]
                        # [b, d_model]
                        attn_out_flat = attn_out.permute(1, 0, 2).reshape(b, self.d_model)
                        # residual: cls_feature (主干直通) + Dropout(cross-attn输出)
                        obj_vec = cls_features[i] + self.cross_dropout(attn_out_flat)
                        obj_vec = self.norm_cross(obj_vec)
                        obj_feature_list.append(obj_vec.norm(dim=-1, keepdim=True))  # (b, 1)

                    # (b, num_splits, 1) -> (b*num_splits, 1) in the same flatten order as cls_feature.
                    obj_feature = torch.stack(obj_feature_list, dim=1).reshape(b * len(self.classes), 1)
                else:
                    cls_seq = cls_feature.view(N, nr_boxes, self.d_model).permute(1, 0, 2)  # [nr_boxes, N, d]
                    attn_out = self.cross_attn(query_seq, cls_seq, cls_seq, need_weights=False)[0]
                    attn_out_flat = attn_out.permute(1, 0, 2).reshape(b, self.d_model)
                    # residual: cls_feature (主干直通) + Dropout(cross-attn输出)
                    obj_vec = cls_feature + self.cross_dropout(attn_out_flat)
                    obj_feature = obj_vec.norm(dim=-1, keepdim=True)
            else:
                print("RCNNHead ablation: REG_AUG=False (cls norm objectness)")
                obj_feature = cls_feature.norm(dim=-1, keepdim=True)
            cls_feature = self.norm4(cls_feature)
            class_logits = self.class_logits(cls_feature)
            # class_logit_max = class_logits[:, :-1].max(dim=-1, keepdim=True).values
            # class_logits -= class_logit_max
            # tmp = class_logits[:, :-1].exp().sum(dim=-1, keepdim=True)
            # # assign unknown logit s.t. p(unknown) = p_original(known - max_known)
            # unknown_logit = (tmp - 1).log() + tmp.log() - (1 + class_logits[:, -1:].exp()).log()
            # class_logits = torch.cat([class_logits[:, :-1], unknown_logit], dim=-1)
            objectness = torch.sigmoid(self.object_logit(obj_feature))

            # routing within the calibration layer
            if len(self.classes) > 1:
                class_logits = rearrange(class_logits, '(b n) c -> b n c', n=len(self.classes))
                objectness = rearrange(objectness, '(b n) 1 -> b n 1', n=len(self.classes))
                class_logits_splits = torch.split(class_logits, self.classes, dim=-1)
                weight_cat = []
                for i in range(len(self.classes)):
                    weight_cat.append(class_logits_splits[i][:, i, :].max(dim=-1, keepdim=True)[0])
                routing_weights = F.gumbel_softmax(torch.cat(weight_cat, dim=-1), dim=-1, hard=True)
                routing_weights = routing_weights.unsqueeze(dim=-1)
                class_logits = (routing_weights * class_logits).sum(dim=1)
                objectness = (routing_weights * objectness).sum(dim=1)

        bboxes_deltas = self.bboxes_delta(reg_feature)
        pred_bboxes = self.apply_deltas(bboxes_deltas, bboxes.view(-1, 4))
        return class_logits.view(N, nr_boxes, -1), objectness.view(N, nr_boxes, -1), pred_bboxes.view(N, nr_boxes, -1), obj_features.view(N, nr_boxes, -1)

    def apply_deltas(self, deltas, boxes):
        """
        Apply transformation `deltas` (dx, dy, dw, dh) to `boxes`.

        Args:
            deltas (Tensor): transformation deltas of shape (N, k*4), where k >= 1.
                deltas[i] represents k potentially different class-specific
                box transformations for the single box boxes[i].
            boxes (Tensor): boxes to transform, of shape (N, 4)
        """
        boxes = boxes.to(deltas.dtype)

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        ctr_x = boxes[:, 0] + 0.5 * widths
        ctr_y = boxes[:, 1] + 0.5 * heights

        wx, wy, ww, wh = self.bbox_weights
        dx = deltas[:, 0::4] / wx
        dy = deltas[:, 1::4] / wy
        dw = deltas[:, 2::4] / ww
        dh = deltas[:, 3::4] / wh

        # Prevent sending too large values into torch.exp()
        dw = torch.clamp(dw, max=self.scale_clamp)
        dh = torch.clamp(dh, max=self.scale_clamp)

        pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
        pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
        pred_w = torch.exp(dw) * widths[:, None]
        pred_h = torch.exp(dh) * heights[:, None]

        pred_boxes = torch.zeros_like(deltas)
        pred_boxes[:, 0::4] = pred_ctr_x - 0.5 * pred_w  # x1
        pred_boxes[:, 1::4] = pred_ctr_y - 0.5 * pred_h  # y1
        pred_boxes[:, 2::4] = pred_ctr_x + 0.5 * pred_w  # x2
        pred_boxes[:, 3::4] = pred_ctr_y + 0.5 * pred_h  # y2

        return pred_boxes

    def _visualize_heatmap(self, images, attmaps, start_idx=0):
        """
        Visualize heatmap by overlaying attention maps on images.
        
        Args:
            images: ImageList or Tensor of shape [N, C, H, W] - input images
            attmaps: Tensor of shape [N, 1, H_att, W_att] - attention maps (ccam)
            start_idx: Starting index for file naming (to avoid overwriting)
        """
        if images is None or attmaps is None:
            return
        
        # Create output directory
        output_dir = 'debug/images/heatmaps'
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert ImageList to tensor if needed
        if hasattr(images, 'tensor'):
            # ImageList object - get the underlying tensor
            images_tensor = images.tensor  # [N, C, H, W]
        elif isinstance(images, torch.Tensor):
            images_tensor = images
        else:
            return  # Unknown type, skip visualization
        
        # Convert to numpy and detach
        attmaps_np = attmaps.squeeze().cpu().detach().numpy()  # [N, H_att, W_att]
        N, c, h, w = images_tensor.shape
        
        for i in range(N):
            file_idx = start_idx + i
            # Normalize attention map to [0, 255]
            attmap = attmaps_np[i]
            attmap_max = np.max(attmap)
            if attmap_max > 0:
                attmap = attmap / attmap_max
            attmap = np.uint8(attmap * 255)
            
            # Resize attention map to image size and apply colormap
            attmap_resized = cv2.resize(attmap, (w, h))
            if cmapy is not None:
                colormap = cv2.applyColorMap(attmap_resized, cmapy.cmap('seismic'))
            else:
                colormap = cv2.applyColorMap(attmap_resized, cv2.COLORMAP_JET)
            
            # Prepare image - denormalize and convert to numpy
            image_tensor = images_tensor[i]  # [C, H, W]
            grid = make_grid(image_tensor.unsqueeze(0), nrow=1, padding=0, pad_value=0,
                           normalize=True, range=None)
            image = grid.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()[..., ::-1]
            
            # Overlay heatmap on image
            cam = colormap + 0.5 * image
            cam = cam / np.max(cam)
            cam = np.uint8(cam * 255).copy()
            
            # Save results
            cv2.imwrite(f'{output_dir}/image_{file_idx}_raw.jpg', image)
            cv2.imwrite(f'{output_dir}/image_{file_idx}_heatmap.jpg', cam)

class LocClsFusion(nn.Module):
    """
    Fuse localization and classification features using MLP-style mixing
    followed by two linear projections with residual connections.
    """

    def __init__(self, channel_dim: int):
        super().__init__()
        fusion_dim = channel_dim * 2
        self.fuse = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim, bias=False),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_dim, fusion_dim, bias=False),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(inplace=True),
        )
        self.cls_branch = nn.Linear(fusion_dim, channel_dim)
        self.reg_branch = nn.Linear(fusion_dim, channel_dim)

    def forward(self, cls_feat: torch.Tensor, reg_feat: torch.Tensor):
        """
        Args:
            cls_feat: (B, C)
            reg_feat: (B, C)
        Returns:
            Tuple of fused cls/reg features, each shaped (B, C)
        """
        fused = torch.cat([cls_feat, reg_feat], dim=-1)
        fused = self.fuse(fused)
        cls_out = cls_feat + self.cls_branch(fused)
        reg_out = reg_feat + self.reg_branch(fused)
        return cls_out, reg_out

class DynamicConv(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.hidden_dim = cfg.MODEL.HIDDEN_DIM
        self.dim_dynamic = cfg.MODEL.DIM_DYNAMIC
        self.num_dynamic = cfg.MODEL.NUM_DYNAMIC
        self.num_params = self.hidden_dim * self.dim_dynamic
        self.dynamic_layer = nn.Linear(self.hidden_dim, self.num_dynamic * self.num_params)

        self.norm1 = nn.LayerNorm(self.dim_dynamic)
        self.norm2 = nn.LayerNorm(self.hidden_dim)

        self.activation = nn.ReLU(inplace=True)

        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        num_output = self.hidden_dim * pooler_resolution ** 2
        self.out_layer = nn.Linear(num_output, self.hidden_dim)
        self.norm3 = nn.LayerNorm(self.hidden_dim)

    def forward(self, pro_features, roi_features):
        '''
        pro_features: (1,  N * nr_boxes, self.d_model)
        roi_features: (49, N * nr_boxes, self.d_model)
        '''
        features = roi_features.permute(1, 0, 2)
        parameters = self.dynamic_layer(pro_features).permute(1, 0, 2)

        param1 = parameters[:, :, :self.num_params].view(-1, self.hidden_dim, self.dim_dynamic)
        param2 = parameters[:, :, self.num_params:].view(-1, self.dim_dynamic, self.hidden_dim)

        features = torch.bmm(features, param1)
        features = self.norm1(features)
        features = self.activation(features)

        features = torch.bmm(features, param2)
        features = self.norm2(features)
        features = self.activation(features)

        features = features.flatten(1)
        features = self.out_layer(features)
        features = self.norm3(features)
        features = self.activation(features)

        return features


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
