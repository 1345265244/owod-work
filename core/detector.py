import copy
import math
import random
import os
import time
import re
import numpy as np
import cv2
import traceback
from typing import List, Dict, Tuple
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers import batched_nms
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, detector_postprocess

from detectron2.structures import Boxes, ImageList, Instances

from .loss import SetCriterionDynamicK, HungarianMatcherDynamicK
from .head import DynamicHead
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, box_iou, generalized_box_iou, box_iop
from .util.misc import nested_tensor_from_tensor_list

__all__ = ["RandBox"]

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def extract(a, t, x_shape):
    """extract the appropriate  t  index for a batch of indices"""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)



@META_ARCH_REGISTRY.register()
class RandBox(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.cfg = cfg
        self.device = torch.device(cfg.MODEL.DEVICE)

        self.in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        self.num_classes = cfg.MODEL.NUM_CLASSES
        self.num_proposals = cfg.MODEL.NUM_PROPOSALS
        self.sam_prior_num = int(getattr(cfg.MODEL, "SAM_PRIOR_NUM", 200))
        self.hidden_dim = cfg.MODEL.HIDDEN_DIM
        self.num_heads = cfg.MODEL.NUM_HEADS
        self.sampling_method = cfg.MODEL.SAMPLING_METHOD
        self.disentangled = cfg.MODEL.DISENTANGLED
        # Freeze weights flag: if True, forward pass computes loss but doesn't backpropagate gradients
        # You can manually control this: model.freeze_weights = True/False
        self.freeze_weights = False
        # Build Backbone.
        self.backbone = build_backbone(cfg)
        self.size_divisibility = self.backbone.size_divisibility

        # Freeze CLIP visual backbone (if present) while keeping Detectron2 bottom_up trainable.
        # Controlled via cfg.MODEL.CLIP_BACKBONE.FREEZE (default: True in core/config.py).
        freeze_clip = False
        try:
            freeze_clip = bool(getattr(cfg.MODEL, "CLIP_BACKBONE", None) and cfg.MODEL.CLIP_BACKBONE.FREEZE)
        except Exception:
            freeze_clip = False
        if freeze_clip:
            clip_mod = getattr(self.backbone, "bottom_up_clip", None)
            if clip_mod is not None:
                for p in clip_mod.parameters():
                    p.requires_grad_(False)

        # decide continual-learning flag based on yaml config filename
        config_path = getattr(cfg, "CONFIG_FILE", "")
        yaml_name = config_path.split("/")[-1] if config_path else ""
        yaml_stem = yaml_name.rsplit(".", 1)[0] if "." in yaml_name else yaml_name
        # rule: if filename contains 'ft' or equals 't1', cl=False; otherwise cl=True
        self.cl_flag = not (("ft" in yaml_stem) or (yaml_stem == "t1"))
        self.prev_introduced_cls = list(range(cfg.TEST.PREV_INTRODUCED_CLS))

        # build diffusion
        timesteps = 1000
        sampling_timesteps = cfg.MODEL.SAMPLE_STEP
        self.objective = 'pred_x0'
        betas = cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.multiple_sample = cfg.MODEL.M_STEP
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        assert self.sampling_timesteps <= timesteps
        self.ddim_sampling_eta = 1.
        self.self_condition = False
        self.scale = cfg.MODEL.SNR_SCALE

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        # calculations for diffusion q(x_t | x_{t-1}) and others

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))
        self.register_buffer('old_created', torch.tensor(False, dtype=torch.bool))
        # 初始化 old_model 为 None，确保它会被注册为模块的一部分
        # 这样在保存 checkpoint 时才能正确保存 old_model
        self.old_model = None
        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        self.register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        self.register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))
        self.x_dic = torch.rand((10000, 4))
        self.x_meta = torch.arange(start=-2, end=2, step=0.4)
        for i1 in range(10):
            for i2 in range(10):
                for i3 in range(10):
                    for i4 in range(10):
                        self.x_dic[i1 * 1000 + i2 * 100 + i3 * 10 + i4][0], \
                        self.x_dic[i1 * 1000 + i2 * 100 + i3 * 10 + i4][1], \
                        self.x_dic[i1 * 1000 + i2 * 100 + i3 * 10 + i4][2], \
                        self.x_dic[i1 * 1000 + i2 * 100 + i3 * 10 + i4][3] = self.x_meta[i1], self.x_meta[i2], \
                        self.x_meta[i3], self.x_meta[i4]
        self.x_dic = self.x_dic[torch.randperm(self.x_dic.size(0))]
        # Build Dynamic Head.
        self.head = DynamicHead(cfg=cfg, roi_input_shape=self.backbone.output_shape())
        # Loss parameters:
        class_weight = cfg.MODEL.CLASS_WEIGHT
        giou_weight = cfg.MODEL.GIOU_WEIGHT
        l1_weight = cfg.MODEL.L1_WEIGHT
        nc_weight = cfg.MODEL.NC_WEIGHT
        no_object_weight = cfg.MODEL.NO_OBJECT_WEIGHT
        decorr_weight = cfg.MODEL.DECORR_WEIGHT
        self.deep_supervision = cfg.MODEL.DEEP_SUPERVISION
        self.use_nms = cfg.MODEL.USE_NMS

        # Build Criterion.
        matcher = HungarianMatcherDynamicK(
            cfg=cfg, cost_class=class_weight, cost_bbox=l1_weight, cost_giou=giou_weight
        )
        weight_dict = {"loss_ce": class_weight, "loss_bbox": l1_weight, "loss_giou": giou_weight,
                       "loss_nc_ce": nc_weight, "loss_decorr": decorr_weight}
        if self.deep_supervision:
            aux_weight_dict = {}
            for i in range(self.num_heads - 1):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)

        losses = ["labels", "boxes"]
        if cfg.MODEL.NC:
            losses += ["nc_labels"]
        if decorr_weight > 0:
            losses += ["decorr"]

        self.criterion = SetCriterionDynamicK(
            cfg=cfg, num_classes=self.num_classes, matcher=matcher, weight_dict=weight_dict, eos_coef=no_object_weight,
            losses=losses)

        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.pixel_mean = pixel_mean
        self.pixel_std = pixel_std
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        
        # 获取类别名称（用于可视化）
        try:
            from detectron2.data import MetadataCatalog
            dataset_names = list(getattr(cfg.DATASETS, "TRAIN", []))
            if dataset_names:
                meta = MetadataCatalog.get(dataset_names[0])
                self.class_names = list(getattr(meta, "thing_classes", []))
            else:
                self.class_names = []
        except:
            self.class_names = []
        
        # 可视化计数器
        self.viz_count = 0
        self.max_viz_count = 2000  # 最多可视化100张图像

        # Cache for detector-side text features (class names or attribute bank) to avoid recompute every iter
        self._tq_attr_categories = None
        self._tq_attr_text_features = None
        self._tq_attr_category_ids = None
        self._tq_text_query_mode = None  # "class" | "attr"
        self._tq_vis_sig = None  # (prev, cur, mask, num_classes) for class-mode cache
        ## SAM prior部分
        self.sam_prior_features = None #nn.Embedding(self.sam_prior_num, 256) ## sam先验特征数量由配置控制

        self.to(self.device)

    def _resolve_class_names_for_text_query(self, num_classes: int) -> List[str]:
        """Align text-query prompts with detection class indices (thing_classes or VOC_COCO_CLASS_NAMES)."""
        if self.class_names and len(self.class_names) == num_classes:
            return list(self.class_names)
        try:
            from .pascal_voc import VOC_COCO_CLASS_NAMES

            raw = os.getenv("TEXT_QUERY_CLASS_NAMES_KEY", "").strip()
            if raw:
                key = raw
                if key.upper().replace("-", "_") in ("M_OWODB", "MOWODB"):
                    key = "M-OWODB"
                elif key.upper().replace("-", "_") in ("S_OWODB", "SOWODB"):
                    key = "S-OWODB"
                tup = VOC_COCO_CLASS_NAMES.get(key)
                if tup is not None and len(tup) == num_classes:
                    return list(tup)
            for key in ("M-OWODB", "S-OWODB", "IOD"):
                tup = VOC_COCO_CLASS_NAMES.get(key)
                if tup is not None and len(tup) == num_classes:
                    return list(tup)
        except Exception:
            pass
        txt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "class_name.txt"))
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    blob = f.read()
                quoted = re.findall(r'"([^"]+)"', blob)
                if len(quoted) == num_classes:
                    return quoted
            except Exception:
                pass
        return []

    def _visible_class_indices_for_text_query(self, num_all: int) -> List[int]:
        """Same visible-class range as DynamicHead.text_categories / pascal_voc allowed_class (excludes unknown)."""
        last_valid = max(num_all - 1, 1)
        prev_introduced = int(getattr(self.cfg.TEST, "PREV_INTRODUCED_CLS", 0))
        cur_introduced = int(getattr(self.cfg.TEST, "CUR_INTRODUCED_CLS", last_valid))
        mask_flag = int(getattr(self.cfg.TEST, "MASK", 1))
        if mask_flag == 1:
            end = min(prev_introduced + cur_introduced, last_valid)
            return list(range(0, end))
        start = min(prev_introduced, last_valid)
        end = min(prev_introduced + cur_introduced, last_valid)
        return list(range(start, end))

    def _text_query_visible_signature(self) -> Tuple[int, int, int, int]:
        return (
            int(getattr(self.cfg.TEST, "PREV_INTRODUCED_CLS", 0)),
            int(getattr(self.cfg.TEST, "CUR_INTRODUCED_CLS", 0)),
            int(getattr(self.cfg.TEST, "MASK", 1)),
            int(getattr(self.cfg.MODEL, "NUM_CLASSES", 0) or 0),
        )

    @torch.no_grad()
    def _encode_category_prompts(
        self, categories: List[str], per_cat_templates: List[str]
    ) -> Tuple[torch.Tensor, List[int]]:
        """Encode each category with the same template list; average template embeddings per category."""
        from my_clip.clip_text import tokenize as clip_tokenize

        classifier = self.head.text_classifier
        texts: List[str] = []
        tpl_count_per_attr: List[int] = []
        for cname in categories:
            prompts = []
            for tp in per_cat_templates:
                if "{}" in tp:
                    prompts.append(tp.replace("{}", str(cname), 1))
                elif "[ATTRIBUTE]" in tp:
                    prompts.append(tp.replace("[ATTRIBUTE]", str(cname), 1))
                else:
                    prompts.append(f"{tp} {cname}".strip())
            if not prompts:
                prompts = [f"a photo of a {cname}."]
            texts.extend(prompts)
            tpl_count_per_attr.append(len(prompts))

        device = classifier.positional_embedding.device
        context_len = int(getattr(classifier, "context_length", 77))
        tokens = clip_tokenize(texts, context_length=context_len, truncate=True).to(device)

        try:
            autocast_ctx = torch.cuda.amp.autocast(enabled=False)
        except Exception:
            autocast_ctx = None
        if autocast_ctx is None:
            text_embed = []
            step = 3000
            for i in range(0, tokens.shape[0], step):
                text_embed.append(classifier.encode_text(tokens[i : i + step]))
            text_embed = torch.cat(text_embed, dim=0)
        else:
            with autocast_ctx:
                text_embed = []
                step = 3000
                for i in range(0, tokens.shape[0], step):
                    text_embed.append(classifier.encode_text(tokens[i : i + step]))
                text_embed = torch.cat(text_embed, dim=0)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        merged = []
        cursor = 0
        for n in tpl_count_per_attr:
            v = text_embed[cursor : cursor + n].mean(dim=0, keepdim=False)
            v = v / v.norm(dim=-1, keepdim=False).clamp_min(1e-12)
            merged.append(v)
            cursor += n
        text_features = torch.stack(merged, dim=0)
        return text_features, tpl_count_per_attr

    @torch.no_grad()
    def _get_attr_text_features(self):
        """
        Build and cache (categories, text_features) for text-query similarity.

        Default (TEXT_QUERY_USE_ATTRIBUTES unset or not "1"): use **detection class names**
        (dataset `thing_classes` or `pascal_voc.VOC_COCO_CLASS_NAMES`), with CLIP-style prompts.
        Only **current-task visible classes** are encoded (TEST.PREV_INTRODUCED_CLS /
        CUR_INTRODUCED_CLS / MASK, same as DynamicHead.text_categories), not full NUM_CLASSES
        and not the unknown index.

        Set TEXT_QUERY_USE_ATTRIBUTES=1 to restore:
          - `my_attributes/attributes.txt` + `my_attributes/new temp.txt`
          - or legacy `M-OWOD-attributes.txt` via head parser.

        Returns:
          - categories: list of text labels (len=K)
          - text_features: [K, D]
          - category_ids: group id per entry (single group 0 for class-name mode for group-softmax)
        """
        use_attr_bank = os.getenv("TEXT_QUERY_USE_ATTRIBUTES", "0").strip() == "1"
        mode = "attr" if use_attr_bank else "class"
        vis_sig = self._text_query_visible_signature()
        if (
            self._tq_attr_categories is not None
            and self._tq_attr_text_features is not None
            and self._tq_attr_category_ids is not None
            and getattr(self, "_tq_text_query_mode", None) == mode
            and (mode != "class" or getattr(self, "_tq_vis_sig", None) == vis_sig)
        ):
            return self._tq_attr_categories, self._tq_attr_text_features, self._tq_attr_category_ids

        if getattr(self.head, "text_classifier", None) is None:
            return None, None, None

        num_classes = int(getattr(self.cfg.MODEL, "NUM_CLASSES", 0) or 0)

        if not use_attr_bank and num_classes > 0:
            categories_full = self._resolve_class_names_for_text_query(num_classes)
            if categories_full:
                vis_idx = self._visible_class_indices_for_text_query(len(categories_full))
                if len(vis_idx) == 0:
                    return None, None, None
                categories = [categories_full[i] for i in vis_idx]
                class_templates = [
                    "a photo of a {}.",
                    "a {} in the photo.",
                ]
                text_features, _ = self._encode_category_prompts(categories, class_templates)
                # One softmax group over visible classes only (not full NUM_CLASSES).
                category_ids = [0 for _ in categories]
                self._tq_attr_categories = categories
                self._tq_attr_text_features = text_features
                self._tq_attr_category_ids = category_ids
                self._tq_text_query_mode = "class"
                self._tq_vis_sig = vis_sig
                return categories, text_features, category_ids

        if not use_attr_bank:
            return None, None, None

        def _parse_attr_groups(path: str) -> List[Tuple[str, List[str]]]:
            if not path or (not os.path.exists(path)):
                return []
            groups: List[Tuple[str, List[str]]] = []
            cur_name = None
            with open(path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    m = re.match(r"^\d+\.\s*([^(]+?)(?:\s*\(.*\))?\s*$", line)
                    if m:
                        cur_name = m.group(1).strip()
                        continue
                    if line.lower().startswith("attributes:") and cur_name is not None:
                        right = line.split(":", 1)[1].strip()
                        attrs = [x.strip() for x in right.split(",") if x.strip()]
                        if attrs:
                            groups.append((cur_name, attrs))
                        cur_name = None
            return groups

        def _parse_templates(path: str) -> Dict[str, List[str]]:
            if not path or (not os.path.exists(path)):
                return {}
            out: Dict[str, List[str]] = {}
            cur_name = None
            with open(path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    m = re.match(r"^\d+\.\s*([^(]+?)(?:\s*\(.*\))?\s*$", line)
                    if m:
                        cur_name = m.group(1).strip()
                        out.setdefault(cur_name, [])
                        continue
                    if cur_name is None:
                        continue
                    if "[ATTRIBUTE]" in line:
                        out[cur_name].append(line)
            return out

        attr_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "my_attributes", "attributes.txt")
        )
        template_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "my_attributes", "new temp.txt")
        )
        groups = _parse_attr_groups(attr_path)
        templates_by_group = _parse_templates(template_path)

        categories: List[str] = []
        category_ids: List[int] = []
        group_templates: List[List[str]] = []
        def _is_masked_group(name: str) -> bool:
            n = str(name).strip().lower()
            # Mask out Color / Context / Environment groups as requested.
            return (
                ("color" in n)
                or ("context" in n)
                or ("environment" in n)
                or ("颜色" in name)
                or ("上下文" in name)
                or ("环境" in name)
            )

        kept_gid = 0
        for gname, attrs in groups:
            if _is_masked_group(gname):
                continue
            tpls = templates_by_group.get(gname, [])
            if len(tpls) == 0:
                tpls = [
                    "a photo of a [ATTRIBUTE] object.",
                    "a [ATTRIBUTE] object.",
                ]
            for a in attrs:
                categories.append(a)
                category_ids.append(kept_gid)
                group_templates.append(tpls)
            kept_gid += 1

        # Fallback to legacy attribute source if custom files are missing/empty.
        if not categories:
            if getattr(self.head, "_voc_attribute_list", None) is None:
                txt_path = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "M-OWOD-attributes.txt")
                )
                try:
                    self.head._voc_attribute_list = self.head._parse_attribute_text_file(
                        txt_path, section_name="VOC_CLASS_NAMES", all_sections=False
                    )
                except Exception:
                    self.head._voc_attribute_list = []
            categories = list(getattr(self.head, "_voc_attribute_list", []) or [])
            category_ids = [0 for _ in categories]
            group_templates = [["a photo of a [ATTRIBUTE] object."] for _ in categories]

        if not categories:
            return None, None, None

        # Build per-attribute prompt ensemble using group-specific templates.
        from my_clip.clip_text import tokenize as clip_tokenize
        classifier = self.head.text_classifier
        texts: List[str] = []
        tpl_count_per_attr: List[int] = []
        for attr, tpls in zip(categories, group_templates):
            valid_tpls = [t for t in tpls if "[ATTRIBUTE]" in t]
            if len(valid_tpls) == 0:
                valid_tpls = ["a photo of a [ATTRIBUTE] object."]
            prompts = [tp.replace("[ATTRIBUTE]", attr) for tp in valid_tpls]
            texts.extend(prompts)
            tpl_count_per_attr.append(len(prompts))

        device = classifier.positional_embedding.device
        context_len = int(getattr(classifier, "context_length", 77))
        tokens = clip_tokenize(texts, context_length=context_len, truncate=True).to(device)

        # Force fp32 for text embeddings, then average templates for each attribute.
        try:
            autocast_ctx = torch.cuda.amp.autocast(enabled=False)
        except Exception:
            autocast_ctx = None
        if autocast_ctx is None:
            text_embed = []
            step = 3000
            for i in range(0, tokens.shape[0], step):
                text_embed.append(classifier.encode_text(tokens[i : i + step]))
            text_embed = torch.cat(text_embed, dim=0)
        else:
            with autocast_ctx:
                text_embed = []
                step = 3000
                for i in range(0, tokens.shape[0], step):
                    text_embed.append(classifier.encode_text(tokens[i : i + step]))
                text_embed = torch.cat(text_embed, dim=0)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        merged = []
        cursor = 0
        for n in tpl_count_per_attr:
            v = text_embed[cursor : cursor + n].mean(dim=0, keepdim=False)
            v = v / v.norm(dim=-1, keepdim=False).clamp_min(1e-12)
            merged.append(v)
            cursor += n
        text_features = torch.stack(merged, dim=0)

        self._tq_attr_categories = categories
        self._tq_attr_text_features = text_features
        self._tq_attr_category_ids = category_ids
        self._tq_text_query_mode = "attr"
        self._tq_vis_sig = None
        return categories, text_features, category_ids

    def predict_noise_from_start(self, x_t, t, x0):
        return (
                (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) /
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def model_predictions(self, backbone_feats, images_whwh, x, t, x_self_cond=None, clip_x_start=False, sample_i=0):
        if self.sampling_method == 'Random':
            x_boxes = torch.clamp(x, min=-1 * self.scale, max=self.scale)
            x_boxes = ((x_boxes / self.scale) + 1) / 2
        else:
            x_boxes = self.x_dic.to(x.device)[self.num_proposals * sample_i:self.num_proposals * (sample_i + 1), :]
            x_boxes = ((x_boxes / self.scale) + 1) / 2

        x_boxes = box_cxcywh_to_xyxy(x_boxes)
        x_boxes = x_boxes * images_whwh[:, None, :]
        outputs_class, outputs_objectness, outputs_coord,pf = self.head(backbone_feats, x_boxes, t, None)

        x_start = outputs_coord[-1]  # (batch, num_proposals, 4) predict boxes: absolute coordinates (x1, y1, x2, y2)
        x_start = x_start / images_whwh[:, None, :]
        x_start = box_xyxy_to_cxcywh(x_start)
        x_start = (x_start * 2 - 1.) * self.scale
        x_start = torch.clamp(x_start, min=-1 * self.scale, max=self.scale)
        pred_noise = self.predict_noise_from_start(x, t, x_start)

        return ModelPrediction(pred_noise, x_start), outputs_class, outputs_objectness, outputs_coord

    @torch.no_grad()
    def ddim_sample(self, batched_inputs, backbone_feats, images_whwh, images, image_filenames, clip_denoised=True, do_postprocess=True):
        batch = images_whwh.shape[0]
        shape = (batch, self.num_proposals, 4)
        total_timesteps, sampling_timesteps, eta, objective = self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective

        # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))  # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        img = torch.randn(shape, device=self.device)

        x_start = None
        if self.sampling_method == 'Random':
            for time, time_next in time_pairs:
                time_cond = torch.full((batch,), time, device=self.device, dtype=torch.long)
                self_cond = x_start if self.self_condition else None

                preds, class_cat, objectness_cat, coord_cat = self.model_predictions(backbone_feats, images_whwh, img, time_cond,
                                                                     self_cond, clip_x_start=clip_denoised)
                pred_noise, x_start = preds.pred_noise, preds.pred_x_start
        else:
            for sample_step in range(self.multiple_sample):
                for time, time_next in time_pairs:
                    time_cond = torch.full((batch,), time, device=self.device, dtype=torch.long)
                    self_cond = x_start if self.self_condition else None

                    preds, outputs_class, outputs_objectness, outputs_coord = self.model_predictions(backbone_feats, images_whwh, img,
                                                                                 time_cond,
                                                                                 self_cond, clip_x_start=clip_denoised,
                                                                                 sample_i=sample_step)
                if sample_step == 0:
                    class_cat = outputs_class
                    objectness_cat = outputs_objectness
                    coord_cat = outputs_coord
                else:
                    class_cat = torch.cat((class_cat, outputs_class), 2)
                    objectness_cat = torch.cat((objectness_cat, outputs_objectness), 2)
                    coord_cat = torch.cat((coord_cat, outputs_coord), 2)

        results = self.old_inference(class_cat[-1], objectness_cat[-1], coord_cat[-1], images.image_sizes, use_clip=False, images_tensor=images.tensor)

        # do_postprocess=True: 映射回原图尺寸（推理用）
        # do_postprocess=False: 保持在增强后坐标系（训练中与 targets 对齐）
        if do_postprocess:
            processed_results = []
            for results_per_image, input_per_image, image_size, filename in zip(
                results, batched_inputs, images.image_sizes, image_filenames
            ):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                r = detector_postprocess(results_per_image, height, width)
                processed_results.append({"instances": r, "filename": filename})
            return processed_results
        else:
            return results

    # forward diffusion
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def _visualize_target_vs_old_boxes(self, images, batch_idx, target_boxes, old_boxes, image_size_xyxy, 
                                       target_labels=None, old_labels=None, old_scores=None):
        """可视化targets中的bbox和old_box，检查格式和归一化是否一致
        
        Args:
            images: ImageList对象，包含图像tensor和尺寸信息
            batch_idx: batch索引
            target_boxes: targets中的boxes_xyxy [N, 4] 绝对坐标
            old_boxes: old model预测的boxes [M, 4] 绝对坐标
            image_size_xyxy: 图像尺寸 [w, h, w, h]
            target_labels: targets中的labels（可选）
            old_labels: old boxes的labels（可选）
            old_scores: old boxes的scores（可选）
        """
        try:
            # 限制可视化数量
            if not hasattr(self, '_viz_target_old_count'):
                self._viz_target_old_count = 0
            if self._viz_target_old_count >= 10:  # 只可视化前10个
                return
            self._viz_target_old_count += 1
            
            # 创建输出目录
            output_dir = "target_old_boxes_visualization"
            os.makedirs(output_dir, exist_ok=True)
            
            # 从images中获取图像tensor
            if hasattr(images, 'tensor'):
                img_tensor = images.tensor[batch_idx]  # [C, H, W]
                if hasattr(images, 'image_sizes') and batch_idx < len(images.image_sizes):
                    aug_size = images.image_sizes[batch_idx]  # (h, w)
                    aug_h, aug_w = aug_size[0], aug_size[1]
                else:
                    aug_h, aug_w = img_tensor.shape[-2], img_tensor.shape[-1]
            else:
                return
            
            # 获取图像尺寸
            img_w, img_h = image_size_xyxy[0].item(), image_size_xyxy[1].item()
            
            # 反归一化图像
            device = img_tensor.device
            if hasattr(self, 'pixel_mean') and hasattr(self, 'pixel_std'):
                pixel_mean = self.pixel_mean.to(device)
                pixel_std = self.pixel_std.to(device)
                if pixel_mean.dim() != 3:
                    pixel_mean = pixel_mean.view(3, 1, 1)
                if pixel_std.dim() != 3:
                    pixel_std = pixel_std.view(3, 1, 1)
                
                img_min = img_tensor.min().item()
                img_max = img_tensor.max().item()
                
                with torch.no_grad():
                    if img_min >= -5.0 and img_max <= 5.0:
                        img_tensor_denorm = img_tensor * pixel_std + pixel_mean
                    elif img_min >= 0 and img_max <= 255:
                        img_tensor_denorm = img_tensor
                    else:
                        img_tensor_denorm = img_tensor * pixel_std + pixel_mean
                    
                    img_np = img_tensor_denorm.cpu().numpy()
                    if img_np.shape[0] == 3:
                        img_np = img_np.transpose(1, 2, 0)
                    else:
                        return
                    
                    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                    img_np = np.ascontiguousarray(img_np)
                    
                    if img_np.shape[2] == 3:
                        img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    else:
                        img = img_np
            else:
                # 如果没有pixel_mean/std，直接使用tensor
                img_np = img_tensor.cpu().numpy()
                if img_np.shape[0] == 3:
                    img_np = img_np.transpose(1, 2, 0)
                    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                    img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR) if img_np.shape[2] == 3 else img_np
                else:
                    return
            
            # 裁剪到实际尺寸
            if hasattr(images, 'image_sizes') and batch_idx < len(images.image_sizes):
                img = img[:aug_h, :aug_w]
            
            # 绘制target boxes（绿色）
            if target_boxes.numel() > 0:
                target_boxes_np = target_boxes.cpu().numpy()
                for idx, box in enumerate(target_boxes_np):
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    # 确保坐标在图像范围内
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(aug_w, x2), min(aug_h, y2)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绿色
                    label_text = f"Tgt{idx}"
                    if target_labels is not None and idx < len(target_labels):
                        label_idx = target_labels[idx].item()
                        # 获取类别英文名称
                        if hasattr(self, 'class_names') and self.class_names and label_idx < len(self.class_names):
                            class_name = self.class_names[label_idx]
                            label_text += f": {class_name}"
                        else:
                            label_text += f": {label_idx}"
                    cv2.putText(img, label_text, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # 绘制old boxes（红色）
            if old_boxes.numel() > 0:
                old_boxes_np = old_boxes.cpu().numpy()
                for idx, box in enumerate(old_boxes_np):
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    # 确保坐标在图像范围内
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(aug_w, x2), min(aug_h, y2)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 红色
                    label_text = f"Old{idx}"
                    if old_labels is not None and idx < len(old_labels):
                        label_idx = old_labels[idx].item()
                        # 获取类别英文名称
                        if hasattr(self, 'class_names') and self.class_names and label_idx < len(self.class_names):
                            class_name = self.class_names[label_idx]
                            label_text += f": {class_name}"
                        else:
                            label_text += f": {label_idx}"
                    if old_scores is not None and idx < len(old_scores):
                        label_text += f" ({old_scores[idx].item():.2f})"
                    cv2.putText(img, label_text, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # 添加信息文本
            info_text = [
                f"Image size: {aug_w}x{aug_h}",
                f"Target boxes: {len(target_boxes) if target_boxes.numel() > 0 else 0}",
                f"Old boxes: {len(old_boxes) if old_boxes.numel() > 0 else 0}",
                f"Image size xyxy: [{img_w:.0f}, {img_h:.0f}, {img_w:.0f}, {img_h:.0f}]"
            ]
            y_offset = 20
            for text in info_text:
                cv2.putText(img, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 20
            
            # 保存图像
            output_path = os.path.join(output_dir, f"batch_{batch_idx}_target_vs_old.png")
            cv2.imwrite(output_path, img)
            print(f"✅ Saved visualization to {output_path}")
            print(f"   Target boxes range: {target_boxes.min().item():.1f} - {target_boxes.max().item():.1f}" if target_boxes.numel() > 0 else "   No target boxes")
            print(f"   Old boxes range: {old_boxes.min().item():.1f} - {old_boxes.max().item():.1f}" if old_boxes.numel() > 0 else "   No old boxes")
            
        except Exception as e:
            print(f"⚠️ Error in _visualize_target_vs_old_boxes: {e}")
    
    def _validate_bboxes(self, boxes_xyxy, min_area=1.0):
        """
        检验 bbox 的有效性
        
        Args:
            boxes_xyxy: torch.Tensor [N, 4] - 边界框，格式为 (x1, y1, x2, y2)，绝对坐标
            min_area: float - 最小面积阈值，面积小于此值的框将被过滤
            
        Returns:
            valid_mask: torch.Tensor [N] - bool 类型的 mask，True 表示有效的 bbox
        """
        if boxes_xyxy.numel() == 0 or boxes_xyxy.shape[0] == 0:
            return torch.empty((0,), dtype=torch.bool, device=boxes_xyxy.device)
        
        # 检查格式：确保 x2 >= x1 且 y2 >= y1
        valid_format = (boxes_xyxy[:, 2] >= boxes_xyxy[:, 0]) & (boxes_xyxy[:, 3] >= boxes_xyxy[:, 1])
        
        # 检查 NaN/Inf
        valid_finite = torch.isfinite(boxes_xyxy).all(dim=1)
        
        # 检查面积：计算面积，过滤掉面积 <= min_area 的退化框
        widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        areas = widths * heights
        valid_area = areas > min_area
        
        # 综合所有条件
        valid_mask = valid_format & valid_finite & valid_area
        
        # 如果发现无效框，打印警告信息
        if not valid_mask.all():
            invalid_count = (~valid_mask).sum().item()
            total_count = valid_mask.shape[0]
            print(f"[WARNING] _validate_bboxes: 发现 {invalid_count}/{total_count} 个无效的 bbox")
            if not valid_format.all():
                invalid_format_count = (~valid_format).sum().item()
                print(f"  - 格式无效 (x2 < x1 或 y2 < y1): {invalid_format_count} 个")
            if not valid_finite.all():
                invalid_finite_count = (~valid_finite).sum().item()
                print(f"  - 包含 NaN/Inf: {invalid_finite_count} 个")
            if not valid_area.all():
                invalid_area_count = (~valid_area).sum().item()
                print(f"  - 面积 <= {min_area}: {invalid_area_count} 个")
        
        return valid_mask
    
    def add_old_output_to_targets(self, old_output, targets, gt_instances, images, score_threshold=0.4, topk=10, seg=None):
        """
        从old_output中提取prev类（0到PREV_INTRODUCED_CLS-1）且置信度>τ的top10，
        并与seg中的bbox计算giou，只保留giou>0.7的bbox，然后将seg中的bbox代替old_boxes添加到targets中
        
        Args:
            old_output: List[Instances] - inference后处理的结果
            targets: List[dict] - 目标字典列表
            gt_instances: List[Instances] - 原始ground truth实例
            images: ImageList - 图像列表
            score_threshold: float - 置信度阈值τ
            topk: int - 取前k个
            seg: List[dict] - SAM分割标注
            
        Returns:
            targets: List[dict] - 更新后的targets
        """
        # self.prev_introduced_cls 是列表，例如 [0, 1, 2, ..., 19]
        use_sam_filter_old=False
        prev_class_max = len(self.prev_introduced_cls)  # PREV_INTRODUCED_CLS的值
        for i, (old_instances, target, gt_instance) in enumerate(zip(old_output, targets, gt_instances)):
            if old_instances is None or len(old_instances) == 0:
                continue

            # 获取图像尺寸信息
            h, w = gt_instance.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)

            # 从old_instances中提取预测
            old_boxes = old_instances.pred_boxes.tensor  # (N, 4) xyxy格式，绝对坐标
            old_scores = old_instances.scores  # (N,)
            old_classes = old_instances.pred_classes  # (N,)

            # 只保留prev类的预测（0到PREV_INTRODUCED_CLS-1）
            prev_mask = (old_classes >= 0) & (old_classes < prev_class_max)
            old_boxes = old_boxes[prev_mask]
            old_scores = old_scores[prev_mask]
            old_classes = old_classes[prev_mask]

            if len(old_scores) == 0:
                continue

            # 先按照 score_threshold 过滤一遍
            score_mask = old_scores > score_threshold
            old_boxes = old_boxes[score_mask]
            old_scores = old_scores[score_mask]
            old_classes = old_classes[score_mask]

            # 再将 old 输出按照 score 分成两部分：
            # (score_threshold, 0.5] 作为低置信度部分
            # (0.5, 1)              作为高置信度部分
            if len(old_scores) > 0:
                low_conf_mask = (old_scores > score_threshold) & (old_scores <= 0.5)
                high_conf_mask = old_scores > 0.5

                low_conf_boxes = old_boxes[low_conf_mask]
                low_conf_scores = old_scores[low_conf_mask]
                low_conf_classes = old_classes[low_conf_mask]

                high_conf_boxes = old_boxes[high_conf_mask]
                high_conf_scores = old_scores[high_conf_mask]
                high_conf_classes = old_classes[high_conf_mask]

                # # 可视化低/高置信度 old boxes（两种颜色，英文类别名）
                # try:
                #     if low_conf_boxes.numel() > 0 or high_conf_boxes.numel() > 0:
                #         # 复用 _visualize_target_vs_old_boxes：
                #         #   - 低置信度框：作为 target_boxes，画成绿色
                #         #   - 高置信度框：作为 old_boxes，画成红色
                #         self._visualize_target_vs_old_boxes(
                #             images=images,
                #             batch_idx=i,
                #             target_boxes=low_conf_boxes,
                #             old_boxes=high_conf_boxes,
                #             image_size_xyxy=image_size_xyxy,
                #             target_labels=low_conf_classes,
                #             old_labels=high_conf_classes,
                #             old_scores=high_conf_scores,
                #         )
                # except Exception as e:
                #     print(f"⚠️ Error in visualizing low/high confidence old boxes: {e}")

                # 使用 SAM box 替换低置信度 old box：
                # 计算 low_conf_boxes 与 targets 中 SAM boxes 的 IoU，
                # 若存在 IoU > 0.5 的 SAM box，则用该 SAM box 替换对应的 low_conf box。
                if (
                    low_conf_boxes.numel() > 0
                    and "sam_boxes_xyxy" in target
                    and target["sam_boxes_xyxy"].numel() > 0 and use_sam_filter_old
                ):
                    sam_boxes_xyxy = target["sam_boxes_xyxy"].to(old_boxes.device)
                    # 计算 IoU: [num_low_conf, num_sam]
                    iou_matrix = box_iou(low_conf_boxes, sam_boxes_xyxy)[0]
                    max_ious, best_sam_indices = torch.max(iou_matrix, dim=1)
                    replace_mask = max_ious > 0.5  # old 和 SAM 的 IoU 阈值

                    if replace_mask.any():
                        # 需要替换的 low_conf 在 old_boxes 中的下标
                        low_conf_indices = torch.nonzero(low_conf_mask, as_tuple=False).squeeze(1)
                        replace_indices_in_old = low_conf_indices[replace_mask]

                        # 对应的 SAM boxes
                        replacement_sam_boxes = sam_boxes_xyxy[best_sam_indices[replace_mask]]

                        # 用 SAM boxes 覆盖 old_boxes 中对应的 low_conf boxes
                        old_boxes[replace_indices_in_old] = replacement_sam_boxes

            if len(old_scores) == 0:
                continue

            selected_boxes = old_boxes
            selected_classes = old_classes
            # 如果当前targets中没有boxes，直接将所有selected_boxes按targets格式加入
            if "boxes_xyxy" not in target or target["boxes_xyxy"].numel() == 0:
                target_boxes = torch.empty((0, 4), dtype=torch.float, device=self.device)
            else:
                target_boxes = target["boxes_xyxy"].to(self.device)

            
            if target_boxes.numel() > 0:
                # 计算 selected_boxes 与 targets 中框的 IoU
                iou_matrix = box_iou(selected_boxes, target_boxes)[0]  # [num_selected, num_target]

                # 对每个 selected box，找到与任一 target box 的最大 IoU
                max_iou_per_selected, _ = torch.max(iou_matrix, dim=1)  # [num_selected]

                # 只保留与所有 target boxes 的 IoU 都 < 0.7 的 selected boxes
                keep_selected_mask = max_iou_per_selected < 0.7
            else:
                # 如果当前没有任何target box，则全部selected_boxes都保留
                keep_selected_mask = torch.ones(selected_boxes.shape[0], dtype=torch.bool, device=self.device)

            if not keep_selected_mask.any():
                continue

            new_boxes_xyxy = selected_boxes[keep_selected_mask]
            new_classes = selected_classes[keep_selected_mask]

            # 检验 bbox 有效性，过滤掉无效的 bbox
            valid_mask = self._validate_bboxes(new_boxes_xyxy)
            if not valid_mask.any():
                # 如果所有 bbox 都无效，跳过这个 target
                continue
            
            new_boxes_xyxy = new_boxes_xyxy[valid_mask]
            new_classes = new_classes[valid_mask]

            # 转换为cxcywh格式（归一化）
            new_boxes_cxcywh = box_xyxy_to_cxcywh(new_boxes_xyxy / image_size_xyxy)

            # 计算面积
            new_areas = (new_boxes_xyxy[:, 2] - new_boxes_xyxy[:, 0]) * \
                        (new_boxes_xyxy[:, 3] - new_boxes_xyxy[:, 1])

            # 更新image_size_xyxy_tgt
            old_boxes_count = len(target["boxes"]) if "boxes" in target else 0
            new_boxes_count = len(new_boxes_cxcywh)
            image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(old_boxes_count + new_boxes_count, 1)

            # 如果原来就有targets，先拼接旧的部分
            if old_boxes_count > 0:
                # 保留原有的labels/boxes/boxes_xyxy/area
                orig_labels = target["labels"]
                orig_boxes = target["boxes"]
                orig_boxes_xyxy = target["boxes_xyxy"]
                orig_areas = target["area"]

                # 拼接新旧
                target["labels"] = torch.cat([orig_labels, new_classes.to(self.device)])
                target["boxes"] = torch.cat([orig_boxes, new_boxes_cxcywh.to(self.device)])
                target["boxes_xyxy"] = torch.cat([orig_boxes_xyxy, new_boxes_xyxy.to(self.device)])
                target["area"] = torch.cat([orig_areas, new_areas.to(self.device)])
            else:
                # 没有旧框，直接用新框初始化
                target["labels"] = new_classes.to(self.device)
                target["boxes"] = new_boxes_cxcywh.to(self.device)
                target["boxes_xyxy"] = new_boxes_xyxy.to(self.device)
                target["area"] = new_areas.to(self.device)

            target["image_size_xyxy_tgt"] = image_size_xyxy_tgt.to(self.device)

        return targets
        # for i, (old_instances, target, gt_instance) in enumerate(zip(old_output, targets, gt_instances)):
        #     if old_instances is None or len(old_instances) == 0:
        #         continue

        #     # 获取图像尺寸信息
        #     # 从已有 tensor 获取正确的 device（多卡训练时很重要）
        #     device = target["labels"].device if "labels" in target and target["labels"].numel() > 0 else self.device
        #     h, w = gt_instance.image_size
        #     image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=device)

        #     # 从old_instances中提取预测
        #     old_boxes = old_instances.pred_boxes.tensor  # (N, 4) xyxy格式，绝对坐标
        #     old_scores = old_instances.scores  # (N,)
        #     old_classes = old_instances.pred_classes  # (N,)

        #     # 只保留prev类的预测（0到PREV_INTRODUCED_CLS-1）
        #     prev_mask = (old_classes >= 0) & (old_classes < prev_class_max)
        #     old_boxes = old_boxes[prev_mask]
        #     old_scores = old_scores[prev_mask]
        #     old_classes = old_classes[prev_mask]

        #     if len(old_scores) == 0:
        #         continue

        #     # 只保留置信度>τ的预测
        #     score_mask = old_scores > score_threshold
        #     old_boxes = old_boxes[score_mask]
        #     old_scores = old_scores[score_mask]
        #     old_classes = old_classes[score_mask]

        #     if len(old_scores) == 0:
        #         continue

        #     selected_boxes = old_boxes
        #     selected_classes = old_classes
        #     # 如果当前targets中没有boxes，直接将所有selected_boxes按targets格式加入
        #     if "boxes_xyxy" not in target or target["boxes_xyxy"].numel() == 0:
        #         target_boxes = torch.empty((0, 4), dtype=torch.float, device=device)
        #     else:
        #         target_boxes = target["boxes_xyxy"].to(device)

        #     if target_boxes.numel() > 0:
        #         # 计算 selected_boxes 与 targets 中框的 IoU
        #         iou_matrix = box_iou(selected_boxes, target_boxes)[0]  # [num_selected, num_target]

        #         # 对每个 selected box，找到与任一 target box 的最大 IoU
        #         max_iou_per_selected, _ = torch.max(iou_matrix, dim=1)  # [num_selected]

        #         # 只保留与所有 target boxes 的 IoU 都 < 0.7 的 selected boxes
        #         keep_selected_mask = max_iou_per_selected < 0.7 # gt和old的iou阈值
        #     else:
        #         # 如果当前没有任何target box，则全部selected_boxes都保留
        #         keep_selected_mask = torch.ones(selected_boxes.shape[0], dtype=torch.bool, device=device)

        #     if not keep_selected_mask.any():
        #         continue

        #     # 获取通过 IoU 过滤后的 scores
        #     selected_scores = old_scores[keep_selected_mask]
        #     new_boxes_xyxy = selected_boxes[keep_selected_mask]
        #     new_classes = selected_classes[keep_selected_mask]

        #     # 根据置信度分类 old_targets
        #     high_conf_mask = selected_scores > 0.5  # 置信度 > 0.5
        #     low_conf_mask = (selected_scores >= 0.3) & (selected_scores <= 0.5)  # 置信度在 0.3-0.5 之间
            
        #     # 收集所有需要合并到 targets 的 boxes、labels、areas
        #     all_new_boxes_xyxy = []
        #     all_new_classes = []
        #     all_new_areas = []
            
        #     # 处理高置信度 old_targets (> 0.5)
        #     if high_conf_mask.any():
        #         high_conf_boxes_xyxy = new_boxes_xyxy[high_conf_mask]
        #         high_conf_classes = new_classes[high_conf_mask]
                
        #         # 检查与现有 target_boxes 的 IoU
        #         if target_boxes.numel() > 0:
        #             # 计算 high_conf_boxes 与 targets 中框的 IoU
        #             iou_matrix = box_iou(high_conf_boxes_xyxy, target_boxes)[0]  # [num_high_conf, num_target]
        #             # 对每个 high_conf box，找到与任一 target box 的最大 IoU
        #             max_iou_per_high_conf, _ = torch.max(iou_matrix, dim=1)  # [num_high_conf]
        #             # 只保留与所有 target boxes 的 IoU 都 < 0.7 的 high_conf boxes
        #             keep_high_conf_mask = max_iou_per_high_conf < 0.7
        #         else:
        #             # 如果当前没有任何target box，则全部high_conf_boxes都保留
        #             keep_high_conf_mask = torch.ones(high_conf_boxes_xyxy.shape[0], dtype=torch.bool, device=device)
                
        #         if keep_high_conf_mask.any():
        #             filtered_high_conf_boxes_xyxy = high_conf_boxes_xyxy[keep_high_conf_mask]
        #             filtered_high_conf_classes = high_conf_classes[keep_high_conf_mask]
                    
        #             # 转换为cxcywh格式（归一化）
        #             filtered_high_conf_boxes_cxcywh = box_xyxy_to_cxcywh(filtered_high_conf_boxes_xyxy / image_size_xyxy)
        #             # 计算面积
        #             filtered_high_conf_areas = (filtered_high_conf_boxes_xyxy[:, 2] - filtered_high_conf_boxes_xyxy[:, 0]) * \
        #                                       (filtered_high_conf_boxes_xyxy[:, 3] - filtered_high_conf_boxes_xyxy[:, 1])
                    
        #             all_new_boxes_xyxy.append(filtered_high_conf_boxes_xyxy)
        #             all_new_classes.append(filtered_high_conf_classes)
        #             all_new_areas.append(filtered_high_conf_areas)

        #     # 处理低置信度 old_targets (0.3-0.5)
        #     if low_conf_mask.any():
        #         low_conf_boxes_xyxy = new_boxes_xyxy[low_conf_mask]
        #         low_conf_classes = new_classes[low_conf_mask]
        #         low_conf_scores = selected_scores[low_conf_mask]
                
        #         # 只有当 use_sam_filter_old 为 True 时才执行 SAM box 替换逻辑
        #         if use_sam_filter_old:
        #             # 从 targets 中获取 SAM boxes（prepare_targets 中已经处理好的）
        #             sam_boxes_xyxy = None
        #             if "sam_boxes_xyxy" in target and target["sam_boxes_xyxy"].numel() > 0:
        #                 sam_boxes_xyxy = target["sam_boxes_xyxy"].to(device)
                    
        #             # 如果存在 SAM boxes，计算 IoU 并替换
        #             if sam_boxes_xyxy is not None and len(sam_boxes_xyxy) > 0:
        #                 # 计算 low_conf_boxes 与 SAM boxes 的 IoU 矩阵
        #                 iou_matrix = box_iou(low_conf_boxes_xyxy, sam_boxes_xyxy)[0]  # [num_low_conf, num_sam]
        #                 # 对每个 low_conf box，找到最大 IoU 的 SAM box
        #                 max_ious, best_sam_indices = torch.max(iou_matrix, dim=1)  # [num_low_conf]
        #                 # 找到 IoU > 0.5 的 low_conf boxes
        #                 replace_mask = max_ious > 0.5  # old和sam的iou阈值
                        
        #                 if replace_mask.any():
        #                     # 用对应的 SAM box 替换
        #                     replacement_sam_boxes = sam_boxes_xyxy[best_sam_indices[replace_mask]]
                            
        #                     # 可视化替换前的 low_conf boxes 和替换后的 SAM boxes
        #                     if self.viz_count < self.max_viz_count:
        #                         # 获取被替换的 low_conf boxes 和对应的 labels、scores
        #                         replaced_low_conf_boxes = low_conf_boxes_xyxy[replace_mask].cpu().numpy()
        #                         replaced_low_conf_labels = low_conf_classes[replace_mask].cpu().numpy()
        #                         replaced_low_conf_scores = low_conf_scores[replace_mask].cpu().numpy()
        #                         replaced_sam_boxes = replacement_sam_boxes.cpu().numpy()
                                
        #                         # 对每个被替换的 box 进行可视化
        #                         for box_idx in range(len(replaced_low_conf_boxes)):
        #                             self._visualize_low_conf_replacement(
        #                                 images=images,
        #                                 batch_idx=i,
        #                                 low_conf_box=replaced_low_conf_boxes[box_idx],
        #                                 sam_box=replaced_sam_boxes[box_idx],
        #                                 low_conf_label=replaced_low_conf_labels[box_idx],
        #                                 low_conf_score=replaced_low_conf_scores[box_idx],
        #                                 image_size_xyxy=image_size_xyxy.cpu().numpy()
        #                             )
        #                         self.viz_count += len(replaced_low_conf_boxes)
                            
        #                     # 更新被替换的 boxes
        #                     low_conf_boxes_xyxy[replace_mask] = replacement_sam_boxes
                
        #         # 检查与现有 target_boxes 的 IoU
        #         if target_boxes.numel() > 0:
        #             # 计算 low_conf_boxes 与 targets 中框的 IoU
        #             iou_matrix = box_iou(low_conf_boxes_xyxy, target_boxes)[0]  # [num_low_conf, num_target]
        #             # 对每个 low_conf box，找到与任一 target box 的最大 IoU
        #             max_iou_per_low_conf, _ = torch.max(iou_matrix, dim=1)  # [num_low_conf]
        #             # 只保留与所有 target boxes 的 IoU 都 < 0.7 的 low_conf boxes
        #             keep_low_conf_mask = max_iou_per_low_conf < 0.7
        #         else:
        #             # 如果当前没有任何target box，则全部low_conf_boxes都保留
        #             keep_low_conf_mask = torch.ones(low_conf_boxes_xyxy.shape[0], dtype=torch.bool, device=device)
                
        #         if keep_low_conf_mask.any():
        #             filtered_low_conf_boxes_xyxy = low_conf_boxes_xyxy[keep_low_conf_mask]
        #             filtered_low_conf_classes = low_conf_classes[keep_low_conf_mask]
                    
        #             # 转换为cxcywh格式（归一化）
        #             filtered_low_conf_boxes_cxcywh = box_xyxy_to_cxcywh(filtered_low_conf_boxes_xyxy / image_size_xyxy)
        #             # 计算面积
        #             filtered_low_conf_areas = (filtered_low_conf_boxes_xyxy[:, 2] - filtered_low_conf_boxes_xyxy[:, 0]) * \
        #                                      (filtered_low_conf_boxes_xyxy[:, 3] - filtered_low_conf_boxes_xyxy[:, 1])
                    
        #             all_new_boxes_xyxy.append(filtered_low_conf_boxes_xyxy)
        #             all_new_classes.append(filtered_low_conf_classes)
        #             all_new_areas.append(filtered_low_conf_areas)

        #     # 将所有过滤后的 old_targets 合并到 targets 的主字段中
        #     if len(all_new_boxes_xyxy) > 0:
        #         # 合并所有 new boxes
        #         merged_new_boxes_xyxy = torch.cat(all_new_boxes_xyxy, dim=0)
        #         merged_new_classes = torch.cat(all_new_classes, dim=0)
        #         merged_new_areas = torch.cat(all_new_areas, dim=0)
        #         merged_new_boxes_cxcywh = box_xyxy_to_cxcywh(merged_new_boxes_xyxy / image_size_xyxy)
                
        #         # 更新image_size_xyxy_tgt
        #         old_boxes_count = len(target["boxes"]) if "boxes" in target and target["boxes"].numel() > 0 else 0
        #         new_boxes_count = len(merged_new_boxes_cxcywh)
        #         image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(old_boxes_count + new_boxes_count, 1)
                
        #         # 如果原来就有targets，先拼接旧的部分
        #         if old_boxes_count > 0:
        #             # 保留原有的labels/boxes/boxes_xyxy/area
        #             orig_labels = target["labels"]
        #             orig_boxes = target["boxes"]
        #             orig_boxes_xyxy = target["boxes_xyxy"]
        #             orig_areas = target["area"]
                    
        #             # 拼接新旧
        #             target["labels"] = torch.cat([orig_labels, merged_new_classes.to(device)])
        #             target["boxes"] = torch.cat([orig_boxes, merged_new_boxes_cxcywh.to(device)])
        #             target["boxes_xyxy"] = torch.cat([orig_boxes_xyxy, merged_new_boxes_xyxy.to(device)])
        #             target["area"] = torch.cat([orig_areas, merged_new_areas.to(device)])
        #         else:
        #             # 没有旧框，直接用新框初始化
        #             target["labels"] = merged_new_classes.to(device)
        #             target["boxes"] = merged_new_boxes_cxcywh.to(device)
        #             target["boxes_xyxy"] = merged_new_boxes_xyxy.to(device)
        #             target["area"] = merged_new_areas.to(device)
                
        #         target["image_size_xyxy_tgt"] = image_size_xyxy_tgt.to(device)

        # return targets
    
    def _visualize_low_conf_replacement(self, images, batch_idx, low_conf_box, sam_box, low_conf_label, low_conf_score, image_size_xyxy):
        """可视化 low_conf box 和替换后的 SAM box
        
        Args:
            images: ImageList 对象，包含图像 tensor 和尺寸信息
            batch_idx: batch 索引
            low_conf_box: 替换前的 low_conf box [4] (x1, y1, x2, y2) 绝对坐标
            sam_box: 替换后的 SAM box [4] (x1, y1, x2, y2) 绝对坐标
            low_conf_label: low_conf box 对应的类别索引
            low_conf_score: low_conf box 对应的置信度分数
            image_size_xyxy: 图像尺寸 [2] (w, h)
        """
        try:
            # 创建输出目录
            output_dir = "low_conf_replacement_visualization"
            os.makedirs(output_dir, exist_ok=True)
            
            # 从 images 中获取图像 tensor 和实际尺寸
            if hasattr(images, 'tensor'):
                # ImageList 类型
                img_tensor = images.tensor[batch_idx]  # [C, H, W]（可能包含 padding）
                # 获取增强后图像的实际尺寸（不包括 padding）
                if hasattr(images, 'image_sizes') and batch_idx < len(images.image_sizes):
                    aug_size = images.image_sizes[batch_idx]  # (h, w)
                    aug_h, aug_w = aug_size[0], aug_size[1]
                else:
                    # 如果没有 image_sizes，使用 tensor 的尺寸（可能包含 padding）
                    aug_h, aug_w = img_tensor.shape[-2], img_tensor.shape[-1]
            elif isinstance(images, torch.Tensor):
                # 直接是 tensor
                img_tensor = images[batch_idx]  # [C, H, W]
                aug_h, aug_w = img_tensor.shape[-2], img_tensor.shape[-1]
            else:
                return
            
            # 获取原始图像尺寸
            # image_size_xyxy 格式是 [w, h, w, h]，取前两个值
            if len(image_size_xyxy) >= 2:
                img_w, img_h = image_size_xyxy[0], image_size_xyxy[1]
            else:
                img_w, img_h = image_size_xyxy[0], image_size_xyxy[0]
            
            # 将 bbox 坐标从原始图像尺寸映射到增强后的图像尺寸
            scale_x = aug_w / img_w if img_w > 0 else 1.0
            scale_y = aug_h / img_h if img_h > 0 else 1.0
            low_conf_box = low_conf_box.copy()
            sam_box = sam_box.copy()
            low_conf_box[[0, 2]] *= scale_x
            low_conf_box[[1, 3]] *= scale_y
            sam_box[[0, 2]] *= scale_x
            sam_box[[1, 3]] *= scale_y
            
            # 确保 img_tensor 和归一化参数在同一设备上
            device = img_tensor.device
            pixel_mean = self.pixel_mean.to(device)
            pixel_std = self.pixel_std.to(device)
            
            # 确保pixel_mean和pixel_std的维度正确
            if pixel_mean.dim() != 3:
                pixel_mean = pixel_mean.view(3, 1, 1)
            if pixel_std.dim() != 3:
                pixel_std = pixel_std.view(3, 1, 1)
            
            # 检查图像tensor的值范围，判断是否需要反归一化
            img_min = img_tensor.min().item()
            img_max = img_tensor.max().item()
            
            with torch.no_grad():
                # 如果图像值已经在0-255范围且均值接近pixel_mean，可能已经反归一化
                # 否则进行反归一化
                if img_min >= -5.0 and img_max <= 5.0:
                    # 图像值在归一化后的典型范围内（-5到5），需要反归一化
                    # 反归一化公式：x * pixel_std + pixel_mean
                    img_tensor_denorm = img_tensor * pixel_std + pixel_mean
                elif img_min >= 0 and img_max <= 255:
                    # 图像值已经在0-255范围，可能已经反归一化，直接使用
                    img_tensor_denorm = img_tensor
                else:
                    # 其他情况，尝试反归一化
                    img_tensor_denorm = img_tensor * pixel_std + pixel_mean
                
                # 转换为 numpy 并调整维度顺序：CHW -> HWC
                img_np = img_tensor_denorm.cpu().numpy()
                if img_np.shape[0] == 3:  # RGB
                    img_np = img_np.transpose(1, 2, 0)  # [H, W, C]
                else:
                    return
                
                # 确保值在 [0, 255] 范围内并转换为 uint8
                img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                
                # 确保图像是连续的（避免某些OpenCV操作出错）
                img_np = np.ascontiguousarray(img_np)
            
                # 转换为 BGR 格式（OpenCV 使用 BGR）
                # 注意：pixel_mean是RGB格式 [R, G, B]，所以反归一化后的图像也是RGB格式
                # 需要转换为BGR供OpenCV使用
                if img_np.shape[2] == 3:
                    # RGB -> BGR
                    img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                else:
                    img = img_np
            
            # 裁剪图像到实际尺寸（去除 padding）
            if hasattr(images, 'image_sizes') and batch_idx < len(images.image_sizes):
                # 使用 image_sizes 中的实际尺寸
                actual_h, actual_w = aug_h, aug_w
                img = img[:actual_h, :actual_w]
            else:
                actual_h, actual_w = img.shape[:2]
            
            # 绘制替换前的 low_conf box（红色）
            x1_low, y1_low, x2_low, y2_low = low_conf_box.astype(int)
            x1_low = max(0, min(x1_low, actual_w-1))
            y1_low = max(0, min(y1_low, actual_h-1))
            x2_low = max(x1_low+1, min(x2_low, actual_w))
            y2_low = max(y1_low+1, min(y2_low, actual_h))
            cv2.rectangle(img, (x1_low, y1_low), (x2_low, y2_low), (0, 0, 255), 2)  # 红色
            
            # 添加 low_conf box 的类别名称和 score 标签
            label_text = "Low Conf"
            if low_conf_label is not None and low_conf_label < len(self.class_names):
                class_name = self.class_names[low_conf_label]
                score_str = f"{low_conf_score:.2f}" if low_conf_score is not None else "N/A"
                label_text = f"Low Conf: {class_name} ({score_str})"
            elif low_conf_score is not None:
                score_str = f"{low_conf_score:.2f}"
                label_text = f"Low Conf: {score_str}"
            
            # 计算文本大小以确定背景框
            (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            # 绘制文本背景（白色半透明）
            cv2.rectangle(img, (x1_low, y1_low - text_height - baseline - 5), 
                         (x1_low + text_width, y1_low), (255, 255, 255), -1)
            # 绘制文本
            cv2.putText(img, label_text, (x1_low, y1_low - baseline - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 绘制替换后的 SAM box（绿色）
            x1_sam, y1_sam, x2_sam, y2_sam = sam_box.astype(int)
            x1_sam = max(0, min(x1_sam, actual_w-1))
            y1_sam = max(0, min(y1_sam, actual_h-1))
            x2_sam = max(x1_sam+1, min(x2_sam, actual_w))
            y2_sam = max(y1_sam+1, min(y2_sam, actual_h))
            cv2.rectangle(img, (x1_sam, y1_sam), (x2_sam, y2_sam), (0, 255, 0), 2)  # 绿色
            
            # 添加 SAM box 的标签（包含类别和 score）
            sam_label_text = "SAM Box"
            if low_conf_label is not None and low_conf_label < len(self.class_names):
                class_name = self.class_names[low_conf_label]
                score_str = f"{low_conf_score:.2f}" if low_conf_score is not None else "N/A"
                sam_label_text = f"SAM: {class_name} ({score_str})"
            elif low_conf_score is not None:
                score_str = f"{low_conf_score:.2f}"
                sam_label_text = f"SAM: {score_str}"
            
            # 计算文本大小以确定背景框
            (sam_text_width, sam_text_height), sam_baseline = cv2.getTextSize(sam_label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            # 绘制文本背景（白色半透明）
            cv2.rectangle(img, (x1_sam, y1_sam - sam_text_height - sam_baseline - 5), 
                         (x1_sam + sam_text_width, y1_sam), (255, 255, 255), -1)
            # 绘制文本
            cv2.putText(img, sam_label_text, (x1_sam, y1_sam - sam_baseline - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 保存图像
            filename = f"low_conf_replacement_{batch_idx}_{self.viz_count}.jpg"
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img)
            
        except Exception as e:
            # 可视化失败不影响训练，只打印错误信息
            pass
    def forward(self, batched_inputs, do_postprocess=True):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper` .
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:

                * image: Tensor, image in (C, H, W) format.
                * instances: Instances

                Other information that's included in the original dicts, such as:

                * "height", "width" (int): the output resolution of the model, used in inference.
                  See :meth:`postprocess` for details.
        """
        images, images_whwh, image_filenames = self.preprocess_image(batched_inputs)
        if isinstance(images, (list, torch.Tensor)):
            images = nested_tensor_from_tensor_list(images)

        # Feature Extraction.
        backbone_out = self.backbone(images.tensor)
        if isinstance(backbone_out, (list, tuple)) and len(backbone_out) == 2:
            src, clip_vis_features = backbone_out
        else:
            src, clip_vis_features = backbone_out, None
        features = list()
        for f in self.in_features:
            feature = src[f]
            features.append(feature)
        cl = getattr(self, "cl_flag", False)
        old_result = None  # 初始化old_result
        if cl and not self.old_created.item() and self.training:
            self.old_model = copy.deepcopy(self)
            # 冻结旧模型参数，避免梯度计算和显存开销
            for p in self.old_model.parameters():
                p.requires_grad_(False)
            self.old_model.eval()
            # 为 old_model 单独设置更短的扩散步数和采样次数，减少训练时伪标签生成的开销
            # 直接在这里手动赋值，方便根据需要修改
            old_sample_step = 5   # TODO: 手动修改为你希望的扩散步数  default=20
            old_m_step = 1         # TODO: 手动修改为你希望的采样次数  default=1
            # 直接修改 old_model 上的超参数，用于其内部的 ddim_sample / time loop
            self.old_model.sampling_timesteps = old_sample_step
            self.old_model.multiple_sample = old_m_step
            print(f"[INFO] old_model sampling set: OLD_SAMPLE_STEP={old_sample_step}, OLD_M_STEP={old_m_step}")
            self.old_created.fill_(True)
        if cl and self.old_created.item():
            # 安全检查：如果 old_created 为 True 但 old_model 为 None，说明加载权重时出现问题
            if self.old_model is None:
                raise RuntimeError(
                    "old_created is True but old_model is None. "
                    "This may indicate that the checkpoint was not loaded correctly. "
                    "Please check if the checkpoint contains old_model weights."
                )
            old_features = list()
            old_backbone_out = self.old_model.backbone(images.tensor)
            if isinstance(old_backbone_out, (list, tuple)) and len(old_backbone_out) == 2:
                old_src, _ = old_backbone_out
            else:
                old_src = old_backbone_out
            for f in self.old_model.in_features:
                old_feature = old_src[f]
                old_features.append(old_feature)
        # Prepare Proposals.
        if not self.training:
            results = self.ddim_sample(batched_inputs, features, images_whwh, images, image_filenames, do_postprocess=do_postprocess)
            return results

        if self.training:
            # If freeze_weights is True, use torch.no_grad() to prevent gradient computation
            # This allows loss computation and statistics collection without updating weights
            if self.freeze_weights:
                with torch.no_grad():
                    gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
                    uk_instances = [x["uk_instances"].to(self.device) for x in batched_inputs]
                    seg_annotations = [x.get("seg_annotations", []) for x in batched_inputs]
                    
                    targets, x_boxes, noises, t, uk_targets = self.prepare_targets(gt_instances,seg_annotations=seg_annotations,image_filenames=image_filenames,images=images,uk_instances=uk_instances)
                    t = t.squeeze(-1)
                    x_boxes = x_boxes * images_whwh[:, None, :]
                    old_output = None
                    # 使用 old_model 自身的 ddim_sample 在当前 batch 上生成伪标签（增强后坐标系）
                    if cl and self.old_created.item() and old_features is not None:
                        old_output = self.old_model.ddim_sample(
                            batched_inputs=batched_inputs,
                            backbone_feats=old_features,
                            images_whwh=images_whwh,
                            images=images,
                            image_filenames=image_filenames,
                            clip_denoised=True,
                            do_postprocess=False,
                        )
                        # 从old_output中提取prev类且置信度>τ的top10，添加到targets中
                        targets = self.add_old_output_to_targets(
                            old_output, targets, gt_instances, images, score_threshold=0.2, seg=seg_annotations
                        )
                    outputs_class, output_objectness, outputs_coord, proposal_features = self.head(
                        features,
                        x_boxes,
                        t,
                        None,
                        vision_backboneft=clip_vis_features,
                        backbone=getattr(getattr(self.backbone, "bottom_up_clip", None), "clip_backbone", None)
                        or getattr(getattr(self.backbone, "bottom_up", None), "clip_backbone", None),
                        images_whwh=images_whwh,
                        images_whwh_padded=torch.tensor(
                            [images.tensor.shape[-1], images.tensor.shape[-2], images.tensor.shape[-1], images.tensor.shape[-2]],
                            dtype=torch.float32,
                            device=images.tensor.device,
                        ).unsqueeze(0).repeat(images_whwh.shape[0], 1),
                        targets=targets,
                        imagetensor=images.tensor,
                    )
                    output = {'pred_logits': outputs_class[-1], 'pred_objectness': output_objectness[-1], 'pred_boxes': outputs_coord[-1], 'proposal_features': proposal_features}

                    if os.getenv("TQ_FILTER_SEG", os.getenv("TQ_VIS_SAMPLE_GT", "0")) == "1":
                        self._filter_seg_annotations_by_attr_prob(
                            clip_vis_features=clip_vis_features,
                            targets=targets,
                            thr=float(os.getenv("TQ_FILTER_THR", "0.2")),
                        )
                        print(float(os.getenv("TQ_FILTER_THR", "0.2")))

                    if self.deep_supervision:
                        output['aux_outputs'] = [{'pred_logits': a, 'pred_objectness': b, 'pred_boxes': c}
                                                 for a, b, c in zip(outputs_class[:-1], output_objectness[:-1], outputs_coord[:-1])]
                    
                    # Compute loss for statistics (no gradients)
                    tq_categories, text_features, tq_category_ids = self._get_attr_text_features()
                    text_query_assigner = getattr(self.head, "text_query_assigner", None)
                    clip_backbone = (
                        getattr(getattr(self.backbone, "bottom_up_clip", None), "clip_backbone", None)
                        or getattr(getattr(self.backbone, "bottom_up", None), "clip_backbone", None)
                    )
                    loss_dict = self.criterion(
                        output,
                        targets,
                        images,
                        cl=cl,
                        uk_targets=uk_targets,
                        clip_vis_features=clip_vis_features,
                        text_features=text_features,
                        text_query_assigner=text_query_assigner,
                        clip_backbone=clip_backbone,
                        tq_thr=0.15,
                        tq_categories=tq_categories,
                        tq_category_ids=tq_category_ids,
                    )
                    weight_dict = self.criterion.weight_dict
                    for k in loss_dict.keys():
                        if k in weight_dict:
                            loss_dict[k] *= weight_dict[k]
                
                print("[INFO] FREEZE_WEIGHTS=True: Loss computed for analysis, no gradients (weights will not update).")
                # Return a dummy loss with zero gradient to prevent backward() error
                dummy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
                # Store actual loss values in a separate key for logging
                loss_dict['_frozen_mode'] = True
                # Add dummy loss that can be safely backwarded
                loss_dict['loss_dummy'] = dummy_loss
            else:
                # Normal training mode
                gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
                uk_instances = [x["uk_instances"].to(self.device) for x in batched_inputs]
                seg_annotations = [x.get("seg_annotations", []) for x in batched_inputs]
                
                targets, x_boxes, noises, t, uk_targets = self.prepare_targets(gt_instances,seg_annotations=seg_annotations,image_filenames=image_filenames,images=images,uk_instances=uk_instances)
                t = t.squeeze(-1)
                x_boxes = x_boxes * images_whwh[:, None, :]
                old_output = None
                # Noise strength for SAM prior initialization (0..1).
                # Keep `t` for diffusion; use `t_sam` only for seg-box perturbation.
                # t_sam is a single amplitude scalar in (0,1) (shared across the batch).
                t_sam = 0.1
                sam_prior_boxes = None
                #self._init_sam_prior_boxes(
                #     targets=targets,
                #     x_boxes=x_boxes,
                #     images_whwh=images_whwh,
                #     t_sam=t_sam,
                # )
                if cl and self.old_created.item() and old_features is not None:
                        # 检查 old_model 的权重是否包含 nan/inf
                        if self.old_model is not None:
                            for name, param in self.old_model.named_parameters():
                                if torch.isnan(param).any() or torch.isinf(param).any():
                                    print(f"[ERROR] old_model.{name} contains nan/inf!")
                                    print(f"  nan count: {torch.isnan(param).sum().item()}, inf count: {torch.isinf(param).sum().item()}")
                        # 旧模型仅用于提供辅助目标，不需要梯度
                        with torch.no_grad():
                            # 使用 old_model 的 ddim_sample 在当前 batch 上生成伪标签（增强后坐标系）
                            old_output = self.old_model.ddim_sample(
                                batched_inputs=batched_inputs,
                                backbone_feats=old_features,
                                images_whwh=images_whwh,
                                images=images,
                                image_filenames=image_filenames,
                                clip_denoised=True,
                                do_postprocess=False,
                            )
                        # 从old_output中提取prev类且置信度>τ的top10，添加到targets中
                        targets = self.add_old_output_to_targets(
                            old_output, targets, gt_instances, images, score_threshold=0.3, seg=seg_annotations
                        )
                outputs_class, output_objectness, outputs_coord, proposal_features = self.head(
                    features,
                    x_boxes,
                    t,
                    None,
                    vision_backboneft=clip_vis_features,
                    backbone=getattr(getattr(self.backbone, "bottom_up_clip", None), "clip_backbone", None)
                    or getattr(getattr(self.backbone, "bottom_up", None), "clip_backbone", None),
                    images_whwh=images_whwh,
                    images_whwh_padded=torch.tensor(
                        [images.tensor.shape[-1], images.tensor.shape[-2], images.tensor.shape[-1], images.tensor.shape[-2]],
                        dtype=torch.float32,
                        device=images.tensor.device,
                    ).unsqueeze(0).repeat(images_whwh.shape[0], 1),
                    targets=targets,
                    imagetensor=images.tensor,
                    uk_targets=uk_targets,
                )
                # 检查主模型的输出是否包含 nan/inf
                if torch.isnan(outputs_coord[-1]).any() or torch.isinf(outputs_coord[-1]).any():
                    print(f"[ERROR] outputs_coord contains nan/inf!")
                    print(f"  nan count: {torch.isnan(outputs_coord[-1]).sum().item()}, inf count: {torch.isinf(outputs_coord[-1]).sum().item()}")
                    print(f"  outputs_coord min: {outputs_coord[-1].min().item()}, max: {outputs_coord[-1].max().item()}")
                    print(f"  x_boxes min: {x_boxes.min().item()}, max: {x_boxes.max().item()}")
                    print(f"  t min: {t.min().item()}, max: {t.max().item()}")
                output = {'pred_logits': outputs_class[-1], 'pred_objectness': output_objectness[-1], 'pred_boxes': outputs_coord[-1], 'proposal_features': proposal_features}

                if os.getenv("TQ_FILTER_SEG", os.getenv("TQ_VIS_SAMPLE_GT", "0")) == "1":
                    self._filter_seg_annotations_by_attr_prob(
                        clip_vis_features=clip_vis_features,
                        targets=targets,
                        thr=float(os.getenv("TQ_FILTER_THR", "0.2")),
                    )
                    print(f"filter  seg annotations by attr prob done")
                    print(float(os.getenv("TQ_FILTER_THR", "0.2")))

                if self.deep_supervision:
                    output['aux_outputs'] = [{'pred_logits': a, 'pred_objectness': b, 'pred_boxes': c}
                                             for a, b, c in zip(outputs_class[:-1], output_objectness[:-1], outputs_coord[:-1])]
                
                # Compute loss normally (with gradients)
                tq_categories, text_features, tq_category_ids = self._get_attr_text_features()
                text_query_assigner = getattr(self.head, "text_query_assigner", None)
                clip_backbone = (
                    getattr(getattr(self.backbone, "bottom_up_clip", None), "clip_backbone", None)
                    or getattr(getattr(self.backbone, "bottom_up", None), "clip_backbone", None)
                )
                loss_dict = self.criterion(
                    output,
                    targets,
                    images,
                    cl=cl,
                    uk_targets=uk_targets,
                    clip_vis_features=clip_vis_features,
                    text_features=text_features,
                    text_query_assigner=text_query_assigner,
                    clip_backbone=clip_backbone,
                    tq_thr=0.15,
                    tq_categories=tq_categories,
                    tq_category_ids=tq_category_ids,
                )
                weight_dict = self.criterion.weight_dict
                for k in loss_dict.keys():
                    if k in weight_dict:
                        loss_dict[k] *= weight_dict[k]
            
            return loss_dict

    def prepare_diffusion_concat(self, gt_boxes):
        """
        :param gt_boxes: (cx, cy, w, h), normalized
        :param num_proposals:
        """
        t = torch.randint(0, self.num_timesteps, (1,), device=self.device).long()
        noise = torch.randn(self.num_proposals, 4, device=self.device)

        num_gt = gt_boxes.shape[0]
        if not num_gt:  # generate fake gt boxes if empty gt boxes
            gt_boxes = torch.as_tensor([[0.5, 0.5, 1., 1.]], dtype=torch.float, device=self.device)
            num_gt = 1

        box_placeholder = torch.randn(self.num_proposals - num_gt, 4,
                                      device=self.device) / 6. + 0.5  # 3sigma = 1/2 --> sigma: 1/6
        box_placeholder[:, 2:] = torch.clip(box_placeholder[:, 2:], min=1e-4)
        x_start = torch.randn(self.num_proposals, 4, device=self.device)

        x_start = (x_start * 2. - 1.) * self.scale

        # noise sample
        x = self.q_sample(x_start=x_start, t=t, noise=noise)

        x = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        x = ((x / self.scale) + 1) / 2.

        diff_boxes = box_cxcywh_to_xyxy(x)

        return diff_boxes, noise, t

    def _init_sam_prior_boxes(self, *, targets, x_boxes, images_whwh, t_sam):
        """
        Initialize `sam_prior_boxes` with noisy SAM(seg) boxes.

        - Output format matches `x_boxes`: absolute `xyxy` in augmented image space.
        - For each image b: noisy seg boxes are placed into `sam_prior_boxes[b, :k]`;
          remaining slots are kept as `x_boxes` (random/noise boxes).

        Args:
            targets: list[dict], each dict may contain `sam_boxes_xyxy` [Ns,4] absolute xyxy.
            x_boxes: Tensor [B, P, 4], used as base/random fill (absolute xyxy).
            images_whwh: Tensor [B, 4] = [w,h,w,h] for each image in augmented space.
            t_sam: noise strength in (0,1) with shape [B] or broadcastable to [B,1,1].
        """

        # Only keep first SAM_PRIOR_NUM (or fewer if NUM_PROPOSALS is smaller).
        sam_cap = min(self.sam_prior_num, x_boxes.shape[1])
        sam_prior_boxes = x_boxes[:, :sam_cap, :].clone()

        # Allow `t_sam` to be either a Tensor or a python float (manual override).
        if torch.is_tensor(t_sam):
            t_sam = t_sam.to(dtype=torch.float32, device=x_boxes.device)
        else:
            t_sam = torch.tensor(float(t_sam), dtype=torch.float32, device=x_boxes.device)
        # If `t_sam` is a scalar (single amplitude), share it across batch.
        if t_sam.numel() == 1:
            t_sam = t_sam.view(1, 1, 1).expand(len(targets), 1, 1)  # [B,1,1]
        if t_sam.dim() == 1:
            t_sam = t_sam[:, None, None]  # [B,1,1]
        elif t_sam.dim() == 2 and t_sam.shape[1] == 1:
            t_sam = t_sam[:, :, None]  # [B,1,1]
        elif t_sam.dim() != 3:
            t_sam = t_sam.view(-1, 1, 1)

        for b in range(len(targets)):
            if not isinstance(targets[b], dict):
                continue
            seg_xyxy = targets[b].get("sam_boxes_xyxy", None)
            if seg_xyxy is None or (not torch.is_tensor(seg_xyxy)) or seg_xyxy.numel() == 0:
                continue

            seg_xyxy = seg_xyxy.to(device=x_boxes.device, dtype=x_boxes.dtype)  # absolute xyxy
            wh = images_whwh[b].to(device=x_boxes.device, dtype=x_boxes.dtype).clamp_min(1e-6)  # [4]

            # Add noise in normalized cxcywh space for stability, then convert back to absolute xyxy.
            seg_norm_xyxy = (seg_xyxy / wh[None, :]).clamp(0.0, 1.0)
            seg_norm_cxcywh = box_xyxy_to_cxcywh(seg_norm_xyxy)
            # DN-DETR style box noise:
            # - center: add offset proportional to (w,h) and t_sam
            # - size:  multiplicative noise around 1 with scale t_sam
            # (all in normalized cxcywh, so final values stay in [0,1] after clamp)
            box_noise = (torch.rand_like(seg_norm_cxcywh) - 0.5) * 2.0  # [-1, 1]
            noisy = seg_norm_cxcywh.clone()
            noisy[:, :2] = seg_norm_cxcywh[:, :2] + box_noise[:, :2] * t_sam[b] * seg_norm_cxcywh[:, 2:]
            noisy[:, 2:] = seg_norm_cxcywh[:, 2:] * (1.0 + box_noise[:, 2:] * t_sam[b])

            noisy[:, :2] = noisy[:, :2].clamp(0.0, 1.0)
            noisy[:, 2:] = noisy[:, 2:].clamp(min=1e-4, max=1.0)
            seg_noisy_cxcywh = noisy

            seg_noisy_xyxy_norm = box_cxcywh_to_xyxy(seg_noisy_cxcywh).clamp(0.0, 1.0)  # normalized xyxy
            k = min(int(seg_noisy_xyxy_norm.shape[0]), sam_cap)
            if k > 0:
                sam_prior_boxes[b, :k] = seg_noisy_xyxy_norm[:k] * wh[None, :]  # absolute xyxy
            if k < sam_cap:
                # Fill remaining slots with strong DN-style perturbation (t_sam=1),
                # instead of keeping original x_boxes unchanged.
                base_xyxy = (x_boxes[b, k:sam_cap] / wh[None, :]).clamp(0.0, 1.0)
                base_cxcywh = box_xyxy_to_cxcywh(base_xyxy)
                fill_noise = (torch.rand_like(base_cxcywh) - 0.5) * 2.0  # [-1, 1]
                fill = base_cxcywh.clone()
                fill[:, :2] = base_cxcywh[:, :2] + fill_noise[:, :2] * base_cxcywh[:, 2:]  # t_sam=1
                fill[:, 2:] = base_cxcywh[:, 2:] * (1.0 + fill_noise[:, 2:])  # t_sam=1
                fill[:, :2] = fill[:, :2].clamp(0.0, 1.0)
                fill[:, 2:] = fill[:, 2:].clamp(min=1e-4, max=1.0)
                fill_xyxy = box_cxcywh_to_xyxy(fill).clamp(0.0, 1.0)
                sam_prior_boxes[b, k:sam_cap] = fill_xyxy * wh[None, :]

        return sam_prior_boxes

    @torch.no_grad()
    def _filter_seg_annotations_by_attr_prob(self, *, clip_vis_features, targets, thr: float = 0.2):
        """
        Compute top-1 attribute probability for each SAM box (derived from seg_annotations) and
        filter out entries whose prob < thr. This mutates `targets` in-place by updating:
          - targets[b]["seg_annotations"]
          - targets[b]["sam_boxes_xyxy"]
          - targets[b]["sam_boxes"]
        """
        try:
            if targets is None or clip_vis_features is None:
                return
            if not isinstance(targets, (list, tuple)) or len(targets) == 0:
                return
            if getattr(self.head, "text_query_assigner", None) is None:
                return
            categories, text_features, _ = self._get_attr_text_features()
            if text_features is None or categories is None:
                return

            maxsam = int(os.getenv("TQ_FILTER_MAXSAM", os.getenv("TQ_VIS_MAXSAM", "2000")))
            for b in range(len(targets)):
                tb = targets[b]
                if not isinstance(tb, dict):
                    continue
                sam_xyxy = tb.get("sam_boxes_xyxy", None)
                if sam_xyxy is None or (not torch.is_tensor(sam_xyxy)) or sam_xyxy.numel() == 0:
                    tb["seg_annotations"] = []
                    continue

                sam_xyxy = sam_xyxy.to(device=text_features.device, dtype=torch.float32)
                if sam_xyxy.size(0) > maxsam:
                    sam_xyxy = sam_xyxy[:maxsam]
                    if "seg_annotations" in tb and isinstance(tb["seg_annotations"], list):
                        tb["seg_annotations"] = tb["seg_annotations"][:maxsam]

                # region_proposals: normalized cxcywh in [0,1]
                whwh = tb.get("image_size_xyxy", None)
                if whwh is None or (not torch.is_tensor(whwh)) or whwh.numel() != 4:
                    continue
                whwh = whwh.to(device=sam_xyxy.device, dtype=sam_xyxy.dtype)
                sam_xyxy_norm = (sam_xyxy / whwh[None, :].clamp_min(1e-6)).clamp(0.0, 1.0)
                region_props = box_xyxy_to_cxcywh(sam_xyxy_norm).clamp(0.0, 1.0).unsqueeze(0)  # [1,N,4]

                # slice visual feats to this batch index
                clip_b = {}
                for k, v in clip_vis_features.items():
                    if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) > b:
                        clip_b[k] = v[b : b + 1]
                    else:
                        clip_b[k] = v

                images_whwh_use = whwh.unsqueeze(0)  # [1,4]
                logits, _ = self.head.text_query_assigner(
                    region_proposals=region_props,
                    raw_visual_feats=clip_b,
                    raw_text_feats=text_features,
                    targets=[tb],
                    backbone=self.backbone.bottom_up.clip_backbone,
                    training=False,
                    is_rn=True,
                    images_whwh=images_whwh_use,
                    use_level_assign=True,
                )

                probs = (logits[0].float() * 100.0).softmax(dim=-1)  # [N,K]
                best_p = probs.max(dim=-1)[0]  # [N]
                keep_mask = best_p >= float(thr)

                # apply keep_mask to sam boxes + seg annotations
                tb["sam_boxes_xyxy"] = sam_xyxy[keep_mask].to(device=tb["sam_boxes_xyxy"].device, dtype=tb["sam_boxes_xyxy"].dtype)
                # normalized cxcywh
                if tb["sam_boxes_xyxy"].numel() > 0:
                    sam_norm = (tb["sam_boxes_xyxy"] / tb["image_size_xyxy"][None, :].clamp_min(1e-6)).clamp(0.0, 1.0)
                    tb["sam_boxes"] = box_xyxy_to_cxcywh(sam_norm).to(device=tb["sam_boxes"].device, dtype=tb["sam_boxes"].dtype)
                else:
                    tb["sam_boxes"] = torch.empty((0, 4), dtype=tb["sam_boxes"].dtype, device=tb["sam_boxes"].device)

                segs = tb.get("seg_annotations", None)
                if isinstance(segs, list) and len(segs) == keep_mask.numel():
                    keep_list = keep_mask.detach().cpu().tolist()
                    tb["seg_annotations"] = [s for s, keep in zip(segs, keep_list) if keep]
        except Exception:
            try:
                out_dir = str(getattr(self.cfg, "OUTPUT_DIR", "output"))
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "filter_seg_errors.txt"), "a", encoding="utf-8") as f:
                    f.write(traceback.format_exc())
                    f.write("\n")
            except Exception:
                pass

    def visualize_sam_filtering(self, sam_boxes_xyxy, gt_boxes_xyxy, keep_mask, 
                               ious, max_ious, max_iops, image_filename, w, h):
        """Visualize filtered and kept SAM boxes"""
        import cv2
        import numpy as np
        import os
        
        # Create output directory
        output_dir = "sam_visualization"
        os.makedirs(output_dir, exist_ok=True)
        
        # Load original image
        image_path = image_filename
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return
            
        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return
            
        # Get original image dimensions
        orig_h, orig_w = image.shape[:2]
        # Resize image to match the processed size
        image = cv2.resize(image, (w, h))
        
        # Check if coordinates need scaling
        sam_x_max = sam_boxes_xyxy[:, 2].max().item()
        sam_y_max = sam_boxes_xyxy[:, 3].max().item()
        gt_x_max = gt_boxes_xyxy[:, 2].max().item()
        gt_y_max = gt_boxes_xyxy[:, 3].max().item()
        
        
        # Create two images: filtered and kept
        filtered_img = image.copy()
        kept_img = image.copy()
        
        # Draw GT boxes in green
        for i, gt_box in enumerate(gt_boxes_xyxy):
            x1, y1, x2, y2 = gt_box.int().tolist()
            # Ensure coordinates are within image bounds
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))
            
            cv2.rectangle(filtered_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(kept_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw SAM boxes
        for i, (sam_box, is_kept) in enumerate(zip(sam_boxes_xyxy, keep_mask)):
            x1, y1, x2, y2 = sam_box.int().tolist()
            iou_val = max_ious[i].item()
            iop_val = max_iops[i].item()
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))
            
            # Color based on IoU value
            if iou_val > 0.5:
                color = (0, 0, 255)  # Red for high IoU
            elif iou_val > 0.1:
                color = (0, 165, 255)  # Orange for medium IoU
            else:
                color = (255, 0, 0)  # Blue for low IoU
            
            thickness = 2 if is_kept else 1
            
            if is_kept:
                # Draw on kept image
                cv2.rectangle(kept_img, (x1, y1), (x2, y2), color, thickness)
                # Add text with IoU/IoP values
                text = f"IoU:{iou_val:.2f} IoP:{iop_val:.2f}"
                cv2.putText(kept_img, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            else:
                # Draw on filtered image
                cv2.rectangle(filtered_img, (x1, y1), (x2, y2), color, thickness)
                # Add text with IoU/IoP values
                text = f"IoU:{iou_val:.2f} IoP:{iop_val:.2f}"
                cv2.putText(filtered_img, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            

        # Add titles
        cv2.putText(filtered_img, "FILTERED SAM Boxes", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(kept_img, "KEPT SAM Boxes", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add legend
        legend_y = h - 100
        cv2.putText(filtered_img, "Green: GT boxes", (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(filtered_img, "Red: High IoU SAM", (10, legend_y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(filtered_img, "Orange: Med IoU SAM", (10, legend_y+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(filtered_img, "Blue: Low IoU SAM", (10, legend_y+75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        cv2.putText(kept_img, "Green: GT boxes", (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(kept_img, "Red: High IoU SAM", (10, legend_y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(kept_img, "Orange: Med IoU SAM", (10, legend_y+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(kept_img, "Blue: Low IoU SAM", (10, legend_y+75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Save images
        base_name = os.path.splitext(os.path.basename(image_filename))[0]
        filtered_path = os.path.join(output_dir, f"{base_name}_filtered.jpg")
        kept_path = os.path.join(output_dir, f"{base_name}_kept.jpg")
        
        cv2.imwrite(filtered_path, filtered_img)
        cv2.imwrite(kept_path, kept_img)
        

    def prepare_targets(self, targets,seg_annotations=None,image_filenames=None,images=None,uk_instances=None):
        new_targets = []
        diffused_boxes = []
        noises = []
        ts = []
        # IoU threshold between SAM and GT boxes; configurable via cfg.MODEL.SAM_GT_FILTER_IOU
        sam_iou_threshold = float(self.cfg.MODEL.get("SAM_GT_FILTER_IOU", 0.5))  ## sam与gt阈值，默认 0.5
        sam_iop_threshold = 0.7
        use_iop=False
        use_giou = True  ## 是否使用GIoU，False则使用普通IoU
        filter_tinybox = True # 是否过滤碎片bbox
        tinybox_min_size = 10  # 最短边像素阈值
        for targets_per_image,seg_annotations_per_image in zip(targets,seg_annotations):
            target = {}
            h, w = targets_per_image.image_size
            # 从已有 tensor 获取正确的 device（多卡训练时很重要）
            device = targets_per_image.gt_classes.device if len(targets_per_image.gt_classes) > 0 else self.device
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=device)
            gt_classes = targets_per_image.gt_classes
            gt_boxes = targets_per_image.gt_boxes.tensor / image_size_xyxy
            gt_boxes = box_xyxy_to_cxcywh(gt_boxes)
            d_boxes, d_noise, d_t = self.prepare_diffusion_concat(gt_boxes)
            diffused_boxes.append(d_boxes)
            noises.append(d_noise)
            ts.append(d_t)
            target["labels"] = gt_classes.to(device)
            target["boxes"] = gt_boxes.to(device)
            target["boxes_xyxy"] = targets_per_image.gt_boxes.tensor.to(device)
            target["image_size_xyxy"] = image_size_xyxy.to(device)
            image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(len(gt_boxes), 1)
            target["image_size_xyxy_tgt"] = image_size_xyxy_tgt.to(device)
            target["area"] = targets_per_image.gt_boxes.area().to(device)
            
            # Process seg_annotations similar to gt_boxes
            if seg_annotations_per_image:
                # 优化：先转换为 numpy 数组，再转换为 tensor，避免从列表逐个转换的性能问题
                # 这样可以避免多卡训练时的性能瓶颈
                sam_boxes_list = [seg["bbox"] for seg in seg_annotations_per_image]
                if sam_boxes_list:
                    sam_boxes_np = np.array(sam_boxes_list, dtype=np.float32)
                    sam_boxes_xyxy = torch.from_numpy(sam_boxes_np).to(device)
                else:
                    sam_boxes_xyxy = torch.empty((0, 4), dtype=torch.float, device=device)
                # Default: keep seg_annotations aligned with original SAM order.
                # This must be defined for all branches below (e.g. when gt_boxes is empty).
                seg_annotations_kept = list(seg_annotations_per_image)
                
                
                # Filter out sam_boxes that have IoU/GIoU > threshold with any gt_box
                if len(gt_boxes) > 0 and len(sam_boxes_xyxy) > 0:
                    # Convert gt_boxes back to xyxy format for IoU calculation
                    # gt_boxes is in CXCYWH format (normalized), convert back to XYXY (absolute coordinates)
                    gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes) * image_size_xyxy
                    
                    
                    # Calculate IoU/GIoU between sam_boxes and gt_boxes
                    if use_giou:
                        # Use GIoU (more comprehensive than regular IoU)
                        ious = generalized_box_iou(sam_boxes_xyxy, gt_boxes_xyxy)
                        iou_type = "GIoU"
                    else:
                        # Use regular IoU
                        ious, _ = box_iou(sam_boxes_xyxy, gt_boxes_xyxy)
                        iou_type = "IoU"
                    
                    # Get maximum IoU/GIoU for each sam_box with any gt_box
                    max_ious, _ = torch.max(ious, dim=1)
                    
                    # Calculate IoP (Intersection over Proposal) between sam_boxes and gt_boxes
                    iops = box_iop(sam_boxes_xyxy, gt_boxes_xyxy)  # [num_sam_boxes, num_gt_boxes]
                    max_iops, _ = torch.max(iops, dim=1)  # [num_sam_boxes]
                    
                    # Keep sam_boxes that satisfy both conditions:
                    # 1. IoU/GIoU <= threshold (筛除sam中与gt有重叠的标签)
                    # 2. IoP < 0.5 (保留IoP小于0.5的SAM框)
                    iou_mask = max_ious <= sam_iou_threshold
                    if filter_tinybox:
                        widths = sam_boxes_xyxy[:, 2] - sam_boxes_xyxy[:, 0]
                        heights = sam_boxes_xyxy[:, 3] - sam_boxes_xyxy[:, 1]
                        size_mask = torch.min(widths, heights) > tinybox_min_size
                    else:
                        size_mask = torch.ones_like(iou_mask, dtype=torch.bool, device=device)

                    # First-stage filter: remove boxes overlapping GT too much, or too small
                    keep_mask = iou_mask & size_mask

                    # Second-stage filter: remove highly-overlapping SAM boxes w.r.t. each other,
                    # keeping only the larger-area box when IoP exceeds the threshold.
                    # This is similar to NMS, but using IoP as the overlap measure.
                    if keep_mask.any() and use_iop:
                        # Work only on boxes that passed the first-stage filter
                        kept_indices = torch.nonzero(keep_mask, as_tuple=False)  # [K, 1] or [K]
                        # 安全处理squeeze：确保至少是1维tensor
                        if kept_indices.dim() > 1:
                            kept_indices = kept_indices.squeeze(1)  # [K]
                        # 如果只有一个元素，确保是1维tensor
                        if kept_indices.dim() == 0:
                            kept_indices = kept_indices.unsqueeze(0)  # [1]
                        
                        # 如果只有一个box，跳过IoP过滤（不需要去重）
                        if len(kept_indices) <= 1:
                            # 保持原样，不需要进一步过滤
                            pass
                        else:
                            boxes_kept = sam_boxes_xyxy[kept_indices]  # [K, 4]

                            # Sort by area from large to small
                            widths_k = boxes_kept[:, 2] - boxes_kept[:, 0]
                            heights_k = boxes_kept[:, 3] - boxes_kept[:, 1]
                            areas_k = widths_k * heights_k  # [K]
                            sort_idx = torch.argsort(areas_k, descending=True)  # indices into [0..K-1]

                            # Compute IoP between all pairs of kept boxes
                            iop_matrix = box_iop(boxes_kept, boxes_kept)  # [K, K]

                            # Boolean mask of which of the K boxes to keep after self IoP filtering
                            keep_flags = torch.ones(len(kept_indices), dtype=torch.bool, device=device)

                            for idx in sort_idx:
                                # If this box has already been suppressed, skip it
                                if not keep_flags[idx]:
                                    continue

                                # For all other boxes j, check IoP(j, idx) > sam_iop_threshold.
                                # box_iop(boxes1, boxes2) returns IoP = (boxes1 ∩ boxes2) / area(boxes1),
                                # so row j, column idx is IoP of box j w.r.t. the (usually larger) box idx.
                                overlap_mask = iop_matrix[:, idx] > sam_iop_threshold  # [K]
                                overlap_mask[idx] = False  # ignore self

                                # Suppress boxes that are heavily covered by the current larger box
                                keep_flags[overlap_mask] = False

                            # Map keep_flags back to the original keep_mask indices
                            refined_keep_mask = torch.zeros_like(keep_mask)
                            refined_keep_mask[kept_indices[keep_flags]] = True
                            keep_mask = refined_keep_mask
                    
                    # Visualize filtered and kept SAM boxes (only for first few images)
                    # if image_filenames is not None and len(image_filenames) > 0:
                    #     if not hasattr(self, 'viz_count'):
                    #         self.viz_count = 0
                    #     if self.viz_count < 5:
                    #         self.visualize_sam_filtering(
                    #             sam_boxes_xyxy, gt_boxes_xyxy, keep_mask, 
                    #             ious, max_ious, max_iops,
                    #             image_filenames[0] if len(image_filenames) > 0 else "unknown",
                    #             w, h
                    #         )
                    #         self.viz_count += 1
                    
                    # Keep seg_annotations aligned with sam_boxes order
                    try:
                        keep_list = keep_mask.detach().cpu().tolist()
                        seg_annotations_kept = [
                            seg for seg, keep in zip(seg_annotations_per_image, keep_list) if keep
                        ]
                    except Exception:
                        seg_annotations_kept = list(seg_annotations_per_image)

                    sam_boxes_xyxy = sam_boxes_xyxy[keep_mask]
                
                if len(sam_boxes_xyxy) > 0:
                    sam_boxes = sam_boxes_xyxy / image_size_xyxy
                    sam_boxes = box_xyxy_to_cxcywh(sam_boxes)
                    target["sam_boxes"] = sam_boxes.to(device)
                    target["sam_boxes_xyxy"] = sam_boxes_xyxy.to(device)
                    target["seg_annotations"] = seg_annotations_kept
                else:
                    # Create empty tensors if no sam_boxes remain after filtering
                    target["sam_boxes"] = torch.empty((0, 4), dtype=torch.float, device=device)
                    target["sam_boxes_xyxy"] = torch.empty((0, 4), dtype=torch.float, device=device)
                    target["seg_annotations"] = []
            else:
                # Create empty tensors if no seg_annotations
                target["sam_boxes"] = torch.empty((0, 4), dtype=torch.float, device=device)
                target["sam_boxes_xyxy"] = torch.empty((0, 4), dtype=torch.float, device=device)
                target["seg_annotations"] = []
            
            new_targets.append(target)
        uk_targets = []
        if uk_instances is not None:
            for uk_per_image in uk_instances:
                uk_target = {}
                h, w = uk_per_image.image_size
                # 从已有 tensor 获取正确的 device（多卡训练时很重要）
                uk_device = uk_per_image.gt_classes.device if len(uk_per_image.gt_classes) > 0 else self.device
                image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=uk_device)
                uk_classes = uk_per_image.gt_classes
                uk_boxes = uk_per_image.gt_boxes.tensor / image_size_xyxy
                uk_boxes = box_xyxy_to_cxcywh(uk_boxes)
                d_boxes, d_noise, d_t = self.prepare_diffusion_concat(uk_boxes)
                uk_target["labels"] = uk_classes.to(uk_device)
                uk_target["boxes"] = uk_boxes.to(uk_device)
                uk_target["boxes_xyxy"] = uk_per_image.gt_boxes.tensor.to(uk_device)
                uk_target["image_size_xyxy"] = image_size_xyxy.to(uk_device)
                image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(len(uk_boxes), 1)
                uk_target["image_size_xyxy_tgt"] = image_size_xyxy_tgt.to(uk_device)
                uk_target["area"] = uk_per_image.gt_boxes.area().to(uk_device)
                uk_targets.append(uk_target)
        return new_targets, torch.stack(diffused_boxes), torch.stack(noises), torch.stack(ts),uk_targets
    def inference(self, box_cls, box_objectness, box_pred, image_sizes):
        """
        Arguments:
            box_cls (Tensor): tensor of shape (batch_size, num_proposals, K).
                The tensor predicts the classification probability for each proposal.
            box_objectness (Tensor): tensors of shape (batch_size, num_proposals, 1).
                The tensor predicts the objectness for each proposal.
            box_pred (Tensor): tensors of shape (batch_size, num_proposals, 4).
                The tensor predicts 4-vector (x,y,w,h) box
                regression values for every proposal
            image_sizes (List[torch.Size]): the input image sizes

        Returns:
            results (List[Instances]): a list of #images elements.
        """
        assert len(box_cls) == len(image_sizes)
        results = []

        if self.sampling_method == 'Random':
            multiple_sample = 1
        else:
            multiple_sample = self.multiple_sample

        if self.disentangled == 0:
            scores = torch.sigmoid(box_cls)
        else:
            scores = torch.softmax(box_cls, dim=-1) * box_objectness
        labels = torch.arange(self.num_classes, device=self.device). \
            unsqueeze(0).repeat(self.num_proposals * multiple_sample, 1).flatten(0, 1)

        for i, (scores_per_image, box_pred_per_image, image_size) in enumerate(zip(
                scores, box_pred, image_sizes
        )):
            scores_per_image, topk_indices = scores_per_image.flatten(0, 1).topk(
                self.num_proposals * multiple_sample, sorted=False)
            labels_per_image = labels[topk_indices]
            box_pred_per_image = box_pred_per_image.view(-1, 1, 4).repeat(1, self.num_classes, 1).view(-1, 4)
            box_pred_per_image = box_pred_per_image[topk_indices]

            if self.use_nms:
                keep = batched_nms(box_pred_per_image, scores_per_image, labels_per_image, 0.6)
                box_pred_per_image = box_pred_per_image[keep]
                scores_per_image = scores_per_image[keep]
                labels_per_image = labels_per_image[keep]

            # rescale scores to accommodate score threshold
            if self.disentangled == 2:
                scores_per_image[labels_per_image != self.num_classes-1] *= 0.75
                scores_per_image[labels_per_image == self.num_classes-1] *= 2

            result = Instances(image_size)
            result.pred_boxes = Boxes(box_pred_per_image)
            result.scores = scores_per_image
            result.pred_classes = labels_per_image
            results.append(result)

        return results
    def old_inference(self, box_cls, box_objectness, box_pred, image_sizes, use_clip=False, images_tensor=None):
        """
        Arguments:
            box_cls (Tensor): tensor of shape (batch_size, num_proposals, K).
                The tensor predicts the classification probability for each proposal.
            box_objectness (Tensor): tensors of shape (batch_size, num_proposals, 1).
                The tensor predicts the objectness for each proposal.
            box_pred (Tensor): tensors of shape (batch_size, num_proposals, 4).
                The tensor predicts 4-vector (x,y,w,h) box
                regression values for every proposal
            image_sizes (List[torch.Size]): the input image sizes

        Returns:
            results (List[Instances]): a list of #images elements.
        """
        assert len(box_cls) == len(image_sizes)
        results = []

        if self.sampling_method == 'Random':
            multiple_sample = 1
        else:
            multiple_sample = self.multiple_sample



        if self.disentangled == 0:
            scores = torch.sigmoid(box_cls)
        else:
            scores = torch.softmax(box_cls, dim=-1) * box_objectness

        labels = torch.arange(self.num_classes, device=self.device). \
            unsqueeze(0).repeat(self.num_proposals * multiple_sample, 1).flatten(0, 1)

        for i, (scores_per_image, box_pred_per_image, image_size) in enumerate(zip(
                scores, box_pred, image_sizes
        )):
            scores_per_image, topk_indices = scores_per_image.flatten(0, 1).topk(
                self.num_proposals * multiple_sample, sorted=False)
            labels_per_image = labels[topk_indices]
            box_pred_per_image = box_pred_per_image.view(-1, 1, 4).repeat(1, self.num_classes, 1).view(-1, 4)
            box_pred_per_image = box_pred_per_image[topk_indices]

            if self.use_nms:
                keep = batched_nms(box_pred_per_image, scores_per_image, labels_per_image, 0.6)
                box_pred_per_image = box_pred_per_image[keep]
                scores_per_image = scores_per_image[keep]
                labels_per_image = labels_per_image[keep]

            # rescale scores to accommodate score threshold
            if self.disentangled == 2:
                scores_per_image[labels_per_image != self.num_classes-1] *= 0.75
                scores_per_image[labels_per_image == self.num_classes-1] *= 2

            result = Instances(image_size)
            result.pred_boxes = Boxes(box_pred_per_image)
            result.scores = scores_per_image
            result.pred_classes = labels_per_image
            results.append(result)

        return results
    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        images = [self.normalizer(x["image"].to(self.device)) for x in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)

        images_whwh = list()
        image_filenames = list()
        for bi in batched_inputs:
            h, w = bi["image"].shape[-2:]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device))
            # Extract filename from batched_inputs
            image_filenames.append(bi.get("file_name", "unknown"))
        images_whwh = torch.stack(images_whwh)

        return images, images_whwh, image_filenames
    
    def load_state_dict(self, state_dict, strict=True):
        """
        重写 load_state_dict 方法，确保在加载权重时正确处理 old_model。
        如果 checkpoint 中有 old_model 的权重，但当前 old_model 为 None，则先创建 old_model。
        """
        # 检查 checkpoint 中是否有 old_model 的权重
        has_old_model = any(key.startswith('old_model.') for key in state_dict.keys())
        
        # 如果 checkpoint 中有 old_model 的权重，检查这些权重是否包含 nan/inf
        if has_old_model:
            old_model_keys = [k for k in state_dict.keys() if k.startswith('old_model.')]
            for key in old_model_keys:
                val = state_dict[key]
                if isinstance(val, torch.Tensor):
                    if torch.isnan(val).any() or torch.isinf(val).any():
                        print(f"[WARNING] Checkpoint contains nan/inf in {key}!")
                        print(f"  nan count: {torch.isnan(val).sum().item()}, inf count: {torch.isinf(val).sum().item()}")
        
        # 如果 checkpoint 中有 old_model 的权重，但当前 old_model 为 None，则先创建 old_model
        if has_old_model and self.old_model is None:
            # 检查 old_created 是否为 True（从 state_dict 中获取）
            if 'old_created' in state_dict and state_dict['old_created'].item():
                # 创建 old_model
                self.old_model = copy.deepcopy(self)
                # 显式注册为子模块
                self.add_module('old_model', self.old_model)
                # 冻结旧模型参数
                for p in self.old_model.parameters():
                    p.requires_grad_(False)
                self.old_model.eval()
        
        # 调用父类的 load_state_dict
        result = super().load_state_dict(state_dict, strict=strict)
        
        # 加载时强制将 old_created 重置为 False
        self.old_created.fill_(False)
        
        # 加载后检查 old_model 的权重是否包含 nan/inf
        if self.old_model is not None:
            for name, param in self.old_model.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    print(f"[ERROR] After loading, old_model.{name} contains nan/inf!")
                    print(f"  nan count: {torch.isnan(param).sum().item()}, inf count: {torch.isinf(param).sum().item()}")
        
        return result
