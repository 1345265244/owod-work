import torch
import torch.nn.functional as F
from torch import nn
from fvcore.nn import sigmoid_focal_loss_jit
import torchvision.ops as ops
from .util import box_ops
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, generalized_box_iou
import copy
import numpy as np
import cv2
import os
class SetCriterionDynamicK(nn.Module):
    """ This class computes the training loss.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, cfg, num_classes, matcher, weight_dict, eos_coef, losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.start_count = 0
        self.start_iter = cfg.MODEL.CHANGE_START

        self.focal_loss_alpha = cfg.MODEL.ALPHA
        self.focal_loss_gamma = cfg.MODEL.GAMMA
        self.disentangled = cfg.MODEL.DISENTANGLED
        self.obj_thresh = cfg.MODEL.OBJ_THRESH

    def loss_labels(self, outputs, targets, indices):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        use_local_targets = True  # 使用IoU作为soft target的版本
        assert 'pred_logits' in outputs

        if self.disentangled == 0:
            src_logits = outputs['pred_logits']
        else:
            assert 'pred_objectness' in outputs
            src_prob = torch.softmax(outputs['pred_logits'], dim=-1) * outputs['pred_objectness']
            src_logits = torch.log(src_prob / (1 - src_prob))
        batch_size = len(targets)



        # if self.cfg.TEST.MASK == 2:
        #     seen_logits = list(range(0, self.cfg.TEST.PREV_INTRODUCED_CLS))
        #     masked_logit = src_logits.clone()
        #     masked_logit[..., seen_logits] = -10e10
        #     src_logits = masked_logit

        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        src_logits_list = []
        target_classes_o_list = []
        for batch_idx in range(batch_size):
            valid_query = indices[batch_idx][0]
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            bz_src_logits = src_logits[batch_idx]
            target_classes_o = targets[batch_idx]["labels"]
            target_classes[batch_idx, valid_query] = target_classes_o[gt_multi_idx]

            src_logits_list.append(bz_src_logits[valid_query])
            target_classes_o_list.append(target_classes_o[gt_multi_idx])

        num_boxes = torch.cat(target_classes_o_list).shape[0] if len(target_classes_o_list) != 0 else 1

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], self.num_classes + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout,
                                            device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]

        # 如果使用 IoU 作为 soft target，修改 target_classes_onehot
        if use_local_targets:
            assert 'pred_boxes' in outputs
            # 兼容 indices 中第一个元素为 bool mask 的情况
            batch_idx_list = []
            src_idx_list = []
            for b, (src_sel, _) in enumerate(indices):
                if src_sel.dtype == torch.bool:
                    sel = src_sel.nonzero(as_tuple=False).squeeze(1)
                else:
                    sel = src_sel
                if sel.numel() == 0:
                    continue
                batch_idx_list.append(torch.full_like(sel, b))
                src_idx_list.append(sel)
            if len(src_idx_list) == 0:
                use_local_targets = False  # 无匹配，退回硬标签
            else:
                batch_idx = torch.cat(batch_idx_list)
                src_idx = torch.cat(src_idx_list)
                idx = (batch_idx, src_idx)
                
                # 计算匹配的预测框与GT框的IoU
                # src_boxes: 绝对坐标 (x1, y1, x2, y2)
                # target_boxes_xyxy: 绝对坐标 (x1, y1, x2, y2)
                src_boxes = outputs['pred_boxes'][idx]  # [num_matched, 4] 绝对坐标 (x1, y1, x2, y2)
                
                # 收集匹配的GT boxes，确保索引类型正确
                target_boxes_xyxy_list = []
                for b, (_, gt_idx) in enumerate(indices):
                    if gt_idx.numel() > 0:
                        gt_idx_long = gt_idx.long() if gt_idx.dtype != torch.long else gt_idx
                        target_boxes_xyxy_list.append(targets[b]['boxes_xyxy'][gt_idx_long])

                if len(target_boxes_xyxy_list) > 0:
                    target_boxes_xyxy = torch.cat(target_boxes_xyxy_list, dim=0)  # [num_matched, 4] 绝对坐标 (x1, y1, x2, y2)
                    ious = torch.diag(ops.box_iou(src_boxes, target_boxes_xyxy)).detach()
                    # Use configurable exponent for known-object IoU, default 1.0.
                    #点3：使用iou进一步强化 定位-目标性关联
                    ious_t = float(self.cfg.MODEL.get("LOSS_KNOWN_IOUS", 1.0))
                    print("ious_t:",ious_t)
                    ious = ious.pow(ious_t).detach()  # 应用指数变换，使用配置中的 loss_known_ious
                    #
                    # 将IoU值作为soft target，而不是硬标签1.0
                    for b_idx, s_idx, iou_val in zip(batch_idx, src_idx, ious):
                        cls_idx = target_classes[b_idx, s_idx].item()
                        if cls_idx < self.num_classes:  # 确保是有效类别
                            target_classes_onehot[b_idx, s_idx, cls_idx] = iou_val.to(target_classes_onehot.dtype)
                else:
                    use_local_targets = False  # 无匹配，退回硬标签

        src_logits = src_logits.flatten(0, 1)
        target_classes_onehot = target_classes_onehot.flatten(0, 1)
        cls_loss = sigmoid_focal_loss_jit(src_logits, target_classes_onehot, alpha=self.focal_loss_alpha,
                                              gamma=self.focal_loss_gamma, reduction="none")

        losses = {'loss_ce': torch.sum(cls_loss) / num_boxes}
        # iou_loss = self.loss_iou(outputs, targets, indices)
        # losses['loss_iou'] = iou_loss
        return losses

    def loss_nc_labels(self, outputs, targets, indices):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        if self.disentangled == 0:
            src_logits = outputs['pred_logits']
        else:
            assert 'pred_objectness' in outputs
            src_prob = torch.softmax(outputs['pred_logits'], dim=-1) * outputs['pred_objectness']
            src_logits = torch.log(src_prob / (1 - src_prob))
        batch_size = len(targets)

        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        # Per-query reweight map for NC branch (default weight = 1.0).
        # We only fill matched unknown queries using targets[*]["attr_soft_sim"].
        query_weights = torch.ones(src_logits.shape[:2], dtype=src_logits.dtype, device=src_logits.device)
        src_logits_list = []
        target_classes_o_list = []
        use_sim_nc = bool(getattr(self.cfg.MODEL, "USE_SIM_FOR_NC_LABEL", False))
        if not use_sim_nc:
            print("loss_nc_labels ablation: USE_SIM_FOR_NC_LABEL=False (no sim reweight)")
        for batch_idx in range(batch_size):
            valid_query = indices[batch_idx][0]
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            bz_src_logits = src_logits[batch_idx]
            target_classes_o = targets[batch_idx]["labels"]
            target_classes[batch_idx, valid_query] = target_classes_o[gt_multi_idx]

            src_logits_list.append(bz_src_logits[valid_query])
            target_classes_o_list.append(target_classes_o[gt_multi_idx])

            # Optional weighting on matched unknown queries:
            # Prefer w = 1 + (1 - ow_gt_iou) * max_prob when stored on targets; else w = 1 with attr_soft_sim path.
            if isinstance(targets[batch_idx], dict) and use_sim_nc:
                try:
                    gt_idx_long = gt_multi_idx.long() if gt_multi_idx.dtype != torch.long else gt_multi_idx
                    ow_all = targets[batch_idx].get("ow_gt_iou", None)
                    mp_all = targets[batch_idx].get("max_prob", None)
                    use_ow_mp = (
                        ow_all is not None
                        and mp_all is not None
                        and torch.is_tensor(ow_all)
                        and torch.is_tensor(mp_all)
                        and ow_all.numel() > 0
                        and mp_all.numel() > 0
                    )
                    w_sel = None

                    #点4：使用clip-roi的先验来指导未知类的发现
                    if use_ow_mp:
                        ow_sel = ow_all[gt_idx_long].to(
                            device=src_logits.device, dtype=src_logits.dtype
                        )
                        ow_sel = ow_sel.detach().clamp(0.0, 1.0)
                        mp_sel = mp_all[gt_idx_long].to(
                            device=src_logits.device, dtype=src_logits.dtype
                        )
                        mp_sel = mp_sel.detach().clamp(0.0, 1.0)
                        # Blend max_prob with attr similarity: (mp_sel + sim_sel) / 2
                        sim_all = targets[batch_idx].get("attr_soft_sim", None)
                        if torch.is_tensor(sim_all) and sim_all.numel() > 0:
                            sim_sel = sim_all[gt_idx_long].to(
                                device=src_logits.device, dtype=src_logits.dtype
                            )
                            sim_sel = sim_sel.detach().clamp(0.0, 1.0)
                        else:
                            sim_sel = mp_sel
                        prob_blend = 0.5 * (mp_sel + sim_sel)
                        w_sel = 1.0 + (1.0 - ow_sel) * prob_blend
                    #
                        print("loss_nc_labels ablation: USE_SIM_FOR_NC_LABEL=True, ow_iou+prob_blend weights")
                    elif "attr_soft_sim" in targets[batch_idx]:
                        sim_all = targets[batch_idx]["attr_soft_sim"]
                        if torch.is_tensor(sim_all) and sim_all.numel() > 0:
                            sim_sel = sim_all[gt_idx_long].to(
                                device=src_logits.device, dtype=src_logits.dtype
                            )
                            sim_sel = sim_sel.detach().clamp(0.0, 1.0)
                            w_sel = torch.ones_like(sim_sel)
                            print("loss_nc_labels ablation: USE_SIM_FOR_NC_LABEL=True, attr_soft_sim only (w=1)")
                        else:
                            continue
                    else:
                        continue
                    if w_sel is None:
                        continue
                    if valid_query.dtype == torch.bool:
                        q_idx = valid_query.nonzero(as_tuple=False).squeeze(1)
                    else:
                        q_idx = valid_query.long()
                    if q_idx.numel() == w_sel.numel():
                        query_weights[batch_idx, q_idx] = w_sel
                except Exception:
                    pass

        num_boxes = torch.cat(target_classes_o_list).shape[0] if len(target_classes_o_list) != 0 else 1

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], self.num_classes + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout,
                                            device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]

        src_logits = src_logits.flatten(0, 1)
        target_classes_onehot = target_classes_onehot.flatten(0, 1)
        cls_loss = sigmoid_focal_loss_jit(src_logits, target_classes_onehot, alpha=self.focal_loss_alpha,
                                          gamma=self.focal_loss_gamma, reduction="none")
        # Apply per-query weights to all class channels of that query row.
        cls_loss = cls_loss * query_weights.flatten(0, 1).unsqueeze(-1)

        losses = {'loss_nc_ce': torch.sum(cls_loss) / num_boxes}

        return losses

    def loss_boxes(self, outputs, targets, indices):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        # idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes']

        batch_size = len(targets)
        pred_box_list = []
        pred_norm_box_list = []
        tgt_box_list = []
        tgt_box_xyxy_list = []
        for batch_idx in range(batch_size):
            valid_query = indices[batch_idx][0]
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            bz_image_whwh = targets[batch_idx]['image_size_xyxy']
            bz_src_boxes = src_boxes[batch_idx]
            bz_target_boxes = targets[batch_idx]["boxes"]  # normalized (cx, cy, w, h)
            bz_target_boxes_xyxy = targets[batch_idx]["boxes_xyxy"]  # absolute (x1, y1, x2, y2)
            pred_box_list.append(bz_src_boxes[valid_query])
            pred_norm_box_list.append(bz_src_boxes[valid_query] / bz_image_whwh)  # normalize (x1, y1, x2, y2)
            tgt_box_list.append(bz_target_boxes[gt_multi_idx])
            tgt_box_xyxy_list.append(bz_target_boxes_xyxy[gt_multi_idx])

        if len(pred_box_list) != 0:
            src_boxes = torch.cat(pred_box_list)
            src_boxes_norm = torch.cat(pred_norm_box_list)  # normalized (x1, y1, x2, y2)
            target_boxes = torch.cat(tgt_box_list)
            target_boxes_abs_xyxy = torch.cat(tgt_box_xyxy_list)
            num_boxes = src_boxes.shape[0]

            losses = {}
            # require normalized (x1, y1, x2, y2)
            loss_bbox = F.l1_loss(src_boxes_norm, box_cxcywh_to_xyxy(target_boxes), reduction='none')
            losses['loss_bbox'] = loss_bbox.sum() / num_boxes

            # loss_giou = giou_loss(box_ops.box_cxcywh_to_xyxy(src_boxes), box_ops.box_cxcywh_to_xyxy(target_boxes))
            loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(src_boxes, target_boxes_abs_xyxy))
            losses['loss_giou'] = loss_giou.sum() / num_boxes
        else:
            losses = {'loss_bbox': outputs['pred_boxes'].sum() * 0,
                      'loss_giou': outputs['pred_boxes'].sum() * 0}

        return losses
    def loss_iou(self, outputs, targets, indices):
        """
        计算匹配预测框的objectness与其对应匹配GT的GIoU之间的正相关性
        目标是让高objectness的匹配预测框有更高的GIoU，低objectness的有更低的GIoU
        """
        assert 'pred_boxes' in outputs
        assert 'pred_objectness' in outputs
        
        src_boxes = outputs['pred_boxes']
        batch_size = len(targets)
        matched_giou_list = []
        matched_obj_list = []
        
        # 对每个batch单独处理
        for batch_idx in range(batch_size):
            valid_query = indices[batch_idx][0]  # 匹配的query索引（bool mask）
            gt_multi_idx = indices[batch_idx][1]  # 对应的GT索引
            
            if len(gt_multi_idx) == 0:
                # 如果该batch没有匹配，跳过
                continue
            
            bz_src_boxes = src_boxes[batch_idx]  # 绝对坐标 (x1, y1, x2, y2)
            bz_target_boxes_xyxy = targets[batch_idx]["boxes_xyxy"]  # 绝对坐标 (x1, y1, x2, y2)
            bz_obj_score = outputs['pred_objectness'][batch_idx]  # [num_preds]
            
            # 获取匹配的预测框和对应的GT框（valid_query是bool mask，可直接索引）
            matched_pred_boxes = bz_src_boxes[valid_query]  # [num_matched, 4]
            matched_gt_boxes = bz_target_boxes_xyxy[gt_multi_idx]  # [num_matched, 4]
            matched_obj = bz_obj_score[valid_query]  # [num_matched]
            
            # 计算匹配预测框与对应GT的GIoU（对角线元素）
            # 注意：这里计算的是匹配对的GIoU，不是最大IoU
            matched_giou = torch.diag(box_ops.generalized_box_iou(matched_pred_boxes, matched_gt_boxes))
            
            matched_giou_list.append(matched_giou)
            matched_obj_list.append(matched_obj)
        
        if len(matched_giou_list) == 0:
            # 如果没有匹配的预测框，返回0（不影响训练）
            # 需要requires_grad=True以保持梯度流
            return torch.tensor(0.0, dtype=torch.float32, device=src_boxes.device, requires_grad=True)
        
        # 合并所有batch的结果
        matched_giou_values = torch.cat(matched_giou_list)  # [total_matched]
        matched_obj_values = torch.cat(matched_obj_list)  # [total_matched]
        
        # 确保objectness是一维的
        if matched_obj_values.dim() > 1:
            matched_obj_values = matched_obj_values.squeeze(-1)
        
        # 直接计算每个匹配对的MSE（不归一化）
        # 每个匹配对一个MSE值：mse = (giou - objectness)^2
        mse_per_sample = (matched_giou_values - matched_obj_values) ** 2  # [total_matched]
        
        # 返回所有样本MSE损失的平均值
        mean_mse_loss = mse_per_sample.mean()
        
        return mean_mse_loss
        
    def loss_decorr(self, outputs, targets, indices):
        assert self.disentangled != 0
        cls_scores = outputs['pred_logits'].softmax(-1).flatten(0, 1).detach()
        obj_score = outputs['pred_objectness'].reshape(-1)
        mode=1
        if mode==1:
            cls_mean, obj_mean = cls_scores.mean(dim=0), obj_score.mean()
            cov = ((cls_scores - cls_mean) * (obj_score - obj_mean)[:, np.newaxis]).sum(dim=0)
            var = ((cls_scores - cls_mean) ** 2).sum(dim=0) * ((obj_score - obj_mean) ** 2).sum()
            loss_decorr = (cov ** 2 / var).mean()
        else:
            def spearman_correlation(x, y):
                # Rank the values (handle ties by using average rank)
                x_ranks = torch.argsort(torch.argsort(x, dim=0), dim=0).float()
                y_ranks = torch.argsort(torch.argsort(y, dim=0), dim=0).float()
                
                # Calculate Pearson correlation of ranks
                x_ranks_mean = x_ranks.mean()
                y_ranks_mean = y_ranks.mean()
                
                numerator = ((x_ranks - x_ranks_mean) * (y_ranks - y_ranks_mean)).sum()
                denominator = torch.sqrt(((x_ranks - x_ranks_mean) ** 2).sum() * ((y_ranks - y_ranks_mean) ** 2).sum())
                
                # Avoid division by zero
                correlation = numerator / (denominator + 1e-8)
                return correlation
            
            # Calculate Spearman correlation for each class (same as original cov calculation)
            spearman_corrs = []
            for i in range(cls_scores.shape[1]):  # For each class
                cls_i_scores = cls_scores[:, i]  # Shape: (num_queries,)
                spearman_corr_i = spearman_correlation(cls_i_scores, obj_score)
                spearman_corrs.append(spearman_corr_i ** 2)  # Square the correlation
            
            # Average over all classes (same as original loss_decorr)
            loss_decorr = torch.stack(spearman_corrs).mean()

        return {'loss_decorr': loss_decorr}

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, skip_regression_for_prev=False):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
            'nc_labels': self.loss_nc_labels,
            'decorr': self.loss_decorr,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        if loss == 'boxes' and skip_regression_for_prev:
            return loss_map[loss](outputs, targets, indices)
        return loss_map[loss](outputs, targets, indices)

    def _split_old_targets(self, targets):
        """按 box 级别将 targets 拆分为 gt_targets / old_targets，保持与原 targets 相同的 batch 结构。

        对于每一张图像 i：
          - gt_targets[i] 仅保留 labels >= prev_introduced_cls 的框
          - old_targets[i] 仅保留 labels <  prev_introduced_cls 的框
        其他与 boxes/labels 无关的元信息字段在两边都会保留一份。
        """
        gt_targets = []
        old_targets = []
        prev_introduced_cls = self.cfg.TEST.PREV_INTRODUCED_CLS

        for target in targets:
            # 如果没有 labels，原样放入 gt_targets，对应的 old_targets 为空结构
            if 'labels' not in target or target['labels'].numel() == 0:
                gt_targets.append(target)
                old_targets.append({})
                continue

            labels = target['labels']
            old_mask = labels < prev_introduced_cls
            gt_mask = ~old_mask

            gt_target = {}
            old_target = {}

            # 仅对"按 box 对齐"的字段做掩码，其余字段保持与原 targets 完全一致
            # 注意：image_size_xyxy_tgt 是按 GT 逐框存储的，也需要随 gt_mask / old_mask 一起切分
            box_level_keys = {"labels", "boxes", "boxes_xyxy", "area", "iscrowd", "image_size_xyxy_tgt"}

            for k, v in target.items():
                if k in box_level_keys and isinstance(v, torch.Tensor):
                    # 检查长度是否匹配
                    if v.shape[0] == labels.shape[0]:
                        # 这些字段按 box 维度拆分
                        gt_target[k] = v[gt_mask]
                        old_target[k] = v[old_mask]
                    elif v.numel() == 0:
                        # 如果字段为空，创建对应的空tensor
                        gt_target[k] = v.clone() if hasattr(v, 'clone') else v
                        old_target[k] = v.clone() if hasattr(v, 'clone') else v
                    else:
                        # 长度不匹配且非空，可能是bug，但为了安全起见，整块拷贝
                        # 这种情况不应该发生，但保留以处理异常情况
                        gt_target[k] = v
                        old_target[k] = v
                else:
                    # 其它元信息（如 image_size_xyxy, sam_boxes_xyxy 等）整块拷贝
                    gt_target[k] = v
                    old_target[k] = v

            gt_targets.append(gt_target)
            old_targets.append(old_target)

        return gt_targets, old_targets

    def forward(
        self,
        outputs,
        targets,
        images,
        cl: bool = False,
        uk_targets=None,
        # Optional inputs for attribute-similarity filtering on ow_indices.
        clip_vis_features=None,
        text_features=None,
        text_query_assigner=None,
        clip_backbone=None,
        tq_thr: float = 0.15,
        tq_categories=None,
        tq_category_ids=None,
    ):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        # 使用辅助函数按 box 级别拆分出 gt_targets / old_targets，保持 batch 结构不变
        o2o_versus_ota = False
        if o2o_versus_ota and uk_targets is not None:
            # 将 targets 中的 SAM 部分用 uk_targets 中的 bbox 替换
            # 要求 uk_targets 与 targets 在 batch 维度上一一对应
            if len(uk_targets) == len(targets):
                for batch_idx, (tgt, uk_tgt) in enumerate(zip(targets, uk_targets)):
                    # 用 unknown targets 的 boxes / boxes_xyxy 替换 SAM 框
                    if "boxes" in uk_tgt and "sam_boxes" in tgt:
                        tgt["sam_boxes"] = uk_tgt["boxes"].clone()
                    if "boxes_xyxy" in uk_tgt and "sam_boxes_xyxy" in tgt:
                        tgt["sam_boxes_xyxy"] = uk_tgt["boxes_xyxy"].clone()

        if cl:
            gt_targets, old_targets = self._split_old_targets(targets)

        else:
            gt_targets = targets
            old_targets = None
        # 使用 gt_targets 进行匹配，确保 batch size 一致
        self.start_count += 1
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices, _, ow_indices, unknown_targets = self.matcher(
            outputs_without_aux,
            targets,
            old_targets=old_targets,
            images=images,
            clip_vis_features=clip_vis_features,
            text_features=text_features,
            text_query_assigner=text_query_assigner,
            clip_backbone=clip_backbone,
            tq_thr=tq_thr,
            tq_categories=tq_categories,
            tq_category_ids=tq_category_ids,
        )

        # Compute all the requested losses
        losses = {}
        skip_regression_for_prev = cl  # 当 cl=True 时，prev 类别只计算分类损失，不计算回归损失
        for loss in self.losses:
            if loss == 'nc_labels':
                if self.start_count > self.start_iter:
                    losses.update(self.get_loss(loss, outputs, unknown_targets, ow_indices))
            else:
                losses.update(self.get_loss(loss, outputs, targets, indices, skip_regression_for_prev=skip_regression_for_prev))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices, _, ow_indices, unknown_targets = self.matcher(
                    aux_outputs,
                    targets,
                    old_targets=old_targets,
                    clip_vis_features=clip_vis_features,
                    text_features=text_features,
                    text_query_assigner=text_query_assigner,
                    clip_backbone=clip_backbone,
                    tq_thr=tq_thr,
                    tq_categories=tq_categories,
                    tq_category_ids=tq_category_ids,
                )
                for loss in self.losses:
                    if loss == 'nc_labels':
                        if self.start_count > self.start_iter:
                            l_dict = self.get_loss(loss, aux_outputs, unknown_targets, ow_indices)
                            l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                            losses.update(l_dict)
                    else:
                        l_dict = self.get_loss(loss, aux_outputs, targets, indices, skip_regression_for_prev=skip_regression_for_prev)
                        l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                        losses.update(l_dict)

        return losses

class HungarianMatcherDynamicK(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network
    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-k (dynamic) matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cfg, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1):
        """Creates the matcher
        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.ota_k = cfg.MODEL.OTA_K
        self.forward_k = int(cfg.MODEL.FORWARD_K)
        self.use_sam_simota = bool(getattr(cfg.MODEL, "USE_SAM_SIMOTA", True))
        self.cfg = cfg
        self.focal_loss_alpha = cfg.MODEL.ALPHA
        self.focal_loss_gamma = cfg.MODEL.GAMMA
        self.disentangled = cfg.MODEL.DISENTANGLED
        self.obj_thresh = cfg.MODEL.OBJ_THRESH
        self.sam_iou_threshold = float(cfg.MODEL.SAM_IOU_THRESHOLD)
        if self.use_sam_simota:
            print(
                "HungarianMatcher ablation: USE_SAM_SIMOTA=True (SAM SimOTA for unknown matching)"
            )
        else:
            print(
                f"HungarianMatcher ablation: USE_SAM_SIMOTA=False (SGROD), "
                f"SAM_IOU_THRESHOLD={self.sam_iou_threshold}, FORWARD_K={self.forward_k}"
            )
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"
        self.iter=0
        self.viz_count = 0  # 可视化计数器
        self.max_viz_count = 10000  # 最多可视化100张图像
        # 保存像素均值和标准差用于反归一化
        # 注意：PIXEL_MEAN 和 PIXEL_STD 是 RGB 格式的 [R, G, B]
        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).view(3, 1, 1)  # [3, 1, 1] RGB格式
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).view(3, 1, 1)  # [3, 1, 1] RGB格式
        self.register_buffer('pixel_mean', pixel_mean)
        self.register_buffer('pixel_std', pixel_std)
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

    @torch.no_grad()
    def _visualize_tq_unknown_preds(
        self,
        *,
        images,
        batch_idx: int,
        boxes_xyxy: torch.Tensor,
        best_idx: torch.Tensor,
        best_p: torch.Tensor,
        vis_categories,
        query_indices: torch.Tensor,
    ) -> None:
        """
        Visualize temperature-controlled text-query predictions for unknown queries.
        Draw predicted boxes on `images` with label: mapped class name + prob.

        Enabled only when env `TQ_VIZ_DIR` is set (non-empty).
        """
        out_dir = os.getenv("TQ_VIZ_DIR", "./viz").strip()
        if not out_dir or images is None:
            return
        try:
            from detectron2.utils import comm

            if not comm.is_main_process():
                return
        except Exception:
            pass
        if self.viz_count >= self.max_viz_count:
            return

        os.makedirs(out_dir, exist_ok=True)
        max_draw = int(os.getenv("TQ_VIZ_MAX_BOX", "50"))

        # Get image tensor and (aug_h, aug_w)
        if hasattr(images, "tensor"):
            img_tensor = images.tensor[batch_idx]
            if hasattr(images, "image_sizes") and batch_idx < len(images.image_sizes):
                aug_h, aug_w = int(images.image_sizes[batch_idx][0]), int(images.image_sizes[batch_idx][1])
            else:
                aug_h, aug_w = int(img_tensor.shape[-2]), int(img_tensor.shape[-1])
        else:
            img_tensor = images[batch_idx]
            aug_h, aug_w = int(img_tensor.shape[-2]), int(img_tensor.shape[-1])

        # De-normalize to uint8 RGB then convert to BGR for OpenCV.
        device = img_tensor.device
        pm = self.pixel_mean.to(device=device, dtype=img_tensor.dtype)
        ps = self.pixel_std.to(device=device, dtype=img_tensor.dtype)
        img = (img_tensor * ps + pm).detach().cpu().numpy()
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = img.transpose(1, 2, 0)
        img = np.ascontiguousarray(img[:aug_h, :aug_w])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        n = int(min(boxes_xyxy.shape[0], best_idx.shape[0], best_p.shape[0], max_draw))
        if n <= 0:
            return

        for i in range(n):
            box = boxes_xyxy[i].detach().cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(aug_w - 1, x2), min(aug_h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_i = int(best_idx[i].item())
            prob = float(best_p[i].item())
            if isinstance(vis_categories, (list, tuple)) and 0 <= cls_i < len(vis_categories):
                name = str(vis_categories[cls_i])
            else:
                name = str(cls_i)
            qid = int(query_indices[i].item()) if torch.is_tensor(query_indices) and query_indices.numel() > i else i

            label = f"q{qid} {name} {prob:.3f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        out_path = os.path.join(out_dir, f"tq_unknown_b{batch_idx}_{self.viz_count:06d}.jpg")
        cv2.imwrite(out_path, img)
        self.viz_count += 1

    @torch.no_grad()
    def _visualize_low_ow_iou_unknown_preds(
        self,
        *,
        images,
        batch_idx: int,
        boxes_xyxy: torch.Tensor,
        max_prob_class: torch.Tensor,
        max_prob: torch.Tensor,
        attr_best_idx: torch.Tensor,
        attr_prob: torch.Tensor,
        attr_categories=None,
        query_indices: torch.Tensor,
        ow_gt_iou: torch.Tensor,
    ) -> None:
        """
        Visualize unknown predictions whose ow_gt_iou is low.
        Label format: "q{qid} cls{c}:{p:.3f} {attr}:{ap:.3f} iou:{iou:.3f}"
        Enabled only when env `OW_VIZ_DIR` is set (non-empty).
        """
        out_dir = os.getenv("OW_VIZ_DIR", "").strip()
        if not out_dir or images is None:
            return
        try:
            from detectron2.utils import comm

            if not comm.is_main_process():
                return
        except Exception:
            pass
        if self.viz_count >= self.max_viz_count:
            return

        os.makedirs(out_dir, exist_ok=True)
        max_draw = int(os.getenv("OW_VIZ_MAX_BOX", "50"))

        # Get image tensor and (aug_h, aug_w)
        if hasattr(images, "tensor"):
            img_tensor = images.tensor[batch_idx]
            if hasattr(images, "image_sizes") and batch_idx < len(images.image_sizes):
                aug_h, aug_w = int(images.image_sizes[batch_idx][0]), int(images.image_sizes[batch_idx][1])
            else:
                aug_h, aug_w = int(img_tensor.shape[-2]), int(img_tensor.shape[-1])
        else:
            img_tensor = images[batch_idx]
            aug_h, aug_w = int(img_tensor.shape[-2]), int(img_tensor.shape[-1])

        # De-normalize to uint8 RGB then convert to BGR for OpenCV.
        device = img_tensor.device
        pm = self.pixel_mean.to(device=device, dtype=img_tensor.dtype)
        ps = self.pixel_std.to(device=device, dtype=img_tensor.dtype)
        img = (img_tensor * ps + pm).detach().cpu().numpy()
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = img.transpose(1, 2, 0)
        img = np.ascontiguousarray(img[:aug_h, :aug_w])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        n = int(
            min(
                boxes_xyxy.shape[0],
                max_prob_class.shape[0],
                max_prob.shape[0],
                attr_best_idx.shape[0],
                attr_prob.shape[0],
                query_indices.shape[0],
                ow_gt_iou.shape[0],
                max_draw,
            )
        )
        if n <= 0:
            return

        for i in range(n):
            box = boxes_xyxy[i].detach().cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(aug_w - 1, x2), min(aug_h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_i = int(max_prob_class[i].item())
            prob = float(max_prob[i].item())
            # Map class id to name if available
            if isinstance(getattr(self, "class_names", None), (list, tuple)) and 0 <= cls_i < len(self.class_names):
                cls_name = str(self.class_names[cls_i])
            else:
                cls_name = str(cls_i)

            a_i = int(attr_best_idx[i].item())
            a_p = float(attr_prob[i].item())
            if isinstance(attr_categories, (list, tuple)) and 0 <= a_i < len(attr_categories):
                attr_name = str(attr_categories[a_i])
            else:
                attr_name = str(a_i)

            qid = int(query_indices[i].item())
            iou_v = float(ow_gt_iou[i].item())
            label = f"q{qid} {cls_name}:{prob:.3f} {attr_name}:{a_p:.3f} iou:{iou_v:.3f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        out_path = os.path.join(out_dir, f"ow_low_iou_b{batch_idx}_{self.viz_count:06d}.jpg")
        cv2.imwrite(out_path, img)
        self.viz_count += 1

    def forward(
        self,
        outputs,
        targets,
        image_filenames=None,
        images=None,
        old_targets=None,
        criterion_iter=None,
        # Optional inputs for text-image similarity filtering (mode A).
        clip_vis_features=None,
        text_features=None,
        text_query_assigner=None,
        clip_backbone=None,
        tq_thr: float = 0.15,
        tq_categories=None,
        tq_category_ids=None,
    ):
        # 如果 image_filenames 为 None，尝试从 targets 中获取
        # if image_filenames is None:
        #     image_filenames = []
        #     for t in targets:
        #         if 'file_name' in t:
        #             image_filenames.append(t['file_name'])
        #         elif 'image_id' in t:
        #             # 如果只有 image_id，可以构造路径（需要根据实际情况调整）
        #             image_filenames.append(None)
        #         else:
        #             image_filenames.append(None)
        """ simOTA for detr
        Args:
            criterion_iter: Iteration count from criterion (to avoid aux_outputs counting multiple times)
        """
        with torch.no_grad():
            bs, num_queries = outputs["pred_logits"].shape[:2]
            # We flatten to compute the cost matrices in a batch
            if self.disentangled == 0:
                out_prob = outputs["pred_logits"].sigmoid()  # [batch_size, num_queries, num_classes]
            else:
                out_prob = torch.softmax(outputs['pred_logits'], dim=-1) * outputs['pred_objectness']
                out_logits= torch.log(out_prob / (1 - out_prob))
            out_bbox = outputs["pred_boxes"]  # [batch_size,  num_queries, 4]
            # print("obj_threshold:",self.obj_thresh)
            indices = []
            matched_ids = []
            unknown_labels = []
            unknown_attr_soft_list = []  # 与 unknown_labels 对齐：Mode A 的 best_p 作为 NC 软标签
            unknown_attr_best_cls_idx_list = []  # 与 unknown_labels 对齐：Mode A 的最相似文本类别索引
            ow_gt_iou_list = []  # 与 unknown_labels 对齐：每个 unknown query 与 GT 的最大 IoU，[num_ow]
            ow_indices = []
            self.iter=self.iter+1
            assert bs == len(targets)
            for batch_idx in range(bs):
                bz_boxes = out_bbox[batch_idx]  # [num_proposals, 4]
                # 检查 bz_boxes 是否包含 nan/inf
                if torch.isnan(bz_boxes).any() or torch.isinf(bz_boxes).any():
                    print(f"[ERROR] bz_boxes (batch_idx={batch_idx}) contains nan/inf!")
                    print(f"  nan count: {torch.isnan(bz_boxes).sum().item()}, inf count: {torch.isinf(bz_boxes).sum().item()}")
                    print(f"  bz_boxes min: {bz_boxes.min().item()}, max: {bz_boxes.max().item()}")
                    print(f"  out_bbox shape: {out_bbox.shape}, out_bbox min: {out_bbox.min().item()}, max: {out_bbox.max().item()}")
                bz_out_prob = out_prob[batch_idx]
                bz_tgt_ids = targets[batch_idx]["labels"]
                # Initialize SAM-based cost placeholders for this batch to avoid UnboundLocalError
                sam_cost_bbox = None
                sam_cost_giou = None
                sam_cost_class = None
                sam_pair_wise_ious = None
                pair_wise_ious = None  # [num_queries, num_gt], set only when num_insts > 0
                # Default fallback when no GT exists in this image.
                # Shape: [num_queries], later unsqueezed to [num_queries, 1] for SAM cost broadcasting.
                neg_cost_giou = torch.zeros(
                    bz_boxes.shape[0], device=bz_boxes.device, dtype=bz_boxes.dtype
                )
                num_insts = len(bz_tgt_ids)
                # 计算分类cost（在num_insts==0时也需要，用于SAM cost计算）
                alpha = self.focal_loss_alpha
                gamma = self.focal_loss_gamma
                neg_cost_class = (1 - alpha) * (bz_out_prob ** gamma) * (-(1 - bz_out_prob + 1e-8).log())
                pos_cost_class = alpha * ((1 - bz_out_prob) ** gamma) * (-(bz_out_prob + 1e-8).log())
                
                # 获取图像尺寸（在num_insts==0时也需要，用于SAM cost计算）
                bz_image_size_out = targets[batch_idx]['image_size_xyxy']
                
                # 可视化targets中的bbox
                # if images is not None:
                #     self._visualize_targets_bbox(images, batch_idx, targets[batch_idx])
                
                if num_insts == 0:  # empty object in key frame
                    non_valid = torch.zeros(bz_out_prob.shape[0]).to(bz_out_prob) > 0
                    indices_batchi = (non_valid, torch.arange(0, 0).to(bz_out_prob))
                    matched_qidx = torch.arange(0, 0).to(bz_out_prob)
                    indices.append(indices_batchi)
                    matched_ids.append(matched_qidx)
                    
                    # ================= SAM-based cost for unknown SimOTA (when num_insts == 0) =================
                    if 'sam_boxes_xyxy' in targets[batch_idx] and len(targets[batch_idx]['sam_boxes_xyxy']) > 0:
                        sam_boxes_xyxy = targets[batch_idx]['sam_boxes_xyxy']  # [num_sam, 4] in (x1, y1, x2, y2) format
                        
                        # L1 cost (归一化到 output image 尺度)
                        bz_out_bbox_ = bz_boxes / bz_image_size_out  # normalize (x1, y1, x2, y2)
                        bz_sam_bbox_ = sam_boxes_xyxy / bz_image_size_out
                        sam_cost_bbox = torch.cdist(bz_out_bbox_, bz_sam_bbox_, p=1)  # [num_queries, num_sam]
                        
                        # IoU & GIoU cost（绝对坐标）
                        sam_pair_wise_ious = ops.box_iou(bz_boxes, sam_boxes_xyxy)
                        sam_cost_giou = -generalized_box_iou(bz_boxes, sam_boxes_xyxy)
                        
                    
                    # =====================================================================
                else:
                    bz_gtboxs = targets[batch_idx]['boxes']  # [num_gt, 4] normalized (cx, xy, w, h)
                    bz_gtboxs_abs_xyxy = targets[batch_idx]['boxes_xyxy']
                    fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
                        box_xyxy_to_cxcywh(bz_boxes),  # absolute (cx, cy, w, h)
                        box_xyxy_to_cxcywh(bz_gtboxs_abs_xyxy),  # absolute (cx, cy, w, h)
                        expanded_strides=32
                    )

                    pair_wise_ious = ops.box_iou(bz_boxes, bz_gtboxs_abs_xyxy)
                    
                    # Compute the classification cost (already computed above for SAM cost)
                    cost_class = pos_cost_class[:, bz_tgt_ids] - neg_cost_class[:, bz_tgt_ids]

                    # Compute the L1 cost between boxes
                    # image_size_out = torch.cat([v["image_size_xyxy"].unsqueeze(0) for v in targets])
                    # image_size_out = image_size_out.unsqueeze(1).repeat(1, num_queries, 1).flatten(0, 1)
                    # image_size_tgt = torch.cat([v["image_size_xyxy_tgt"] for v in targets])

                    bz_image_size_tgt = targets[batch_idx]['image_size_xyxy_tgt']

                    bz_out_bbox_ = bz_boxes / bz_image_size_out  # normalize (x1, y1, x2, y2)
                    bz_tgt_bbox_ = bz_gtboxs_abs_xyxy / bz_image_size_tgt  # normalize (x1, y1, x2, y2)
                    cost_bbox = torch.cdist(bz_out_bbox_, bz_tgt_bbox_, p=1)

                    cost_giou = -generalized_box_iou(bz_boxes, bz_gtboxs_abs_xyxy)
                    neg_cost_giou=-cost_giou.max(dim=-1)[0]
                    # ================= SAM-based cost for unknown SimOTA =================
                    if 'sam_boxes_xyxy' in targets[batch_idx] and len(targets[batch_idx]['sam_boxes_xyxy']) > 0:
                        sam_boxes_xyxy = targets[batch_idx]['sam_boxes_xyxy']  # [num_sam, 4] in (x1, y1, x2, y2) format

                        # L1 cost (归一化到 output image 尺度)
                        bz_sam_bbox_ = sam_boxes_xyxy / bz_image_size_out
                        sam_cost_bbox = torch.cdist(bz_out_bbox_, bz_sam_bbox_, p=1)  # [num_queries, num_sam]

                        # IoU & GIoU cost（绝对坐标）
                        sam_pair_wise_ious = ops.box_iou(bz_boxes, sam_boxes_xyxy)
                        sam_cost_giou = -generalized_box_iou(bz_boxes, sam_boxes_xyxy)

                        # classification cost: 所有 SAM box 的 tgt_ids 固定为 unknown 类别 80
                        unknown_cls_id = 80
                      
                    # =====================================================================

                    # Final cost matrix
                    cost = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou + 100.0 * (
                        ~is_in_boxes_and_center)
                    # cost = (cost_class + 3.0 * cost_giou + 100.0 * (~is_in_boxes_and_center))  # [num_query,num_gt]
                    cost[~fg_mask] = cost[~fg_mask] + 10000.0

                    # if bz_gtboxs.shape[0]>0:
                    indices_batchi, matched_qidx = self.dynamic_k_matching(cost, pair_wise_ious, bz_gtboxs.shape[0])

                    indices.append(indices_batchi)
                    matched_ids.append(matched_qidx)
                if self.cfg.MODEL.NC:
                    obj_plm=False
                    #点2：使用sim-ota修改分配+objectness修改原未知类分类损失防止噪声累计问题+利用类无关筛选标签 相对baseline为else部分
                    use_sam_simota = self.use_sam_simota
                    #
                    use_ca_nms = True
                    simota_unknown_indices_batchi_a = None
                    simota_unknown_indices_batchi_b = None
                    filter_obj=True
                    use_cl=False
                    # Mode A：text-query 最大 softmax 相似度，按 query 索引存，用于 unknown_targets 软标签
                    mode_a_q2p = None
                    mode_a_q2cls = None

                    # 只有在存在 SAM boxes 时才进行后续处理
                    if 'sam_boxes_xyxy' in targets[batch_idx] and len(targets[batch_idx]['sam_boxes_xyxy']) > 0:
                        sam_boxes_xyxy = targets[batch_idx]['sam_boxes_xyxy']  # [num_sam_boxes, 4] in (x1, y1, x2, y2) format

                        if use_sam_simota and sam_cost_bbox is not None and sam_cost_giou is not None:
                            # ================== 基于 SAM 的 SimOTA ==================
                            # 先根据 SAM boxes 做一次空间筛选，与 GT 部分的 is_in_boxes_and_center 类似
                            # sam_fg_mask, sam_is_in_boxes_and_center = self.get_in_boxes_info(
                            #     box_xyxy_to_cxcywh(bz_boxes),              # 预测框 (cx, cy, w, h)
                            #     box_xyxy_to_cxcywh(sam_boxes_xyxy),        # SAM 框 (cx, cy, w, h)
                            #     expanded_strides=32
                            # )

                            # 使用 objectness 构造 cost_objectness = 1 - objectness，权重固定为 1
                            if 'pred_objectness' in outputs:
                                bz_objectness = outputs['pred_objectness'][batch_idx].squeeze(-1)  # [num_queries]
                                cost_objectness = (1.0 - bz_objectness).unsqueeze(1).expand(-1, sam_boxes_xyxy.shape[0])
                            else:
                                # 如果没有提供 objectness，则退回原始分类 cost
                                cost_objectness = sam_cost_class
                            #点2：
                            sam_total_cost = self.cost_bbox * sam_cost_bbox \
                                           + 5.0 * cost_objectness \
                                           + self.cost_giou * sam_cost_giou \
                                        # + 1* neg_cost_giou.unsqueeze(1)  # [num_queries, num_sam_boxes]
                            #
                            # Per-pred attribute cost: each query uses its pred_box region.
                            # Per group: (1 - max temp-softmax prob), sum over groups -> [num_queries].
                            # Broadcast along SAM columns: same pred row shares one attr cost for all j.
                            use_text_cost=False
                            try:
                                if (
                                    text_query_assigner is not None
                                    and clip_vis_features is not None
                                    and text_features is not None
                                    and clip_backbone is not None
                                    and isinstance(tq_category_ids, (list, tuple))
                                    and len(tq_category_ids) == int(text_features.shape[0])
                                    and use_text_cost
                                ):
                                    whwh = bz_image_size_out.to(
                                        device=bz_boxes.device,
                                        dtype=bz_boxes.dtype,
                                    )
                                    pred_xyxy_norm = (
                                        bz_boxes / whwh[None, :].clamp_min(1e-6)
                                    ).clamp(0.0, 1.0)
                                    region_props = (
                                        box_xyxy_to_cxcywh(pred_xyxy_norm).clamp(0.0, 1.0).unsqueeze(0)
                                    )  # [1, num_queries, 4]
                                    clip_b = {}
                                    if isinstance(clip_vis_features, dict):
                                        for k, v in clip_vis_features.items():
                                            if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) > batch_idx:
                                                clip_b[k] = v[batch_idx : batch_idx + 1]
                                            else:
                                                clip_b[k] = v
                                    else:
                                        clip_b = clip_vis_features
                                    images_whwh_use = whwh.unsqueeze(0)
                                    tf = text_features.to(device=bz_boxes.device, dtype=bz_boxes.dtype)
                                    logits_pred, _ = text_query_assigner(
                                        region_proposals=region_props,
                                        raw_visual_feats=clip_b,
                                        raw_text_feats=tf,
                                        targets=[targets[batch_idx]],
                                        backbone=clip_backbone,
                                        training=False,
                                        is_rn=True,
                                        images_whwh=images_whwh_use,
                                        use_level_assign=False,
                                    )
                                    sim_pred = logits_pred[0].float()  # [num_queries, K]
                                    inv_t = float(os.getenv("TQ_TEMP_INV", "100.0"))
                                    cat_ids = torch.as_tensor(
                                        tq_category_ids,
                                        device=sim_pred.device,
                                        dtype=torch.long,
                                    )
                                    group_one_minus_max = []
                                    for gid in torch.unique(cat_ids, sorted=True).tolist():
                                        mask = cat_ids == int(gid)
                                        if mask.any():
                                            g_scores = sim_pred[:, mask]
                                            g_probs = (g_scores * inv_t).softmax(dim=1)
                                            g_max, _ = g_probs.max(dim=1)
                                            group_one_minus_max.append(1.0 - g_max)
                                    if len(group_one_minus_max) > 0:
                                        pred_attr_cost = torch.stack(group_one_minus_max, dim=0).sum(
                                            dim=0
                                        )  # [num_queries]
                                        w_attr = float(os.getenv("SAM_ATTR_COST_WEIGHT", "1.0"))
                                        sam_total_cost = sam_total_cost + w_attr * pred_attr_cost.unsqueeze(
                                            1
                                        ).expand(-1, sam_total_cost.shape[1])
                            except Exception:
                                pass

                            sam_num = sam_boxes_xyxy.shape[0]
                            sam_indices_batchi, sam_matched_qidx = self.dynamic_k_matching(
                                sam_total_cost, sam_pair_wise_ious, sam_num
                            )
                            simota_unknown_indices_batchi_a = sam_indices_batchi[0]
                            # 保存SimOTA匹配的SAM box索引信息，用于构建unknown_targets
                            simota_sam_gt_indices = sam_indices_batchi[1]  # 每个匹配query对应的SAM box索引
                            targets[batch_idx]['simota_sam_gt_indices'] = simota_sam_gt_indices
                            targets[batch_idx]['simota_selected_query'] = sam_indices_batchi[0]
                            # Only keep queries whose best SAM IoU/GIoU is greater than 0.7
                            if sam_pair_wise_ious is not None and sam_pair_wise_ious.numel() > 0:
                                max_sam_iou_per_query, _ = sam_pair_wise_ious.max(dim=1)
                                simota_unknown_indices_batchi_a = simota_unknown_indices_batchi_a & (max_sam_iou_per_query > 0.3)

                                # 增量模块：当预测框与 old_targets 的 IoU > 0.7 时，用对应的 SAM box 替换 targets 中对应的 bbox
                                #点5：增量学习模块
                                if old_targets is not None and len(old_targets) > batch_idx and use_cl:
                                    old_tgt = old_targets[batch_idx]
                                    if isinstance(old_tgt, dict) and 'boxes_xyxy' in old_tgt:
                                        old_boxes_xyxy = old_tgt['boxes_xyxy']
                                        if isinstance(old_boxes_xyxy, torch.Tensor) and old_boxes_xyxy.numel() > 0:
                                            # 1) 先保持原有逻辑：用 pred 与 old_targets 的 IoU 过滤 unknown（安全掩码）
                                            pred_old_iou_matrix = ops.box_iou(bz_boxes, old_boxes_xyxy)  # [num_queries, num_old_boxes]
                                            max_old_iou, _ = torch.max(pred_old_iou_matrix, dim=1)  # [num_queries]
                                            safe_old_mask = max_old_iou < 0.7
                                            simota_unknown_indices_batchi_a = simota_unknown_indices_batchi_a & safe_old_mask
                                #
                                            # 2) 你现在的需求：直接用 old_targets 和 SAM boxes 做 IoU，
                                            #    当 IoU > 0.8 时，用对应 SAM box 替换 targets 里的 bbox
                            #                 if use_sambox4old:
                            #                     # old_targets 与 SAM boxes 的 IoU 矩阵：[num_old, num_sam]
                            #                     old_sam_iou_matrix = generalized_box_iou(old_boxes_xyxy, sam_boxes_xyxy)
                            #                     max_sam_iou_for_old, best_sam_indices_for_old = torch.max(old_sam_iou_matrix, dim=1)

                            #                     # 找到 IoU > 0.8 的 old_targets 框
                            #                     high_old_sam_mask = max_sam_iou_for_old > 0.7  # [num_old]
                            #                     if high_old_sam_mask.any():
                            #                         high_old_indices = torch.nonzero(high_old_sam_mask, as_tuple=False).squeeze(1)
                            #                         if high_old_indices.dim() == 0:
                            #                             high_old_indices = high_old_indices.unsqueeze(0)

                            #                         # 对应的 SAM box 索引
                            #                         high_sam_indices = best_sam_indices_for_old[high_old_sam_mask]
                            #                         replacement_sam_boxes_xyxy = sam_boxes_xyxy[high_sam_indices]  # [num_replace, 4]

                            #                         # 图像尺寸，用于把 SAM boxes 归一化成 cxcywh
                            #                         if 'image_size_xyxy' in targets[batch_idx]:
                            #                             img_size_xyxy = targets[batch_idx]['image_size_xyxy']  # [4] (w, h, w, h)
                            #                             img_w, img_h = img_size_xyxy[0].item(), img_size_xyxy[1].item()

                            #                             replacement_sam_boxes_norm = box_xyxy_to_cxcywh(replacement_sam_boxes_xyxy)
                            #                             replacement_sam_boxes_norm[:, [0, 2]] /= img_w
                            #                             replacement_sam_boxes_norm[:, [1, 3]] /= img_h

                            #                             # 在 targets 中找到与每个 old_targets 框最匹配的 GT，并用 SAM box 替换
                            #                             if 'boxes_xyxy' in targets[batch_idx] and len(targets[batch_idx]['boxes_xyxy']) > 0:
                            #                                 target_boxes_xyxy = targets[batch_idx]['boxes_xyxy']  # [num_targets, 4]

                            #                                 for i, old_idx in enumerate(high_old_indices):
                            #                                     old_box = old_boxes_xyxy[old_idx:old_idx+1]  # [1, 4]
                            #                                     iou_old_target = generalized_box_iou(old_box, target_boxes_xyxy).squeeze(0)  # [num_targets]
                            #                                     best_target_idx = torch.argmax(iou_old_target)

                            #                                     # 要求 old_targets 和当前 GT 的 IoU 也要足够高，避免乱替换
                            #                                     if iou_old_target[best_target_idx] > 0.8 and i < len(replacement_sam_boxes_xyxy):
                            #                                         # 获取 old_box 对应的 label
                            #                                         old_label = None
                            #                                         if 'labels' in old_tgt and len(old_tgt['labels']) > old_idx:
                            #                                             old_label_idx = old_tgt['labels'][old_idx].item()
                            #                                             old_label = old_label_idx if old_label_idx < len(self.class_names) else None
                                                                    
                            #                                         # # 可视化：保存替换前的 old_box 和替换后的 SAM box
                            #                                         # if self.viz_count < self.max_viz_count and images is not None:
                            #                                         #     self._visualize_bbox_replacement(
                            #                                         #         images,
                            #                                         #         batch_idx,
                            #                                         #         old_box.squeeze(0).cpu().numpy(),
                            #                                         #         replacement_sam_boxes_xyxy[i].cpu().numpy(),
                            #                                         #         img_w, img_h,
                            #                                         #         old_label=old_label
                            #                                         #     )
                            #                                         #     self.viz_count += 1
                                                                    
                            #                                         targets[batch_idx]['boxes_xyxy'][best_target_idx] = replacement_sam_boxes_xyxy[i].clone()
                            #                                         targets[batch_idx]['boxes'][best_target_idx] = replacement_sam_boxes_norm[i].clone()
                            # # if use_ca_nms and 'pred_objectness' in outputs:
                            #     bz_objectness = outputs['pred_objectness'][batch_idx].squeeze(-1)
                            #     simota_query_indices = torch.where(simota_unknown_indices_batchi_a)[0]
                            #     if simota_query_indices.numel() > 0:
                            #         ca_boxes = bz_boxes[simota_query_indices]
                            #         ca_scores = bz_objectness[simota_query_indices]
                            #         ca_iou_thr = 0.6
                            #         keep_local = ops.nms(ca_boxes, ca_scores, ca_iou_thr)
                            #         kept_queries = simota_query_indices[keep_local]
                            #         new_mask = torch.zeros_like(simota_unknown_indices_batchi_a, dtype=torch.bool)
                            #         new_mask[kept_queries] = True
                            #         simota_unknown_indices_batchi_a = new_mask
                        else:
                            # ================== SGROD: pred-SAM IoU threshold + forward_k ==================
                            # Calculate IoU matrix between all predictions and all sam_boxes (using absolute coordinates)
                            # Use bz_boxes format directly (same as line 605)
                            iou_threshold = self.sam_iou_threshold
                            pred_sam_iou_matrix = generalized_box_iou(bz_boxes, sam_boxes_xyxy)  # [num_queries, num_sam_boxes]

                            # Get maximum IoU and corresponding SAM box indices for each prediction
                            max_ious, best_sam_indices = torch.max(pred_sam_iou_matrix, dim=1)  # [num_queries]

                            # Keep predictions with IoU > threshold and get corresponding SAM indices
                            high_iou_mask = max_ious > iou_threshold

                            # 当预测框与 old_targets 的 IoU > 0.7 时，用对应的 SAM box 替换 targets 中对应的 bbox
                            if old_targets is not None and len(old_targets) > batch_idx:
                                old_tgt = old_targets[batch_idx]
                                if isinstance(old_tgt, dict) and 'boxes_xyxy' in old_tgt:
                                    old_boxes_xyxy = old_tgt['boxes_xyxy']
                                    if isinstance(old_boxes_xyxy, torch.Tensor) and old_boxes_xyxy.numel() > 0:
                                        # 计算所有预测框与 old_targets 框的 IoU
                                        pred_old_iou_matrix = generalized_box_iou(bz_boxes, old_boxes_xyxy)  # [num_queries, num_old_boxes]
                                        max_old_iou, best_old_indices = torch.max(pred_old_iou_matrix, dim=1)  # [num_queries]
            

                                        safe_old_mask = max_old_iou < 0.7
                                        high_iou_mask = high_iou_mask & safe_old_mask

                            high_iou_pred_indices = torch.where(high_iou_mask)[0]
                            high_iou_sam_indices = best_sam_indices[high_iou_mask]
                            high_iou_values = max_ious[high_iou_mask]

                            # 使用一个 k 值限制“多预测对一个 SAM/GT”的最大数量：对每个 SAM 只保留 IoU 最大的前 k 个预测
                            # 这里复用 matcher 中的 forward_k 作为这个 k（也可以根据需要单独加配置）
                            if high_iou_pred_indices.numel() > 0:
                                k = self.forward_k
                                unique_sam_indices = torch.unique(high_iou_sam_indices)
                                kept_pred_indices = []
                                kept_sam_indices = []
                                kept_values = []

                                for sam_idx in unique_sam_indices:
                                    # 当前这个 SAM 对应的所有预测
                                    sam_mask = (high_iou_sam_indices == sam_idx)
                                    sam_pred_indices = high_iou_pred_indices[sam_mask]
                                    sam_ious = high_iou_values[sam_mask]

                                    if sam_pred_indices.numel() == 0:
                                        continue

                                    # 取 IoU 最大的前 k 个预测（如果数量不足 k，则全保留）
                                    if sam_pred_indices.numel() > k:
                                        topk_ious, topk_idx = torch.topk(sam_ious, k, largest=True, sorted=False)
                                        sam_pred_indices = sam_pred_indices[topk_idx]
                                        sam_ious = topk_ious

                                    kept_pred_indices.append(sam_pred_indices)
                                    kept_sam_indices.append(torch.full_like(sam_pred_indices, sam_idx))
                                    kept_values.append(sam_ious)

                                if len(kept_pred_indices) > 0:
                                    high_iou_pred_indices = torch.cat(kept_pred_indices, dim=0)
                                    high_iou_sam_indices = torch.cat(kept_sam_indices, dim=0)
                                    high_iou_values = torch.cat(kept_values, dim=0)
                                else:
                                    high_iou_pred_indices = torch.tensor([], dtype=torch.long, device=high_iou_pred_indices.device)
                                    high_iou_sam_indices = torch.tensor([], dtype=torch.long, device=high_iou_sam_indices.device)
                                    high_iou_values = torch.tensor([], dtype=torch.float, device=high_iou_values.device)


                            # Store high_iou_pred_indices in targets for later use
                            targets[batch_idx]['high_iou_pred_indices'] = high_iou_pred_indices
                            targets[batch_idx]['high_iou_sam_indices'] = high_iou_sam_indices
                            targets[batch_idx]['high_iou_values'] = high_iou_values
                    else:
                        # No sam_boxes available: clear related tensors and forward candidates
                        targets[batch_idx]['pred_sam_iou_matrix'] = torch.empty((len(bz_boxes), 0), device=bz_boxes.device)
                        high_iou_pred_indices = torch.tensor([], dtype=torch.long, device=bz_boxes.device)
                        high_iou_sam_indices = torch.tensor([], dtype=torch.long, device=bz_boxes.device)
                        high_iou_values = torch.tensor([], dtype=torch.float, device=bz_boxes.device)
                        forward_index_list = []
                        obj_plm = True
                    # Use SimOTA mask if available; otherwise fall back to score/IoU based selection
                    if simota_unknown_indices_batchi_a is not None:
                        # simota_unknown_indices_batchi_a: [num_queries] bool mask of unknown queries
                        forward_index_list = torch.where(simota_unknown_indices_batchi_a)[0].cpu().numpy().tolist()
                    else:
                        if obj_plm and False:
                            forward_score = torch.sum(bz_out_prob, dim=1)
                            _, forward_index = torch.topk(forward_score, self.forward_k, largest=True, sorted=True)
                            forward_index_list = forward_index.cpu().numpy().tolist()
                        else:
                            # Use high_iou_pred_indices, but limit to forward_k based on objectness
                            # if len(high_iou_pred_indices) > self.forward_k:
                            #     # Get objectness scores for high IoU predictions
                            #     if 'pred_objectness' in outputs:
                            #         bz_objectness = outputs['pred_objectness'][batch_idx]
                            #         high_iou_objectness = bz_objectness[high_iou_pred_indices].squeeze(-1)
                            #         # Sort by objectness and take top forward_k
                            #         _, sorted_indices = torch.topk(high_iou_objectness, self.forward_k, largest=True, sorted=True)
                            #         forward_index_list = high_iou_pred_indices[sorted_indices].cpu().numpy().tolist()
                            #     else:
                            #         # Fallback: take first forward_k predictions
                            #         k = min(self.forward_k, len(high_iou_pred_indices))
                            #         forward_index_list = high_iou_pred_indices[:k].cpu().numpy().tolist()
                            # else:
                            #     # Use all high IoU predictions
                                forward_index_list = high_iou_pred_indices.cpu().numpy().tolist()

                    
                    # # Visualize forward_index predictions with objectness threshold
                    # if image_filenames is not None and batch_idx < len(image_filenames):
                    #     # Get objectness scores for forward_index predictions
                    #     forward_objectness = None
                    #     if 'pred_objectness' in outputs:
                    #         bz_objectness = outputs['pred_objectness'][batch_idx]
                    #         forward_objectness = bz_objectness[forward_index_list]
                        
                    #     self._visualize_forward_predictions(
                    #         batch_idx,
                    #         image_filenames[batch_idx],
                    #         forward_index_list,
                    #         matched_objectness_list[batch_idx],
                    #         forward_objectness,
                    #         bz_boxes  # Use prediction boxes instead of SAM boxes
                    #     )
                    
                    unknown_label = []
                    for each in forward_index_list:
                        if each not in matched_qidx.cpu().numpy().tolist():
                            unknown_label.append(each)
                    unknown_indices_batchi_a = copy.deepcopy(indices_batchi[0])
                    # unknown_indices_batchi_b应该是递增索引序列，用于在loss_nc_labels中索引unknown_targets
                    unknown_indices_batchi_b = torch.arange(len(unknown_label), dtype=torch.long,
                                                            device=unknown_indices_batchi_a.device)
                    for each in range(unknown_indices_batchi_a.shape[0]):
                        if each in unknown_label:
                            unknown_indices_batchi_a[each] = True
                        else:
                            unknown_indices_batchi_a[each] = False
                            unknown_indices_batchi_a[each] = False

                    if 'pred_objectness' in outputs and 'pred_boxes' in outputs and filter_obj:
                            if 'pred_objectness' in outputs:
                                    bz_objectness = outputs['pred_objectness'][batch_idx].squeeze(-1)  # [num_queries]
                            else:
                                    # 如果没有objectness，则默认全部为1.0
                                    bz_objectness = torch.ones(bz_boxes.shape[0], device=bz_boxes.device)
                                
                                # 获取预测与SAM的IoU矩阵
                            if sam_pair_wise_ious is not None and sam_pair_wise_ious.numel() > 0:
                                    # 对于每个预测，找到与SAM的最大IoU
                                    max_sam_iou_per_query, best_sam_idx_per_query = sam_pair_wise_ious.max(dim=1)  # [num_queries]
                                    
                                    # 获取当前batch中所有被标记为unknown的预测索引
                                    unknown_query_indices = torch.where(unknown_indices_batchi_a)[0]
                                    
                                    # score components for unknown queries:
                                    # iou component, objectness component, text component (filled later).
                                    q_match_iou = max_sam_iou_per_query[unknown_query_indices]
                                    q_obj_score = bz_objectness[unknown_query_indices]
                                    q_text_prob = torch.ones_like(q_match_iou)

                                    # ================= Mode A: text-image similarity (unknown-only) =================
                                    # Controlled by cfg.MODEL.UK_SIM so it can be toggled at runtime.
                                    # Only compute text-image similarity for the final kept unknown indices to save compute.
                                    use_text_targets = bool(getattr(self.cfg.MODEL, "UK_SIM"))
                                    try:
                                        if (
                                            text_query_assigner is not None
                                            and clip_vis_features is not None
                                            and text_features is not None
                                            and clip_backbone is not None
                                            and use_text_targets
                                        ):
                                            unknown_query_indices = torch.where(unknown_indices_batchi_a)[0]
                                            if unknown_query_indices.numel() > 0:
                                                # Compute text-image similarity on the *predicted boxes* (per unknown query),
                                                # not on SAM boxes.
                                                whwh = bz_image_size_out.to(
                                                    device=bz_boxes.device,
                                                    dtype=bz_boxes.dtype,
                                                )  # [4]
                                                if unknown_query_indices.numel() == 0:
                                                    continue

                                                # Score components for unknown queries (IoU is still from SAM-matching).
                                                q_match_iou = max_sam_iou_per_query[unknown_query_indices]
                                                q_obj_score = bz_objectness[unknown_query_indices]
                                                # Use predicted boxes for text-query.
                                                region_xyxy = bz_boxes[unknown_query_indices]

                                                region_xyxy_norm = (
                                                    region_xyxy / whwh[None, :].clamp_min(1e-6)
                                                ).clamp(0.0, 1.0)
                                                region_props = box_xyxy_to_cxcywh(region_xyxy_norm).clamp(0.0, 1.0)
                                                region_props = region_props.unsqueeze(0)  # [1,M,4]

                                                # First apply obj/iou-based filter. Only kept unknowns will run text-query.
                                                score = (q_match_iou.clamp_min(0) ** 0.5) * (q_obj_score.clamp_min(0) ** 0.5)  # * q_text_prob
                                                keep_mask = score >= float(self.obj_thresh)
                                                if keep_mask.numel() == unknown_query_indices.numel():
                                                    drop_idx = unknown_query_indices[~keep_mask]
                                                    unknown_indices_batchi_a[drop_idx] = False

                                                    unknown_query_indices = unknown_query_indices[keep_mask]
                                                    region_xyxy = region_xyxy[keep_mask]
                                                    region_props = region_props[:, keep_mask, :]
                                                if unknown_query_indices.numel() == 0:
                                                    continue

                                                # Slice visual feats to current batch item.
                                                clip_b = {}
                                                if isinstance(clip_vis_features, dict):
                                                    for k, v in clip_vis_features.items():
                                                        if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) > batch_idx:
                                                            clip_b[k] = v[batch_idx : batch_idx + 1]
                                                        else:
                                                            clip_b[k] = v
                                                else:
                                                    clip_b = clip_vis_features

                                                images_whwh_use = whwh.unsqueeze(0)  # [1,4]
                                                logits, _ = text_query_assigner(
                                                    region_proposals=region_props,
                                                    raw_visual_feats=clip_b,
                                                    raw_text_feats=text_features,
                                                    targets=[targets[batch_idx]],
                                                    backbone=clip_backbone,
                                                    training=False,
                                                    is_rn=True,
                                                    images_whwh=images_whwh_use,
                                                    use_level_assign=True,
                                                )
                                                # Base similarity logits (cosine similarity from normalized feats).
                                                sim_scores = logits[0].float()  # [M,K]
                                                # Temperature-controlled probability over text classes.
                                                inv_t = float(os.getenv("TQ_TEMP_INV", "100.0"))
                                                sim_probs = (sim_scores * inv_t).softmax(dim=1)  # [M,K]
                                                best_p, best_idx = sim_probs.max(dim=-1)  # [M]
                                                # Names aligned with raw_text_feats columns (visible classes only when from detector).
                                                vis_categories = tq_categories
                                                # Text score per selected region: use top-1 similarity directly.
                                                q_text_prob = best_p

                                                # Optional visualization: draw predicted boxes with (class name, prob).
                                                # try:
                                                #     self._visualize_tq_unknown_preds(
                                                #         images=images,
                                                #         batch_idx=batch_idx,
                                                #         boxes_xyxy=region_xyxy,
                                                #         best_idx=best_idx,
                                                #         best_p=best_p,
                                                #         vis_categories=vis_categories,
                                                #         query_indices=unknown_query_indices,
                                                #     )
                                                # except Exception:
                                                #     pass

                                                # query_idx -> grouped text score，与最终 unknown_label 对齐
                                                mode_a_q2p = {
                                                    int(unknown_query_indices[j].item()): float(q_text_prob[j].item())
                                                    for j in range(unknown_query_indices.numel())
                                                }
                                                mode_a_q2cls = {
                                                    int(unknown_query_indices[j].item()): int(best_idx[j].item())
                                                    for j in range(unknown_query_indices.numel())
                                                }
                                                # Optional: record top-1 attribute text per query for visualization/logging.
                                                if isinstance(vis_categories, (list, tuple)) and len(vis_categories) > 0:
                                                    q2attr = {}
                                                    for j in range(unknown_query_indices.numel()):
                                                        qid = int(unknown_query_indices[j].item())
                                                        aid = int(best_idx[j].item())
                                                        if 0 <= aid < len(vis_categories):
                                                            q2attr[qid] = str(vis_categories[aid])
                                                    targets[batch_idx]["mode_a_best_attr_text"] = q2attr
                                    except Exception:
                                        # Filtering should not break training; silently skip on failure.
                                        pass
                                    
                                    # 更新unknown_label列表
                                    unknown_label = torch.where(unknown_indices_batchi_a)[0].cpu().numpy().tolist()
                                    # 重新生成unknown_indices_batchi_b，应该是递增索引序列
                                    unknown_indices_batchi_b = torch.arange(len(unknown_label), dtype=torch.long,
                                                                            device=unknown_indices_batchi_a.device)
                            # ==================================================



                    # =====================================================================
                    _dev = targets[batch_idx]["labels"].device
                    if len(unknown_label) == 0:
                        _attr_soft = torch.empty(0, device=_dev, dtype=torch.float32)
                        _attr_cls_idx = torch.empty(0, device=_dev, dtype=torch.long)
                    elif mode_a_q2p is not None:
                        _attr_soft = torch.tensor(
                            [float(mode_a_q2p.get(int(q), 1.0)) for q in unknown_label],
                            device=_dev,
                            dtype=torch.float32,
                        )
                        _attr_cls_idx = torch.tensor(
                            [int(mode_a_q2cls.get(int(q), -1)) if mode_a_q2cls is not None else -1 for q in unknown_label],
                            device=_dev,
                            dtype=torch.long,
                        )
                    else:
                        _attr_soft = torch.ones(
                            len(unknown_label), device=_dev, dtype=torch.float32
                        )
                        _attr_cls_idx = torch.full(
                            (len(unknown_label),), -1, device=_dev, dtype=torch.long
                        )
                    unknown_attr_soft_list.append(_attr_soft)
                    unknown_attr_best_cls_idx_list.append(_attr_cls_idx)
                    unknown_labels.append(unknown_label)
                    if pair_wise_ious is not None:
                        ow_pair_b = pair_wise_ious[unknown_indices_batchi_a]
                        if ow_pair_b.numel() > 0:
                            ow_gt_iou_list.append(ow_pair_b.max(dim=1).values)
                        else:
                            ow_gt_iou_list.append(ow_pair_b.new_zeros((0,)))
                    else:
                        ow_gt_iou_list.append(None)
                    ow_indices.append((unknown_indices_batchi_a, unknown_indices_batchi_b))

        # ==================================================
        # 构建unknown_targets，确保与unknown_labels一一对应
        unknown_targets = []
        for i, unknown_label in enumerate(unknown_labels):
            ow_gt_iou = ow_gt_iou_list[i]
            _dev = targets[i]['labels'].device
            if len(unknown_label) == 0:
                max_prob = torch.empty(0, device=_dev, dtype=out_prob.dtype)
                max_prob_class = torch.empty(0, device=_dev, dtype=torch.long)
            else:
                q_idx = torch.as_tensor(
                    unknown_label, device=out_prob.device, dtype=torch.long
                )
                src_prob_rows = out_prob[i][q_idx]
                # 仅在当前「已知类」维度上取 top-1：下标区间 [0, prev+cur)，与 TEST 中 introduced 计数一致
                num_known = int(
                    self.cfg.TEST.PREV_INTRODUCED_CLS + self.cfg.TEST.CUR_INTRODUCED_CLS
                )
                num_known = min(num_known, src_prob_rows.shape[-1])
                if num_known <= 0:
                    max_prob = torch.zeros(
                        src_prob_rows.shape[0],
                        device=src_prob_rows.device,
                        dtype=src_prob_rows.dtype,
                    )
                    max_prob_class = torch.full(
                        (src_prob_rows.shape[0],),
                        -1,
                        device=src_prob_rows.device,
                        dtype=torch.long,
                    )
                else:
                    max_prob, max_prob_class = src_prob_rows[:, :num_known].max(
                        dim=-1
                    )
                max_prob = max_prob.to(_dev)
                max_prob_class = max_prob_class.to(_dev)

                # Visualize low ow_gt_iou unknown preds with labels:
                # max_prob_class:max_prob and attr_name:attri_sim_prob
                try:
                    if (
                        ow_gt_iou is not None
                        and torch.is_tensor(ow_gt_iou)
                        and ow_gt_iou.numel() == max_prob.numel()
                        and images is not None
                        and self.viz_count < self.max_viz_count
                    ):
                        thr = float(os.getenv("OW_GT_IOU_VIZ_THR", "0.2"))
                        low_mask = ow_gt_iou.to(device=_dev, dtype=max_prob.dtype) < thr
                        if low_mask.any():
                            # Predicted boxes in absolute xyxy for these unknown queries
                            q_low = q_idx.to(_dev)[low_mask]
                            boxes_low = out_bbox[i].to(_dev)[q_low]
                            mp_low = max_prob[low_mask]
                            mpc_low = max_prob_class[low_mask]
                            # Attr info aligned with unknown_label order
                            attr_prob_all = unknown_attr_soft_list[i]
                            attr_best_all = unknown_attr_best_cls_idx_list[i]
                            if torch.is_tensor(attr_prob_all) and torch.is_tensor(attr_best_all):
                                ap_low = attr_prob_all.to(_dev)[low_mask]
                                ab_low = attr_best_all.to(_dev)[low_mask]
                            else:
                                ap_low = mp_low
                                ab_low = mpc_low

                            # self._visualize_low_ow_iou_unknown_preds(
                            #     images=images,
                            #     batch_idx=i,
                            #     boxes_xyxy=boxes_low,
                            #     max_prob_class=mpc_low,
                            #     max_prob=mp_low,
                            #     attr_best_idx=ab_low,
                            #     attr_prob=ap_low,
                            #     attr_categories=tq_categories,
                            #     query_indices=q_low,
                            #     ow_gt_iou=ow_gt_iou.to(_dev)[low_mask],
                            # )
                except Exception:
                    pass

            if len(unknown_label) == 0:
                # 如果没有unknown label，创建空的target结构
                unknown_target = {
                    'labels': torch.tensor([], dtype=torch.long, device=targets[i]['labels'].device),
                    'boxes': torch.empty((0, 4), dtype=torch.float32, device=targets[i]['labels'].device),
                    'image_size_xyxy': targets[i]['image_size_xyxy'],
                    'boxes_xyxy': torch.empty((0, 4), dtype=torch.float32, device=targets[i]['labels'].device),
                    'image_size_xyxy_tgt': torch.empty((0, 4), dtype=torch.float32, device=targets[i]['labels'].device),
                    'area': torch.empty((0, 1), dtype=torch.float32, device=targets[i]['labels'].device),
                    'attr_soft_sim': unknown_attr_soft_list[i],
                    'attr_best_cls_idx': unknown_attr_best_cls_idx_list[i],
                    'ow_gt_iou': ow_gt_iou,
                    'max_prob': max_prob,
                    'max_prob_class': max_prob_class,
                }
            else:
                # 为每个unknown_label创建对应的target，优先使用匹配好的SAM bbox
                unity_label = [self.cfg.MODEL.NUM_CLASSES-1] * len(unknown_label)
                image_size_xyxy = targets[i]['image_size_xyxy']
                
                # 检查是否有匹配的SAM box信息
                sam_boxes_xyxy = targets[i].get('sam_boxes_xyxy', None)
                matched_sam_boxes = []
                matched_sam_indices = []
                
                # 优先使用SimOTA匹配信息，直接用unknown_label索引对应的SAM box
                if 'simota_sam_gt_indices' in targets[i] and 'simota_selected_query' in targets[i] and sam_boxes_xyxy is not None:
                    simota_selected_query = targets[i]['simota_selected_query']  # [num_queries] bool
                    simota_sam_gt_indices = targets[i]['simota_sam_gt_indices']  # [num_selected_queries] SAM box indices
                    
                    # 获取所有被选中的query索引，建立query_idx到sam_gt_idx的映射
                    selected_query_indices = torch.where(simota_selected_query)[0]  # [num_selected_queries]
                    
                    # 直接用unknown_label中的query索引查找对应的SAM box
                    for pred_idx in unknown_label:
                        if pred_idx < len(simota_selected_query) and simota_selected_query[pred_idx]:
                            # 找到pred_idx在selected_query_indices中的位置
                            pos_in_selected = (selected_query_indices == pred_idx).nonzero(as_tuple=True)[0]
                            if len(pos_in_selected) > 0 and pos_in_selected[0] < len(simota_sam_gt_indices):
                                sam_idx = simota_sam_gt_indices[pos_in_selected[0]].item()
                                if sam_idx < len(sam_boxes_xyxy):
                                    matched_sam_boxes.append(sam_boxes_xyxy[sam_idx])
                                    matched_sam_indices.append(pred_idx)
                
                # 如果没有SimOTA匹配，尝试使用high_iou匹配信息
                if len(matched_sam_boxes) == 0 and 'high_iou_pred_indices' in targets[i] and 'high_iou_sam_indices' in targets[i] and sam_boxes_xyxy is not None:
                    high_iou_pred_indices = targets[i]['high_iou_pred_indices']
                    high_iou_sam_indices = targets[i]['high_iou_sam_indices']
                    
                    # 创建pred_idx到sam_idx的映射
                    for pred_idx in unknown_label:
                        pred_mask = (high_iou_pred_indices == pred_idx)
                        if pred_mask.any():
                            sam_idx = high_iou_sam_indices[pred_mask.nonzero(as_tuple=True)[0][0]].item()
                            if sam_idx < len(sam_boxes_xyxy):
                                matched_sam_boxes.append(sam_boxes_xyxy[sam_idx])
                                matched_sam_indices.append(pred_idx)
                
                # 使用匹配的SAM box或unity box
                if len(matched_sam_boxes) > 0:
                    # 使用匹配的SAM boxes
                    sam_boxes_xyxy_tensor = torch.stack(matched_sam_boxes)  # [num_matched, 4]
                    
                    # 转换为CXCYWH格式并归一化
                    sam_boxes_cxcywh = box_ops.box_xyxy_to_cxcywh(sam_boxes_xyxy_tensor)
                    sam_boxes_cxcywh = sam_boxes_cxcywh / image_size_xyxy
                    
                    # 计算area
                    sam_areas = (sam_boxes_xyxy_tensor[:, 2] - sam_boxes_xyxy_tensor[:, 0]) * \
                               (sam_boxes_xyxy_tensor[:, 3] - sam_boxes_xyxy_tensor[:, 1])
                    
                    # 对于没有匹配SAM box的unknown_label，使用unity box
                    num_unmatched = len(unknown_label) - len(matched_sam_boxes)
                    if num_unmatched > 0:
                        unity_boxes_xyxy = image_size_xyxy.unsqueeze(0)
                        unity_boxes_cxcywh = box_ops.box_xyxy_to_cxcywh(unity_boxes_xyxy)
                        unity_boxes_cxcywh = unity_boxes_cxcywh / image_size_xyxy
                        unity_area_value = (image_size_xyxy[2] - image_size_xyxy[0]) * (image_size_xyxy[3] - image_size_xyxy[1])
                        unity_area = unity_area_value.unsqueeze(0).unsqueeze(0).repeat(num_unmatched, 1)
                        
                        # 合并SAM boxes和unity boxes
                        sam_boxes_cxcywh = torch.cat([sam_boxes_cxcywh, unity_boxes_cxcywh.repeat(num_unmatched, 1)], dim=0)
                        sam_boxes_xyxy_tensor = torch.cat([sam_boxes_xyxy_tensor, unity_boxes_xyxy.repeat(num_unmatched, 1)], dim=0)
                        sam_areas = torch.cat([sam_areas.unsqueeze(1), unity_area], dim=0)
                    
                    unknown_target = {
                        'labels': torch.tensor(unity_label, dtype=torch.long, device=targets[i]['labels'].device),
                        'boxes': sam_boxes_cxcywh,  # [len(unknown_label), 4]
                        'image_size_xyxy': image_size_xyxy,
                        'boxes_xyxy': sam_boxes_xyxy_tensor,  # [len(unknown_label), 4]
                        'image_size_xyxy_tgt': image_size_xyxy.unsqueeze(0).repeat(len(unknown_label), 1),  # [len(unknown_label), 4]
                        'area': sam_areas.unsqueeze(1) if sam_areas.dim() == 1 else sam_areas,  # [len(unknown_label), 1]
                        'attr_soft_sim': unknown_attr_soft_list[i],
                        'attr_best_cls_idx': unknown_attr_best_cls_idx_list[i],
                        'ow_gt_iou': ow_gt_iou,
                        'max_prob': max_prob,
                        'max_prob_class': max_prob_class,
                    }
                else:
                    # 没有匹配的SAM box，使用unity box
                    unity_boxes_xyxy = image_size_xyxy.unsqueeze(0)  # [1, 4] -> [w, h, w, h]
                    
                    # 转换为CXCYWH格式并归一化
                    unity_boxes_cxcywh = box_ops.box_xyxy_to_cxcywh(unity_boxes_xyxy)
                    unity_boxes_cxcywh = unity_boxes_cxcywh / image_size_xyxy
                    
                    # 计算area
                    unity_area_value = (image_size_xyxy[2] - image_size_xyxy[0]) * (image_size_xyxy[3] - image_size_xyxy[1])
                    unity_area = unity_area_value.unsqueeze(0).unsqueeze(0).repeat(len(unknown_label), 1)  # [len(unknown_label), 1]
                    
                    unknown_target = {
                        'labels': torch.tensor(unity_label, dtype=torch.long, device=targets[i]['labels'].device),
                        'boxes': unity_boxes_cxcywh.repeat(len(unknown_label), 1),  # [len(unknown_label), 4]
                        'image_size_xyxy': image_size_xyxy,
                        'boxes_xyxy': unity_boxes_xyxy.repeat(len(unknown_label), 1),  # [len(unknown_label), 4]
                        'image_size_xyxy_tgt': image_size_xyxy.unsqueeze(0).repeat(len(unknown_label), 1),  # [len(unknown_label), 4]
                        'area': unity_area,  # [len(unknown_label), 1]
                        'attr_soft_sim': unknown_attr_soft_list[i],
                        'attr_best_cls_idx': unknown_attr_best_cls_idx_list[i],
                        'ow_gt_iou': ow_gt_iou,
                        'max_prob': max_prob,
                        'max_prob_class': max_prob_class,
                    }
            
            unknown_targets.append(unknown_target)
        return indices, matched_ids, ow_indices, unknown_targets

    def get_in_boxes_info(self, boxes, target_gts, expanded_strides):
        xy_target_gts = box_cxcywh_to_xyxy(target_gts)  # (x1, y1, x2, y2)

        anchor_center_x = boxes[:, 0].unsqueeze(1)
        anchor_center_y = boxes[:, 1].unsqueeze(1)

        # whether the center of each anchor is inside a gt box
        b_l = anchor_center_x > xy_target_gts[:, 0].unsqueeze(0)
        b_r = anchor_center_x < xy_target_gts[:, 2].unsqueeze(0)
        b_t = anchor_center_y > xy_target_gts[:, 1].unsqueeze(0)
        b_b = anchor_center_y < xy_target_gts[:, 3].unsqueeze(0)
        # (b_l.long()+b_r.long()+b_t.long()+b_b.long())==4 [300,num_gt] ,
        is_in_boxes = ((b_l.long() + b_r.long() + b_t.long() + b_b.long()) == 4)
        is_in_boxes_all = is_in_boxes.sum(1) > 0  # [num_query]
        # in fixed center
        center_radius = 2.5
        # Modified to self-adapted sampling --- the center size depends on the size of the gt boxes
        # https://github.com/dulucas/UVO_Challenge/blob/main/Track1/detection/mmdet/core/bbox/assigners/rpn_sim_ota_assigner.py#L212
        b_l = anchor_center_x > (
                    target_gts[:, 0] - (center_radius * (xy_target_gts[:, 2] - xy_target_gts[:, 0]))).unsqueeze(0)
        b_r = anchor_center_x < (
                    target_gts[:, 0] + (center_radius * (xy_target_gts[:, 2] - xy_target_gts[:, 0]))).unsqueeze(0)
        b_t = anchor_center_y > (
                    target_gts[:, 1] - (center_radius * (xy_target_gts[:, 3] - xy_target_gts[:, 1]))).unsqueeze(0)
        b_b = anchor_center_y < (
                    target_gts[:, 1] + (center_radius * (xy_target_gts[:, 3] - xy_target_gts[:, 1]))).unsqueeze(0)

        is_in_centers = ((b_l.long() + b_r.long() + b_t.long() + b_b.long()) == 4)
        is_in_centers_all = is_in_centers.sum(1) > 0

        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all
        is_in_boxes_and_center = (is_in_boxes & is_in_centers)

        return is_in_boxes_anchor, is_in_boxes_and_center

    def dynamic_k_matching(self, cost, pair_wise_ious, num_gt):
        matching_matrix = torch.zeros_like(cost)  # [300,num_gt]
        ious_in_boxes_matrix = pair_wise_ious
        n_candidate_k = self.ota_k

        # Take the sum of the predicted value and the top 10 iou of gt with the largest iou as dynamic_k
        topk_ious, _ = torch.topk(ious_in_boxes_matrix, n_candidate_k, dim=0)
        dynamic_ks = torch.clamp(topk_ious.sum(0).int(), min=1)

        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(cost[:, gt_idx], k=dynamic_ks[gt_idx].item(), largest=False)
            matching_matrix[:, gt_idx][pos_idx] = 1.0

        del topk_ious, dynamic_ks, pos_idx

        anchor_matching_gt = matching_matrix.sum(1)

        if (anchor_matching_gt > 1).sum() > 0:
            _, cost_argmin = torch.min(cost[anchor_matching_gt > 1], dim=1)
            matching_matrix[anchor_matching_gt > 1] *= 0
            matching_matrix[anchor_matching_gt > 1, cost_argmin,] = 1

        while (matching_matrix.sum(0) == 0).any():
            num_zero_gt = (matching_matrix.sum(0) == 0).sum()
            matched_query_id = matching_matrix.sum(1) > 0
            cost[matched_query_id] += 100000.0
            unmatch_id = torch.nonzero(matching_matrix.sum(0) == 0, as_tuple=False).squeeze(1)
            for gt_idx in unmatch_id:
                pos_idx = torch.argmin(cost[:, gt_idx])
                matching_matrix[:, gt_idx][pos_idx] = 1.0
            if (matching_matrix.sum(1) > 1).sum() > 0:  # If a query matches more than one gt
                _, cost_argmin = torch.min(cost[anchor_matching_gt > 1],
                                           dim=1)  # find gt for these queries with minimal cost
                matching_matrix[anchor_matching_gt > 1] *= 0  # reset mapping relationship
                matching_matrix[anchor_matching_gt > 1, cost_argmin,] = 1  # keep gt with minimal cost

        assert not (matching_matrix.sum(0) == 0).any()
        selected_query = matching_matrix.sum(1) > 0
        gt_indices = matching_matrix[selected_query].max(1)[1]
        assert selected_query.sum() == len(gt_indices)

        cost[matching_matrix == 0] = cost[matching_matrix == 0] + float('inf')
        matched_query_id = torch.min(cost, dim=0)[1]

        return (selected_query, gt_indices), matched_query_id

    def _visualize_targets_bbox(self, images, batch_idx, target):
        """可视化targets中的bbox
        
        Args:
            images: ImageList对象，包含图像tensor和尺寸信息
            batch_idx: batch索引
            target: 单个target字典，包含labels, boxes_xyxy等信息
        """
        try:
            # 限制可视化数量
            if not hasattr(self, '_viz_targets_count'):
                self._viz_targets_count = 0
            if self._viz_targets_count >= 20:  # 只可视化前20个
                return
            self._viz_targets_count += 1
            
            # 创建输出目录
            output_dir = "targets_bbox_visualization"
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
            
            # 反归一化图像
            device = img_tensor.device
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
            
            # 裁剪到实际尺寸
            if hasattr(images, 'image_sizes') and batch_idx < len(images.image_sizes):
                img = img[:aug_h, :aug_w]
            
            # 获取targets中的bbox
            if 'boxes_xyxy' in target and target['boxes_xyxy'].numel() > 0:
                boxes_xyxy = target['boxes_xyxy'].cpu().numpy()
                labels = target.get('labels', None)
                # 获取prev_introduced_cls，用于判断是否为old类别（0-19）
                prev_introduced_cls = self.cfg.TEST.PREV_INTRODUCED_CLS
                
                for idx, box in enumerate(boxes_xyxy):
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    # 确保坐标在图像范围内
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(aug_w, x2), min(aug_h, y2)
                    
                    # 判断类别索引，0-19用红色，其他用绿色
                    label_idx = None
                    if labels is not None and idx < len(labels):
                        label_idx = labels[idx].item()
                        # 如果类别索引在0-19范围内，用红色bbox
                        if label_idx < prev_introduced_cls:
                            bbox_color = (0, 0, 255)  # 红色
                            text_color = (0, 0, 255)  # 红色文字
                        else:
                            bbox_color = (0, 255, 0)  # 绿色
                            text_color = (0, 255, 0)  # 绿色文字
                    else:
                        # 如果没有label信息，默认用绿色
                        bbox_color = (0, 255, 0)  # 绿色
                        text_color = (0, 255, 0)  # 绿色文字
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), bbox_color, 2)
                    label_text = f"Tgt{idx}"
                    if label_idx is not None:
                        # 获取类别英文名称
                        if hasattr(self, 'class_names') and self.class_names and label_idx < len(self.class_names):
                            class_name = self.class_names[label_idx]
                            label_text += f": {class_name}"
                        else:
                            label_text += f": {label_idx}"
                    cv2.putText(img, label_text, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            
            # 添加信息文本
            num_boxes = len(target['boxes_xyxy']) if 'boxes_xyxy' in target and target['boxes_xyxy'].numel() > 0 else 0
            info_text = [
                f"Image size: {aug_w}x{aug_h}",
                f"Target boxes: {num_boxes}",
                f"Batch idx: {batch_idx}"
            ]
            y_offset = 20
            for text in info_text:
                cv2.putText(img, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 20
            
            # 保存图像
            output_path = os.path.join(output_dir, f"batch_{batch_idx}_targets_bbox.png")
            cv2.imwrite(output_path, img)
            print(f"✅ Saved targets bbox visualization to {output_path}")
            
        except Exception as e:
            print(f"⚠️ Error in _visualize_targets_bbox: {e}")

    def _visualize_bbox_replacement(self, images, batch_idx, old_box, sam_box, img_w, img_h, old_label=None):
        """可视化 bbox 替换：将替换前的 old_box 和替换后的 SAM box 绘制在图像上
        
        Args:
            images: ImageList 对象，包含图像 tensor 和尺寸信息
            batch_idx: batch 索引
            old_box: 替换前的 old_box [4] (x1, y1, x2, y2) 绝对坐标
            sam_box: 替换后的 SAM box [4] (x1, y1, x2, y2) 绝对坐标
            img_w: 图像宽度
            img_h: 图像高度
            old_label: old_box 对应的类别索引（可选）
        """
        try:
            # 创建输出目录
            output_dir = "bbox_replacement_visualization"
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
            
            # 将 bbox 坐标从原始图像尺寸映射到增强后的图像尺寸
            scale_x = aug_w / img_w if img_w > 0 else 1.0
            scale_y = aug_h / img_h if img_h > 0 else 1.0
            old_box = old_box.copy()
            sam_box = sam_box.copy()
            old_box[[0, 2]] *= scale_x
            old_box[[1, 3]] *= scale_y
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
            
            # 绘制替换前的 old_box（红色）
            x1_old, y1_old, x2_old, y2_old = old_box.astype(int)
            x1_old = max(0, min(x1_old, actual_w-1))
            y1_old = max(0, min(y1_old, actual_h-1))
            x2_old = max(x1_old+1, min(x2_old, actual_w))
            y2_old = max(y1_old+1, min(y2_old, actual_h))
            cv2.rectangle(img, (x1_old, y1_old), (x2_old, y2_old), (0, 0, 255), 2)  # 红色
            
            # 添加 old_box 的类别名称标签
            label_text = "Old Box"
            if old_label is not None and old_label < len(self.class_names):
                class_name = self.class_names[old_label]
                label_text = f"Old: {class_name}"
            
            # 计算文本大小以确定背景框
            (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            # 绘制文本背景（白色半透明）
            cv2.rectangle(img, (x1_old, y1_old - text_height - baseline - 5), 
                         (x1_old + text_width, y1_old), (255, 255, 255), -1)
            # 绘制文本
            cv2.putText(img, label_text, (x1_old, y1_old - baseline - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 绘制替换后的 SAM box（绿色）
            x1_sam, y1_sam, x2_sam, y2_sam = sam_box.astype(int)
            x1_sam = max(0, min(x1_sam, actual_w-1))
            y1_sam = max(0, min(y1_sam, actual_h-1))
            x2_sam = max(x1_sam+1, min(x2_sam, actual_w))
            y2_sam = max(y1_sam+1, min(y2_sam, actual_h))
            cv2.rectangle(img, (x1_sam, y1_sam), (x2_sam, y2_sam), (0, 255, 0), 2)  # 绿色
            cv2.putText(img, "SAM Box", (x1_sam, y1_sam-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 保存可视化结果
            output_path = os.path.join(output_dir, f"replacement_{self.viz_count:04d}.jpg")
            cv2.imwrite(output_path, img)
            
        except Exception as e:
            # 如果可视化失败，不影响训练
            pass

    def _visualize_score_components(
        self,
        *,
        images,
        batch_idx: int,
        boxes_xyxy: torch.Tensor,
        keep_mask: torch.Tensor,
        iou_comp: torch.Tensor,
        obj_comp: torch.Tensor,
        text_comp: torch.Tensor,
        final_score: torch.Tensor,
        text_cls_idx: torch.Tensor = None,
        vis_categories=None,
        sam_boxes_xyxy: torch.Tensor = None,
        matched_sam_idx: torch.Tensor = None,
        query_indices: torch.Tensor = None,
        group_best_attr_map=None,
        best_attr_map=None,
        group_attr_detail_map=None,
        max_each: int = 3,
    ):
        """Show kept (green) and dropped (red) boxes; optional per-group attr + temp-softmax prob."""
        try:
            if not hasattr(images, "tensor") or not hasattr(images, "image_sizes"):
                return
            if boxes_xyxy is None or (not torch.is_tensor(boxes_xyxy)) or boxes_xyxy.numel() == 0:
                return

            img_tensor = images.tensor[batch_idx]
            aug_h, aug_w = images.image_sizes[batch_idx]
            device = img_tensor.device
            pixel_mean = self.pixel_mean.to(device)
            pixel_std = self.pixel_std.to(device)
            if pixel_mean.dim() != 3:
                pixel_mean = pixel_mean.view(3, 1, 1)
            if pixel_std.dim() != 3:
                pixel_std = pixel_std.view(3, 1, 1)
            with torch.no_grad():
                img_tensor_denorm = img_tensor * pixel_std + pixel_mean
            img_np = img_tensor_denorm.detach().cpu().numpy()
            if img_np.shape[0] != 3:
                return
            img_np = img_np.transpose(1, 2, 0)
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(np.ascontiguousarray(img_np), cv2.COLOR_RGB2BGR)
            img = img[:aug_h, :aug_w]

            boxes = boxes_xyxy.detach().cpu()
            keep_mask = keep_mask.detach().cpu().bool()
            iou_comp = iou_comp.detach().cpu()
            obj_comp = obj_comp.detach().cpu()
            text_comp = text_comp.detach().cpu()
            final_score = final_score.detach().cpu()
            text_cls_idx = text_cls_idx.detach().cpu() if torch.is_tensor(text_cls_idx) else None
            sam_boxes_xyxy = sam_boxes_xyxy.detach().cpu() if torch.is_tensor(sam_boxes_xyxy) else None
            matched_sam_idx = matched_sam_idx.detach().cpu() if torch.is_tensor(matched_sam_idx) else None
            query_indices = query_indices.detach().cpu() if torch.is_tensor(query_indices) else None

            keep_idx = torch.where(keep_mask)[0][:max_each]
            drop_idx = torch.where(~keep_mask)[0][:max_each]

            font = cv2.FONT_HERSHEY_SIMPLEX
            fs = float(os.getenv("TQ_VIS_FONT_SCALE", "0.38"))
            thk = int(os.getenv("TQ_VIS_FONT_THICK", "1"))
            line_gap = int(os.getenv("TQ_VIS_LINE_GAP", "4"))

            def _ensure_bottom_space(cur_img, need_bottom_y):
                """Pad image bottom with white so labels are never clipped vertically."""
                nonlocal aug_h
                h = cur_img.shape[0]
                if need_bottom_y < h:
                    return cur_img
                pad = int(need_bottom_y - h + line_gap + 2)
                out = np.pad(
                    cur_img,
                    ((0, pad), (0, 0), (0, 0)),
                    mode="constant",
                    constant_values=255,
                )
                aug_h = out.shape[0]
                return out

            def _split_line_to_width(text: str, max_px: int):
                """Split one logical line into multiple draw lines that fit max_px width."""
                if not text:
                    return []
                (tw, _), _ = cv2.getTextSize(text, font, fs, thk)
                if tw <= max_px:
                    return [text]
                # Greedy split by characters
                lines = []
                buf = ""
                for ch in text:
                    test = buf + ch
                    (tw2, _), _ = cv2.getTextSize(test, font, fs, thk)
                    if tw2 <= max_px or not buf:
                        buf = test
                    else:
                        lines.append(buf)
                        buf = ch
                if buf:
                    lines.append(buf)
                return lines

            def _draw_dashed_rect(_img, x1, y1, x2, y2, color, thickness=1, dash=6):
                for x in range(x1, x2, dash * 2):
                    x_end = min(x + dash, x2)
                    cv2.line(_img, (x, y1), (x_end, y1), color, thickness)
                    cv2.line(_img, (x, y2), (x_end, y2), color, thickness)
                for y in range(y1, y2, dash * 2):
                    y_end = min(y + dash, y2)
                    cv2.line(_img, (x1, y), (x1, y_end), color, thickness)
                    cv2.line(_img, (x2, y), (x2, y_end), color, thickness)

            def _draw(i, color):
                nonlocal img, aug_h
                x1, y1, x2, y2 = boxes[i].tolist()
                x1 = int(max(0, min(aug_w - 1, x1)))
                y1 = int(max(0, min(aug_h - 1, y1)))
                x2 = int(max(0, min(aug_w - 1, x2)))
                y2 = int(max(0, min(aug_h - 1, y2)))
                if x2 <= x1 or y2 <= y1:
                    return
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                qid = None
                if query_indices is not None and i < query_indices.numel():
                    qid = int(query_indices[i].item())

                detail = None
                if qid is not None and isinstance(group_attr_detail_map, dict):
                    detail = group_attr_detail_map.get(qid, None)

                if isinstance(detail, dict) and len(detail) > 0:
                    # One line per group: G{id}: name  p=prob (temperature-softmax)
                    max_text_w = max(40, aug_w - x1 - 6)
                    all_draw_lines = []
                    for gid in sorted(detail.keys()):
                        ent = detail.get(gid, None)
                        if not isinstance(ent, dict):
                            continue
                        name = str(ent.get("name", "?"))
                        prob = float(ent.get("prob", 0.0))
                        logical = f"G{int(gid)}: {name}  p={prob:.4f}"
                        for sub in _split_line_to_width(logical, max_text_w):
                            all_draw_lines.append(sub)

                    y_cursor = int(y2) + 4
                    for ln in all_draw_lines:
                        (_, th), bl = cv2.getTextSize(ln, font, fs, thk)
                        y_cursor += th
                        need_bottom = y_cursor + bl + 2
                        img = _ensure_bottom_space(img, need_bottom)
                        cv2.putText(img, ln, (x1, y_cursor), font, fs, color, thk, cv2.LINE_AA)
                        y_cursor += bl + line_gap
                else:
                    cls_name = "cls?"
                    if text_cls_idx is not None:
                        cls_id = int(text_cls_idx[i].item())
                        if isinstance(vis_categories, (list, tuple)) and 0 <= cls_id < len(vis_categories):
                            cls_name = str(vis_categories[cls_id])
                        else:
                            cls_name = f"cls{cls_id}"
                    best_attr_txt = None
                    if qid is not None and isinstance(best_attr_map, dict):
                        best_attr_txt = best_attr_map.get(qid, None)
                    gtxt = ""
                    if qid is not None and isinstance(group_best_attr_map, dict):
                        gmap = group_best_attr_map.get(qid, None)
                        if isinstance(gmap, dict) and len(gmap) > 0:
                            parts = []
                            for gid in sorted(gmap.keys()):
                                parts.append(f"G{gid}:{gmap[gid]}")
                            if parts:
                                gtxt = " | " + "; ".join(parts)
                    label = (
                        f"I:{float(iou_comp[i]):.2f} "
                        f"O:{float(obj_comp[i]):.2f} "
                        f"Tavg:{float(text_comp[i]):.2f}({cls_name}) "
                        f"S:{float(final_score[i]):.2f}"
                    )
                    (_, th), bl = cv2.getTextSize(label, font, fs, thk)
                    line_h = th + bl + line_gap
                    y_top = max(line_h, y1) - 2
                    img = _ensure_bottom_space(img, y_top)
                    cv2.putText(img, label, (x1, y_top), font, fs, color, thk, cv2.LINE_AA)
                    if best_attr_txt:
                        y2t = y_top + line_h
                        img = _ensure_bottom_space(img, y2t + line_h)
                        cv2.putText(
                            img,
                            f"Best:{best_attr_txt}{gtxt}",
                            (x1, y2t),
                            font,
                            fs * 0.95,
                            color,
                            thk,
                            cv2.LINE_AA,
                        )

                # Optional dashed SAM (skip if same box as main draw)
                if sam_boxes_xyxy is not None and matched_sam_idx is not None and i < matched_sam_idx.numel():
                    sidx = int(matched_sam_idx[i].item())
                    if 0 <= sidx < sam_boxes_xyxy.shape[0]:
                        sx1, sy1, sx2, sy2 = sam_boxes_xyxy[sidx].tolist()
                        sx1 = int(max(0, min(aug_w - 1, sx1)))
                        sy1 = int(max(0, min(aug_h - 1, sy1)))
                        sx2 = int(max(0, min(aug_w - 1, sx2)))
                        sy2 = int(max(0, min(aug_h - 1, sy2)))
                        same = abs(sx1 - x1) < 2 and abs(sy1 - y1) < 2 and abs(sx2 - x2) < 2 and abs(sy2 - y2) < 2
                        if (not same) and sx2 > sx1 and sy2 > sy1:
                            _draw_dashed_rect(img, sx1, sy1, sx2, sy2, color, thickness=1, dash=5)

            for i in keep_idx.tolist():
                _draw(i, (0, 255, 0))
            for i in drop_idx.tolist():
                _draw(i, (0, 0, 255))

            out_dir = os.getenv("TQ_VIS_SCORE_OUTDIR", "ow_score_components")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"batch{batch_idx}_iter{getattr(self, 'iter', 0)}.png")
            cv2.imwrite(out_path, img)
        except Exception:
            return
