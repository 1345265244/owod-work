import os
from typing import Optional, List

import torch
import numpy as np
from PIL import Image, ImageDraw
import torch.nn.functional as F


class ClipRefiner:
    """
    封装 CLIP 相关逻辑：
    - 从 cfg / Metadata 里拿当前任务的类别名，构造文本特征
    - 把预测的 bbox 裁成 patch，送进 CLIP image encoder
    - 根据公式 a*(1-c) + b*c 融合原来的 box_logits 与 CLIP 的概率
    """

    def __init__(
        self,
        clip_model,
        clip_preprocess,
        text_features: torch.Tensor,
        device: torch.device,
        fusion_weight: float = 0.5,
        class_names: Optional[List[str]] = None,
        allowed_indices: Optional[List[int]] = None,
    ):
        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        # 文本特征只为“当前 task 的标签类别”计算，shape: (num_allowed, D)
        self.text_features = text_features
        self.device = device
        self.fusion_weight = float(fusion_weight)
        # 温度系数：>1 会让分布更尖锐
        self.temperature: float =  getattr(getattr(clip_model, "_cfg", None), "CLIP_TEMPERATURE", 400.0) if False else 20.0
        # 只保存当前 task 相关的类别名（与 text_features 一一对应）
        self.class_names: Optional[List[str]] = class_names
        # 对应到完整类别空间中的下标，例如 [0, 1, ..., prev+cur-1]
        self.allowed_indices: Optional[List[int]] = allowed_indices

    @classmethod
    def from_cfg(cls, cfg, device) -> Optional["ClipRefiner"]:
        """
        根据 cfg 构建一个 ClipRefiner。
        若任一步失败（例如没装 clip 包 / 没有 thing_classes），返回 None。
        """
        try:
            import clip  # type: ignore
            from detectron2.data import MetadataCatalog
        except Exception:
            return None

        try:
            model_name = getattr(cfg.MODEL, "CLIP_MODEL_NAME", "ViT-B/32")
            clip_model, clip_preprocess = clip.load(model_name, device=device)
            clip_model.eval()

            dataset_names: List[str] = list(getattr(cfg.DATASETS, "TRAIN", []))
            if not dataset_names:
                return None

            meta = MetadataCatalog.get(dataset_names[0])
            all_class_names = list(getattr(meta, "thing_classes", []))
            if not all_class_names:
                return None

            # 只使用“之前所有已知类别 0 ~ prev-1” 作为 CLIP 文本类别
            prev_introduced = int(getattr(cfg.TEST, "PREV_INTRODUCED_CLS", 0))
            if prev_introduced <= 0:
                return None
            allowed_indices = list(range(0, prev_introduced))

            # 防御：不要超过可用类别数
            allowed_indices = [i for i in allowed_indices if i < len(all_class_names)]
            if not allowed_indices:
                return None

            task_class_names = [all_class_names[i] for i in allowed_indices]
            prompts = [f"a photo of a {name}" for name in task_class_names]

            with torch.no_grad():
                text_tokens = clip.tokenize(prompts).to(device)
                text_features = clip_model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            fusion_weight = getattr(cfg.MODEL, "CLIP_FUSION_WEIGHT", 0.5)
            refiner = cls(
                clip_model=clip_model,
                clip_preprocess=clip_preprocess,
                text_features=text_features,
                device=device,
                fusion_weight=fusion_weight,
                class_names=task_class_names,
                allowed_indices=allowed_indices,
            )
            return refiner
        except Exception:
            return None

    @torch.no_grad()
    def refine_scores(
        self,
        scores: torch.Tensor,
        box_pred: torch.Tensor,
        images_tensor: torch.Tensor,
        pixel_mean: torch.Tensor,
        pixel_std: torch.Tensor,
        visualize: bool = False,
        vis_dir: Optional[str] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        使用 CLIP 对 box_logits 做一次修正。

        Args:
            box_logits: (B, N, K) 旧模型输出的分类 logit
            box_pred: (B, N, 4) 旧模型输出的 bbox（x1, y1, x2, y2，绝对坐标）
            images_tensor: (B, 3, H, W) 归一化后的输入图像
            pixel_mean / pixel_std: 用来反归一化得到 0~255 图像

        Returns:
            new_scores: (B, N, K) 融合后的概率分数
        """
        if self.clip_model is None or self.text_features is None:
            return scores

        B, N, K = scores.shape
        new_scores = scores.clone()

        # 若没有限定的类别索引，则不做 refine，避免误用所有类别
        if self.allowed_indices is None:
            return new_scores
        else:
            allowed_indices = self.allowed_indices

        # CLIP preprocess 的 mean 和 std（ImageNet 标准）
        clip_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        clip_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        
        # 确保所有 tensor 在同一个 device 上（多卡适配）
        images_tensor = images_tensor.to(self.device)
        pixel_mean = pixel_mean.to(self.device)
        pixel_std = pixel_std.to(self.device)
        box_pred = box_pred.to(self.device)
        scores = scores.to(self.device)
        new_scores = new_scores.to(self.device)
        if mask is not None:
            mask = mask.to(self.device)
        
        # 反标准化图像到 [0, 1] 范围（CLIP 期望的输入格式）
        # images_tensor 已经是归一化后的，需要反归一化到 [0, 1]
        images_01 = images_tensor * pixel_std + pixel_mean
        images_01 = images_01 / 255.0  # 转为 [0, 1]
        images_01 = images_01.clamp(0.0, 1.0)

        # 收集所有需要处理的 patches 信息
        patch_coords = []  # (batch_idx, proposal_idx, x1, y1, x2, y2)
        batch_proposal_map = []  # 记录每个 patch 对应的 (batch_idx, proposal_idx)

        for b in range(B):
            H, W = images_01.shape[2], images_01.shape[3]
            for n in range(N):
                if mask is not None and not bool(mask[b, n]):
                    continue
                x1, y1, x2, y2 = box_pred[b, n]
                x1 = max(0, min(int(x1.item()), W - 1))
                y1 = max(0, min(int(y1.item()), H - 1))
                x2 = max(x1 + 1, min(int(x2.item()), W))
                y2 = max(y1 + 1, min(int(y2.item()), H))
                if x2 <= x1 or y2 <= y1:
                    continue
                patch_coords.append((b, x1, y1, x2, y2))
                batch_proposal_map.append((b, n))

        if not patch_coords:
            return new_scores

        # 批量裁剪 patches（在 GPU 上）
        patches_list = []
        for b, x1, y1, x2, y2 in patch_coords:
            # 在 GPU 上直接裁剪，避免 CPU-GPU 传输
            patch = images_01[b:b+1, :, y1:y2, x1:x2]  # (1, 3, h, w)
            # Resize to 224x224（CLIP 输入尺寸）
            patch = F.interpolate(patch, size=(224, 224), mode='bilinear', align_corners=False)
            # CLIP normalize: (x - mean) / std
            patch = (patch - clip_mean) / clip_std
            patches_list.append(patch.squeeze(0))  # (3, 224, 224)

        # 批量 encode（一次性处理所有 patches）
        patch_tensor = torch.stack(patches_list)  # (num_patches, 3, 224, 224)
        image_features = self.clip_model.encode_image(patch_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # (num_patches, num_allowed)
        logits = image_features @ self.text_features.t()
        if self.temperature is not None and self.temperature > 0:
            logits = logits * float(self.temperature)
        clip_probs = logits.softmax(dim=-1)

        # 融合分数
        c = float(self.fusion_weight)
        eps = 1e-6
        for i_patch, (b, n) in enumerate(batch_proposal_map):
            a = scores[b, n]
            b_sub = clip_probs[i_patch].to(a.dtype)
            
            b_vec = torch.zeros_like(a)
            b_vec[allowed_indices] = b_sub
            
            fused_prob = a * (1.0 - c) + b_vec * c
            fused_prob = fused_prob.clamp(eps, 1.0 - eps)
            new_scores[b, n] = fused_prob

        # 可视化（仅在需要时执行，避免影响性能）
        if visualize:
            vis_dir = vis_dir or "output/clip_vis"
            os.makedirs(vis_dir, exist_ok=True)
            # 重新处理图像用于可视化（这部分较慢，但只在需要时执行）
            for i_patch, (b, n) in enumerate(batch_proposal_map):
                top_val, top_idx = clip_probs[i_patch].max(dim=-1)
                top_val = float(top_val.cpu().item())
                local_idx = int(top_idx.cpu().item())
                global_idx = (
                    allowed_indices[local_idx]
                    if 0 <= local_idx < len(allowed_indices)
                    else local_idx
                )
                cls_name = (
                    self.class_names[local_idx]
                    if self.class_names is not None
                    and 0 <= local_idx < len(self.class_names)
                    else str(global_idx)
                )
                txt = f"{cls_name}: {top_val:.3f}"

                # 从整图重新裁一份 patch 进行保存（CPU 操作，仅可视化时执行）
                b_orig, x1, y1, x2, y2 = patch_coords[i_patch]
                img_uint8 = (images_01[b_orig] * 255.0).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                H, W = img_uint8.shape[:2]
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(x1 + 1, min(x2, W))
                y2 = max(y1 + 1, min(y2, H))
                crop_img = Image.fromarray(img_uint8[y1:y2, x1:x2]).convert("RGB")
                draw = ImageDraw.Draw(crop_img)
                text_bg_h = 16
                draw.rectangle([0, 0, crop_img.width, text_bg_h], fill=(0, 0, 0))
                draw.text((2, 2), txt, fill=(255, 255, 255))

                save_name = f"b{b}_n{n}_top{global_idx}.png"
                save_path = os.path.join(vis_dir, save_name)
                crop_img.save(save_path)

        return new_scores


