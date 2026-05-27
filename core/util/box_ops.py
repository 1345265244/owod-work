import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    # 修复无效的边界框（确保 x2 >= x1 且 y2 >= y1）
    boxes1 = boxes1.clone()
    boxes2 = boxes2.clone()
    invalid_x1 = boxes1[:, 2] < boxes1[:, 0]
    invalid_y1 = boxes1[:, 3] < boxes1[:, 1]
    if invalid_x1.any():
        boxes1[invalid_x1, 0], boxes1[invalid_x1, 2] = boxes1[invalid_x1, 2], boxes1[invalid_x1, 0]
    if invalid_y1.any():
        boxes1[invalid_y1, 1], boxes1[invalid_y1, 3] = boxes1[invalid_y1, 3], boxes1[invalid_y1, 1]
    invalid_x2 = boxes2[:, 2] < boxes2[:, 0]
    invalid_y2 = boxes2[:, 3] < boxes2[:, 1]
    if invalid_x2.any():
        boxes2[invalid_x2, 0], boxes2[invalid_x2, 2] = boxes2[invalid_x2, 2], boxes2[invalid_x2, 0]
    if invalid_y2.any():
        boxes2[invalid_y2, 1], boxes2[invalid_y2, 3] = boxes2[invalid_y2, 3], boxes2[invalid_y2, 1]
    
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    # 避免除以零：如果 area 为 0，则 giou = iou - 1（最坏情况）
    # 添加小的 epsilon 避免数值不稳定
    area = area.clamp(min=1e-6)
    return iou - (area - union) / area


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)


def box_iop(boxes1, boxes2):
    """
    Calculate IoP (Intersection over Proposal) between two sets of boxes.
    IoP = (boxes1 ∩ boxes2) / boxes1
    
    Args:
        boxes1: Tensor of shape (N, 4) in [x0, y0, x1, y1] format
        boxes2: Tensor of shape (M, 4) in [x0, y0, x1, y1] format
    
    Returns:
        Tensor of shape (N, M) with IoP values
    """
    # Calculate areas of boxes1
    area1 = box_area(boxes1)  # [N]
    
    # Calculate intersection
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]
    
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]
    
    # Calculate IoP = intersection / area1
    # Add small epsilon to avoid division by zero
    iop = inter / (area1[:, None] + 1e-8)
    
    return iop


def box_area_ratio(boxes1, boxes2):
    """
    Calculate area ratio: (boxes1 ∩ boxes2) / boxes2
    This measures how much of boxes2 is covered by boxes1.
    
    Args:
        boxes1: Tensor of shape (N, 4) in [x0, y0, x1, y1] format
        boxes2: Tensor of shape (M, 4) in [x0, y0, x1, y1] format
    
    Returns:
        Tensor of shape (N, M) with area ratio values
    """
    # Calculate areas of boxes2
    area2 = box_area(boxes2)  # [M]
    
    # Calculate intersection
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]
    
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]
    
    # Calculate area ratio = intersection / area2
    # Add small epsilon to avoid division by zero
    area_ratio = inter / (area2[None, :] + 1e-8)
    
    return area_ratio
