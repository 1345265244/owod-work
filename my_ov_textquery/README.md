## my_ov_textquery

`my_ov_textquery` 是从 OV-DQUO 项目中抽出的 **文本分类器（CLIP Text Encoder / Classifier）** 与 **text-guided query assignment**（`OVDeformableTransformer.text_query_assign`）的可移植封装。

目标：在其它项目中复用同样的配置字段、同样的预训练权重加载方式、同样的 prompt→tokenize→encode 以及 query 分配逻辑。

---

## 1) 你需要复制哪些目录

为了保证行为与源码一致，本模块依赖你已抽出的两个包：

- `my_clip/`：CLIP 文本塔（模板→tokenize→Transformer→text_projection）
- `my_clip_visionbackbone/`：CLIP ResNet 视觉塔（提供 `attn_pool/layer4` 等，供 `sample_feature_rn` 使用）
- `my_ov_textquery/`：本模块

迁移时请把这三个目录 **原样复制** 到新项目根目录（目录名保持一致）。

额外文件：

- `my_clip/bpe_simple_vocab_16e6.txt.gz`（BPE 词表，tokenizer 必需）

---

## 2) 依赖

必需：

- `torch`
- `torchvision`
- `regex`
- `ftfy`

安装示例：

```bash
pip install torch torchvision regex ftfy
```

---

## 3) 快速开始（最小可运行示例）

下面示例展示两件事：

1. **构建并运行 CLIP 文本编码器**（输出 `text_feature`）
2. **调用 TextQueryAssigner**（输出 `classes_ / query_features / query_box`）

### 3.1 构建 classifier & 编码类别文本

```python
from my_ov_textquery import get_default_config, build_classifier
from my_ov_textquery.classifier import encode_text_features

cfg = get_default_config()

classifier = build_classifier(cfg)  # CLIP Text tower，权重加载与源码一致

categories = ["person", "car"]
text_feature = encode_text_features(
    classifier,
    categories,
    add_wildcard=True,          # 对应 OV_DQUO.forward 里 append wildcard
    wildcard=cfg.wildcard,
)
print(text_feature.shape)  # [num_classes(+wildcard), text_dim]
```

### 3.2 调用 TextQueryAssigner（RN 分支）

你需要准备：

- `region_proposals`：unsigmoid 的 boxes，形状 `[B, Nq, 4]`（cxcywh）
- `raw_visual_feats["layer4"]`：一个对象，满足 `.tensors`（`Tensor[B,C,H,W]`）与 `.decompose()[1]` 返回 mask 列表（与 OV-DQUO 的 NestedTensor 一致）
- `backbone`：CLIP ResNet 视觉 backbone（至少需要 `attn_pool` 与 `layer4`，与 OV-DQUO 的 ResNetCLIP 一致）

示意代码（你可用自己项目的 proposal/feature 替换）：

```python
import torch

from my_ov_textquery import TextQueryAssigner, get_default_config
from my_clip_visionbackbone import build_from_config
from my_clip_visionbackbone.configs import OVDQUO_RN50 as vb_cfg
from my_clip_visionbackbone.nested_tensor import NestedTensor

cfg = get_default_config()
assigner = TextQueryAssigner(cfg)

# 1) build visual backbone (RN50)
backbone = build_from_config(vb_cfg)

# 2) fake image & get layer4 feature map (you should use your real feature dict)
B, H, W = 1, 224, 224
x = torch.randn(B, 3, H, W)
mask = torch.zeros((B, H, W), dtype=torch.bool)
feat_dict = backbone(NestedTensor(x, mask))

raw_visual_feats = {"layer4": feat_dict["layer4"]}

# 3) fake region proposals (unsigmoid cxcywh), Nq=10
region_proposals = torch.rand(B, 10, 4)
region_proposals = torch.log(region_proposals / (1 - region_proposals))  # unsigmoid

# 4) call assigner
classes_, query_features, query_box = assigner(
    region_proposals=region_proposals,
    raw_visual_feats=raw_visual_feats,
    raw_text_feats=text_feature,
    targets=None,
    backbone=backbone,  # used by sample_feature_rn
    training=False,
    is_rn=True,
)

print(classes_.shape, query_features.shape, query_box.shape)
```

> 说明：上述示例只是为了展示接口；真实训练/推理时，`region_proposals/raw_visual_feats/targets` 应来自你的检测/encoder pipeline。

---

## 4) 配置与源码一致性说明

`my_ov_textquery.config.TextQueryConfig` 的字段名与 OV-DQUO config/args 对齐（例如：`backbone/text_len/pretrained/wildcard/target_class_factor/pseudo_box/num_label_sampled/text_dim/hidden_dim`），默认值来自 `config/OV_COCO/OVDQUO_RN50.py`。

权重加载规则与源码一致：

- `pretrained=""` 时：从 OpenAI CLIP 的 `_MODELS` URL 下载 `RN50.pt` 等，到 `~/.cache/clip/`
- 如需离线：设置 `pretrained="/abs/path/to/RN50.pt"`

---

## 5) 常见问题

### Q1: 为什么需要 `my_clip_visionbackbone`？

因为 `sample_feature_rn` 使用了 CLIP ResNet 的 `attn_pool` 结构（`q_proj/k_proj/v_proj/c_proj/positional_embedding/num_heads`）和 `layer4`，这是 OV-DQUO 的 RN 分支实现细节。

### Q2: pseudo_box / pseudo_mask 怎么用？

训练时若启用伪框，`targets` 中需包含：

- `targets[i]["boxes"]`：cxcywh
- `targets[i]["pseudo_mask"]`：标记哪些 GT 是 pseudo

本模块会用 `get_match_pseudo_idx` 计算与 pseudo GT 的 IoU，匹配到的 query 会被强制设为 `num_label_sampled` 这个“pseudo 类 id”（与源码一致）。

