## my_clip_visionbackbone

`my_clip_visionbackbone` 是从 OV-DQUO 项目里抽出来的 **CLIP ResNet 视觉分支（ResNetCLIP）** 封装，目的是让你在其它项目里快速复用该 backbone 的构建与多层特征输出逻辑。

### 你会得到什么

- **CLIP ResNet 视觉塔**（加载 OpenAI CLIP 的 `RN50.pt` 等 JIT 权重）
- **多层特征输出**（抽取 `layer2/layer3/layer4` 等层级，供检测/Transformer 使用）
- **配置一键构建**：支持直接用本包内置的 `configs/OVDQUO_RN50.py` 构建

---

## 1) 在别的项目里如何移植

把整个目录 **原样复制** 到新项目中：

- `my_clip_visionbackbone/`

> 注意：本包当前是“在 OV-DQUO 仓库里可直接用”的版本。如果你希望它在新项目里 **完全不依赖 OV-DQUO 其它模块**，看文末“完全自包含”章节。

---

## 2) 依赖

### 必需

- `torch`
- `torchvision`

---

## 3) 快速使用

### 3.1 用包内快照 config 一键构建

```python
from my_clip_visionbackbone import build_from_config
from my_clip_visionbackbone.configs import OVDQUO_RN50 as cfg

backbone = build_from_config(cfg)
```

`build_from_config` 会读取 config 模块里的同名字段：

- `backbone`（例如 `"CLIP_RN50"`）
- `backbone_out_indice`
- `region_prompt_path`
- `pretrained`

### 3.2 直接传参构建

```python
from my_clip_visionbackbone import build_resnet_clip_backbone

backbone = build_resnet_clip_backbone(
    backbone_name="CLIP_RN50",
    out_indices=[0, 1, 2, 3],
    region_prompt_path="region_prompts_weights/region_prompt_R50.pth",  # 可为空字符串
    pretrained="",  # 空=自动下载
)
```

---

## 4) 权重下载与离线

### 4.1 自动下载

当 `pretrained=""` 时，会按 CLIP 的 `_MODELS` URL 自动下载到：

- `~/.cache/clip/`

### 4.2 离线使用

把 CLIP 的 `RN50.pt` 等文件提前放到任意路径，然后：

```python
backbone = build_resnet_clip_backbone(
    backbone_name="CLIP_RN50",
    pretrained="/abs/path/to/RN50.pt",
)
```

---

## 5) 输入/输出接口（重要）

本包的 `ResNetCLIP` 与 OV-DQUO 一致，输入/输出是：

- **输入**：`NestedTensor`（包含 `tensors: Tensor[B,3,H,W]` 和 `mask: BoolTensor[B,H,W]`）
- **输出**：`dict[str, NestedTensor]`，key 通常为：
  - `layer2`
  - `layer3`
  - `layer4`

如果你在新项目里没有 `NestedTensor`，建议写一个小 wrapper：

1. 给输入 image tensor 构造一个全 False 的 mask
2. 调用 backbone
3. 把每个 `NestedTensor` 的 `.tensors` 取出来作为普通 feature map

---

## 6) 完全自包含（可选）

当前 `my_clip_visionbackbone` 为了保证与 OV-DQUO 行为一致，并减少重复代码，仍依赖 OV-DQUO 仓库的以下实现：

- `util.misc.NestedTensor`
- `models.clip.model.ModifiedResNet`
- `models.clip.clip` 里的 `_MODELS/_download/available_models`

如果你希望 “只复制 `my_clip_visionbackbone/` 就能在新项目里运行”，你需要把上述三块也复制进本包内，并把 import 改为本地引用。

告诉我你希望的“完全自包含”的目标形态（只要 vision / 同时带 tokenizer / 是否保留 JIT 下载），我可以继续把依赖全部内置化并给你一份最小可运行示例。

