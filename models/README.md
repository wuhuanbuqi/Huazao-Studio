# 画造 Studio（Huazao Studio）模型说明文档

- **发布版本**：`v1.0.0`（首个正式发布版本 / Initial Release）
- **发布日期**：2026-12-06
- **适用平台**：画造 Studio `v1.0.0` 工作台

> [!IMPORTANT]
> **目录边界说明**：
> 1. 本 `models/` 目录**统一存放画造工作台自身运行所需的全部模型**，按功能分组管理：`models/prompt_optimizer/`（邦赛本地提示词优化模型）与 `models/lora_training/`（LoRA 训练底模），合计约 `38.45 GB`。
> 2. **ComfyUI 侧的生图 / 修图 / ControlNet / 放大模型不存放在本目录内**——它们保留在你本机已安装的 ComfyUI 目录中，工作台通过左下角「设置 → ComfyUI 选择与启动」直接指向 ComfyUI 调用。本文第二部分提供完整的 ComfyUI 侧依赖清单以供核对与部署。

---

## 一、工作台自有模型（统一存放在本 `models/` 目录中）

| 分组目录（相对 `models/`） | 模型用途 | 核心文件 / 说明 | 实测大小 | 级别 |
| --- | --- | --- | --- | --- |
| `prompt_optimizer/` | **本地提示词优化（邦赛 Bonsai 27B）** | `bonsai2_27b_ternary_ptq1_native_mtp.ninfer`（对应界面「qwen3.8 27B」离线提示词优化） | 5.96 GB | 离线优化必需（仅用在线 API 可选） |
| `lora_training/FLUX.2-klein-base-9B/` | **LoRA 训练 · FLUX.2 Klein Base 9B** | `flux-2-klein-base-9b.safetensors`、`ae.safetensors`、`qwen3/` 分片等（共 17 个文件） | 32.49 GB | 训练 FLUX.2 LoRA 必需 |
| `lora_training/FLUX.1-dev/` | **LoRA 训练 · FLUX.1 Dev 配置骨架** | 配置文件与 Tokenizer 骨架（共 10 个文件）；实际权重可自动复用 ComfyUI 中的 FLUX.1-dev 或完整 diffusers 目录 | 4.60 MB | 训练 FLUX.1 LoRA 辅助 |
| `lora_training/Z-Image-Base/` | **LoRA 训练 · Z-Image Base** | 按需在「模型训练」界面下载或放入已有模型（默认下载至 `models/lora_training/downloads/`） | — | 按需下载 |

---

## 二、ComfyUI 侧依赖模型清单（仅作清单，直接指向 ComfyUI 使用）

以下模型应保存在 **你的 ComfyUI 根目录** 对应子目录下，工作台启动后直接通过 ComfyUI API 调用（可使用工作台左下角 **「设置 → 验证功能」**，在启动前/启动后一键检测齐全性）。

### 1. 文生图 / 图生图核心模型

| 所属功能 | 文件名 | ComfyUI 相对路径 | 大小 | 级别 |
| --- | --- | --- | --- | --- |
| FLUX.1 Dev 主模型（Nunchaku INT4） | `svdq-int4_r32-flux.1-dev.safetensors` | `models/diffusion_models/` | 6.30 GB | 必需 |
| FLUX.1 T5 文本编码器 | `t5xxl_fp16.safetensors` | `models/text_encoders/` | 9.12 GB | 必需 |
| FLUX.1 CLIP-L 文本编码器 | `clip_l.safetensors` | `models/text_encoders/` | 0.23 GB | 必需 |
| FLUX.1 / Z-Image 共用 VAE | `ae.safetensors` | `models/vae/` | 0.31 GB | 必需 |
| FLUX.1 4 步加速 LoRA | `Flux Dev极速模型4步出图lora_Flux Dev模型4步出图lora_Flux Dev 4-step.safetensors` | `models/loras/功能/Flux1/` | 0.14 GB | 开启加速时必需 |
| Z-Image Base 主模型 | `z_image_base_bf16.safetensors` | `models/diffusion_models/` | 11.46 GB | 必需 |
| Z-Image 文本编码器 | `qwen_3_4b.safetensors` | `models/text_encoders/` | 7.49 GB | 必需 |
| Z-Image 8 步加速 LoRA | `Z-Image-Fun-Lora-Distill-8-Steps-2603-ComfyUI.safetensors` | `models/loras/功能/Zimage/` | 0.53 GB | 开启加速时必需 |

### 2. 修图模型

| 所属功能 | 文件名 | ComfyUI 相对路径 | 大小 | 级别 |
| --- | --- | --- | --- | --- |
| FLUX.2 Klein 9B 主模型 | `flux-2-klein-9b.safetensors` | `models/diffusion_models/` | 16.91 GB | 必需 |
| FLUX.2 文本编码器 | `qwen_3_8b_fp8mixed.safetensors` | `models/text_encoders/` | 8.07 GB | 必需 |
| FLUX.2 VAE | `flux2-vae.safetensors` | `models/vae/` | 0.31 GB | 必需 |
| Qwen 2.1 主模型 | `qwen_image_2.1_int8_convrot.safetensors` | `models/diffusion_models/` | 6.76 GB | 必需 |
| Qwen 2.1 文本编码器 | `qwen3vl_8b_int8_convrot.safetensors` | `models/text_encoders/` | 8.71 GB | 必需 |
| Qwen 2.1 VAE | `qwen_image_2.1_vae_bf16.safetensors` | `models/vae/` | 0.63 GB | 必需 |
| Qwen 2.1 一致性 LoRA | `qwen-image-2.1-consistency-2000.safetensors` | `models/loras/功能/qwen2.1/` | 0.15 GB | 必需 |
| Qwen 2.1 加速 LoRA | `qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors` | `models/loras/功能/qwen2.1/` | 0.85 GB | 必需 |

### 3. ControlNet 与预处理器权重（FLUX.1 Dev）

| 所属功能 | 文件名 | ComfyUI 相对路径 | 大小 | 级别 |
| --- | --- | --- | --- | --- |
| FLUX.1 ControlNet Union Pro 2.0 | `FLUX.1-dev-ControlNet-Union-Pro-2.0.safetensors` | `models/controlnet/` | 3.99 GB | 必需 |
| 深度预处理器（Depth Anything V2） | `depth_anything_v2_vitl.pth` | `custom_nodes/comfyui_controlnet_aux/ckpts/depth-anything/Depth-Anything-V2-Large/` | 1.25 GB | 必需 |
| 写实线稿预处理器（Lineart Realistic） | `sk_model.pth` | `custom_nodes/comfyui_controlnet_aux/ckpts/lllyasviel/Annotators/` | 16.38 MB | 必需 |
| 写实线稿预处理器（Coarse 模型） | `sk_model2.pth` | `custom_nodes/comfyui_controlnet_aux/ckpts/lllyasviel/Annotators/` | 16.38 MB | 必需 |
| 万能线稿预处理器（AnyLine） | `MTEED.pth` | `custom_nodes/comfyui_controlnet_aux/ckpts/TheMistoAI/MistoLine/Anyline/` | 242.48 KB | 必需 |

> [!TIP]
> **硬边缘 Canny** 与 **标准线稿 Standard** 为纯图像算法，不依赖额外权重文件。

### 4. 高清放大模型

| 所属功能 | 文件名 | ComfyUI 相对路径 | 大小 | 级别 |
| --- | --- | --- | --- | --- |
| 模型放大（默认超分模型） | `2xNomosUni_span_multijpg_ldl.safetensors` | `models/upscale_models/` | 8.49 MB | 必需 |
| TTP 高清放大（4x 超分模型） | `4x-UltraSharp.pth` | `models/upscale_models/` | 63.86 MB | 必需 |
| TTP 高清放大（反推描述模型，90 个文件） | `Florence-2-Flux-Large/`（完整目录） | `models/LLM/Florence-2-Flux-Large/` | 6.14 GB | 必需 |
| TTP 高清放大（写实摄影增强 LoRA） | `写实摄影 F.1_v1.0.safetensors` | `models/loras/功能/Flux1/` | 0.29 GB | 必需 |
| TTP 高清放大（油亮风格增强 LoRA） | `高质量油亮风格-000010.safetensors` | `models/loras/功能/Flux1/` | 0.29 GB | 必需 |
| SEEDVR2.5 放大（DiT 主模型） | `seedvr2_ema_3b_fp8_e4m3fn.safetensors` | `models/SEEDVR2/` | 3.16 GB | 必需 |
| SEEDVR2.5 放大（VAE） | `ema_vae_fp16.safetensors` | `models/SEEDVR2/` | 0.47 GB | 必需 |
| Qwen 2.1 放大 | 共用上述 Qwen 2.1 主模型、文本编码器、VAE 与一致性 LoRA | 见「修图模型」表格 | 已计入上方 | 必需 |

### 5. LoRA 模型库与混抽「功能 / 卡池」目录规范（需手动在 ComfyUI 中创建）

在你的 **`ComfyUI/models/loras/`** 下新建 **`功能`** 与 **`卡池`** 两个一级目录，并按底模建立子目录存放对应 `.safetensors` 文件（同名图片将自动作为封面图展示）：

```text
ComfyUI/models/loras/
├── 功能/                  # 混抽时用于固定挂载的功能型 LoRA（加速、光影、质感等）
│   ├── Flux1/             # FLUX.1 Dev
│   ├── Zimage/            # Z-Image Base
│   ├── Flux2/             # FLUX.2 Klein 9B
│   └── qwen2.1/           # Qwen 2.1
└── 卡池/                  # 混抽时用于随机抽卡的特征/风格 LoRA
    ├── Flux1/             # FLUX.1 Dev
    ├── Zimage/            # Z-Image Base
    └── Flux2/             # FLUX.2 Klein 9B
```

---

## 三、`models/` 统一分组目录结构（v1.0.0）

```text
models/
├── README.md                                          # 本说明文档（v1.0.0 首发版）
├── prompt_optimizer/                                  # 提示词优化模型组（5.96 GB）
│   └── bonsai2_27b_ternary_ptq1_native_mtp.ninfer     # 邦赛 Bonsai 27B
└── lora_training/                                     # LoRA 训练模型组（32.49 GB）
    ├── FLUX.2-klein-base-9B/                          # FLUX.2 Klein 9B 训练底模
    ├── FLUX.1-dev/                                    # FLUX.1 Dev 配置骨架
    ├── Z-Image-Base/                                  # Z-Image Base（按需下载）
    └── downloads/                                     # 模型下载缓存目录
```

> [!NOTE]
> 对外打包发布正式版压缩包时，请排除 `.git/` 目录（`6.90 GB` 历史仓库数据），其余目录（包含环境、代码与 `models/` 统一模型目录）直接打包即可。

---

## 四、版本备注（v1.0.0）

- **v1.0.0（2026-12-06）**：画造 Studio 首个正式发布版本模型基线。将工作台自有模型（`models/prompt_optimizer/` 邦赛模型、`models/lora_training/` LoRA 训练底模）统一归口至 `models/` 文件夹内分组管理；ComfyUI 推理模型保留在 ComfyUI 目录中并由第二部分清单统一说明。
