# 画造 Studio · ComfyUI API 工作流目录

本目录集中存放后端提交给 ComfyUI `/prompt` 接口的全部标准 API 格式工作流模板（JSON）。后端运行时直接加载对应模板，再按前端参数替换提示词、尺寸、采样器、输入图及 ControlNet / LoRA 节点。

---

## 一、生图与图像编辑（`comfy_generation.py`）

| 模板文件 | 对应模式 | 模型 / 核心节点 | 说明 |
| --- | --- | --- | --- |
| `flux_txt2img.json` | FLUX.1-dev 文生图 | `NunchakuFluxDiTLoader` + `DualCLIPLoader` + `KSampler` | 支持动态挂载加速 LoRA、用户 LoRA 与 ControlNet |
| `flux_img2img.json` | FLUX.1-dev 图生图 | `LoadImage` → `ImageScale` → `VAEEncode` + `KSampler` | 支持可调 `denoise` 重绘强度与 LoRA |
| `zimage_txt2img.json` | Z-Image Base 文生图 | `UNETLoader` + `ModelSamplingAuraFlow` + `EmptySD3LatentImage` | 支持动态挂载加速 LoRA、用户 LoRA 与 ControlNet |
| `zimage_img2img.json` | Z-Image Base 图生图 | `LoadImage` → `ImageScale` → `VAEEncode` + `KSampler` | 支持可调 `denoise` 重绘强度与 LoRA |
| `flux2_edit.json` | FLUX.2 Klein 9B 修图 | `UNETLoader` + `ReferenceLatent` + `SamplerCustomAdvanced` | 参考图编辑，支持用户 LoRA |
| `qwen_edit.json` | Qwen 2.1 修图 | `UNETLoader` + `TextEncodeQwenImage21` + TTP 切片拼接 + Turbo LoRA | 零偏移高精度修图，支持用户 LoRA |

---

## 二、ControlNet 预处理（`comfy_generation.py`）

| 模板文件 | 对应功能 | 支持的预处理器 |
| --- | --- | --- |
| `controlnet_preprocess.json` | ControlNet 预处理预览 | `DepthAnythingV2Preprocessor`（深度）、`CannyEdgePreprocessor`（硬边缘）、以及 5 种线稿预处理器：`LineArtPreprocessor`（写实）、`LineartStandardPreprocessor`（标准）、`AnimeLineArtPreprocessor`（动漫）、`Manga2Anime_LineArt_Preprocessor`（漫画）、`AnyLineArtPreprocessor_aux`（AnyLine 万能线稿） |

---

## 三、高清放大（`image_upscale.py`）

| 模板文件 | 对应模式 | 说明 |
| --- | --- | --- |
| `model.json` | 模型放大 | 通用超分模型放大，按界面倍率确定最终尺寸 |
| `ttp.json` | TTP 高清放大 | Florence 自动描述 + FLUX/Nunchaku 4 步分块重绘与拼接 |
| `seedvr2.json` | SEEDVR2.5 放大 | 分块 SeedVR2 超分与拼接，按长边计算画布尺寸 |
| `ttp_qwen.json` | TTP × Qwen 2.1 零偏移放大 | Qwen 2.1 尺寸对齐、8 步采样与 TTP 拼接，支持 2K / 4K 与可选 Turbo LoRA |

---

## 四、后续扩展约定

新增 ComfyUI 功能时，直接将导出的 **API 格式工作流 JSON** 放入本目录，后端通过模板加载与参数注入调用，前端按当前工作台 UI 风格在对应板块接入。
