<div align="center">

# ✳ 画造 Studio（Huazao Studio）`v1.0.0`

**面向创作者与设计师的一站式本地 AI 视觉工作台**  
集 **文生图 · 图生图 · 智能修图 · ControlNet 结构控制 · 多引擎高清放大 · LoRA 混抽 · 离线模型训练** 于一体

![Version](https://img.shields.io/badge/Version-v1.0.0-6a5af9)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6)
![License](https://img.shields.io/badge/License-非商业学习交流-orange)

</div>

---

## ✨ 项目简介

**画造 Studio（Huazao Studio）** 是一套轻量、免折腾的本地 AI 图像创作与训练工作台：
- **零复杂连线**：把 ComfyUI 中繁琐的节点工作流封装为现代、直观的桌面级 Web 界面，开箱即用。
- **创作与训练闭环**：一套界面同时覆盖日常出图、精准修图、高清放大以及本地 LoRA 炼丹训练。
- **开箱自检**：内置 ComfyUI 路径自动扫描与**启动前/启动后双模式「验证功能」**，缺什么模型、缺什么节点一目了然。

> 📸 **界面预览**（截图请放入 `docs/screenshots/` 目录）
>
> ![工作台全景](docs/screenshots/01-workbench.png)

---

## 🚀 核心功能一览

### 1. 多模型文生图 / 图生图
- 支持 **FLUX.1 Dev（Nunchaku INT4 加速）** 与 **Z-Image Base** 双底模一键切换。
- 支持 **一键开启极速模式**（4 步 / 8 步加速 LoRA 自动挂载），兼顾速度与画质。
- 支持自定义宽高、常用比例预设、比例锁定与参考图尺寸自动同步。

### 2. ControlNet 画面结构控制（FLUX.1 Dev）
- 内置 **5 种实用预处理器**：深度（Depth Anything V2）、硬边缘（Canny）、写实线稿（Realistic）、标准线稿（Standard）、万能线稿（AnyLine）。
- 支持**左侧原图 + 右侧预处理结果实时预览**（点击可放大查看）。
- 完整开放各预处理器底层参数调节（分辨率、Canny 阈值、高斯平滑、线稿粗细、融合算法等），**预处理预览与正式出图参数完全同步**。

![ControlNet 控制](docs/screenshots/02-controlnet.png)

### 3. 智能修图 & 四合一高清放大
- **智能修图**：支持 **FLUX.2 Klein 9B** 与 **Qwen 2.1** 双修图引擎，保持主体一致性进行局部/全局修改。
- **高清放大**：集成 **模型超分放大**、**TTP 高清放大（含 Florence-2 反推）**、**SEEDVR2.5 放大**、**Qwen 2.1 放大** 四种方案，按场景自由切换。

![修图与高清放大](docs/screenshots/03-edit-upscale.png)

### 4. 智能提示词优化（本地离线 + 在线 API）
- 支持**本地离线 27B 模型（邦赛 Bonsai）** 与 **自定义在线 OpenAI 兼容 API** 自由切换，按不同底模自动匹配专属优化预设。
- 支持「自动优化生图」「直接原词生图」「手动点击优化并微调右侧最终提示词生图」三种模式，文生图、图生图、修图全链路统一。

### 5. LoRA 模型库、智能混抽 & 离线训练工作站
- **可视化 LoRA 模型库**：按目录分类、封面预览、自定义触发词自动拼接。
- **智能混抽**：支持固定功能 LoRA + 卡池随机抽卡 + 强度区间控制 + 历史参数保存，适合批量灵感探索。
- **离线 LoRA 训练**：内置基于 `ai-toolkit` 的独立训练工作站，支持 FLUX.1 / FLUX.2 Klein 9B / Z-Image Base 本地训练，支持随时暂停与恢复。

![模型库与训练](docs/screenshots/04-lora-mix.png)

---

## 📦 下载与快速开始（v1.0.0）

由于运行环境与模型体积较大，完整整合包通过**百度网盘**提供，本 GitHub 仓库（`https://github.com/wuhuanbuqi/Huazao-Studio`）提供纯净源码与后续轻量更新补丁。

### 网盘下载（首次安装推荐）
- **百度网盘链接**：[点击前往百度网盘下载 Huazao-Studio v1.0.0](https://pan.baidu.com/s/11DwzAyh8G3F4ll6qkdmSEg?pwd=6666)
- **提取码**：`6666`

> 网盘内提供完整的 `Huazao-Studio` 文件夹（约 47.27 GB，支持按需勾选子目录下载）：
> - 程序与便携环境：含便携 Python、本地推理引擎与 `ai-toolkit` 训练环境（约 8.8 GB）
> - 工作台自带模型 `models/`：含邦赛 27B 本地提示词模型与 FLUX.2 训练底模（约 38.45 GB，可按需勾选）
> - ComfyUI 侧所需的生图 / 修图 / ControlNet / 放大模型清单请查阅 [models/README.md](models/README.md)

### 启动步骤
1. 从网盘将 `Huazao-Studio` 文件夹完整下载到本机任意磁盘目录（建议放在全英文路径下，例如 `D:\AI\Huazao-Studio`）。
2. 双击 **`start_web_ui.bat`** 启动工作台，浏览器会自动打开本地页面（默认 `http://127.0.0.1:9099`）。
3. 点击左下角 **「设置」**：
   - 选择你本机已有的 **ComfyUI 目录**；
   - 点击 **「验证功能」** 可先做启动前离线检验（核对 Python 环境与模型是否齐全）；
   - 点击 **「启动并连接」**，就绪后即可开始创作！

![验证功能](docs/screenshots/05-training-verify.png)

### 后续如何更新
- **在线一键更新**：直接双击根目录的 **`一键更新.bat`**，会自动从 GitHub 拉取最新代码与工作流（内置加速镜像回退，仅几 MB）。
- **离线补丁更新**：若从网盘/群里下载了 `Huazao-Studio-vX.X.X-更新补丁.zip`，直接把该压缩包**拖到 `一键更新.bat` 图标上**即可完成更新。
- 两种方式均只更新程序代码与前端界面，**绝对不会覆盖**你已下载的模型、API Key、ComfyUI 路径和历史记录。

---

## 🗂️ 目录结构

```text
Huazao-Studio/
├── start_web_ui.bat          # 一键启动脚本
├── 一键更新.bat              # 一键在线/拖拽补丁更新脚本
├── update_studio.py          # 更新器与离线补丁打包工具
├── batch_web_server.py       # Web 后端与任务调度服务
├── comfy_generation.py       # ComfyUI 推理、ControlNet 与功能自检模块
├── models/                   # 统一模型目录（详见 models/README.md）
│   ├── README.md             # v1.0.0 完整模型说明与 ComfyUI 依赖清单
│   ├── prompt_optimizer/     # 邦赛 27B 本地提示词优化模型
│   └── lora_training/        # LoRA 训练底模
├── web/                      # 前端工作台页面
├── workflows/                # ComfyUI 标准工作流模板
└── system_prompts/           # 各模型专属提示词优化预设
```

---

## ⚠️ 版权与非商业使用声明

1. **画造 Studio（Huazao Studio）完全免费提供**，源码公开**仅用于个人学习、技术研究与创作交流**（非商业许可 / Source-Available）。
2. **严禁任何形式的商业使用、付费打包倒卖、去除声明或修改官方联系方式后进行二次分发。**
3. 如您是通过付费购买或收费代装获得本软件，说明您已遭遇违规倒卖，请立即申请退款维权。
4. 本项目集成了 ComfyUI、ai-toolkit 等优秀开源生态工具，各上游组件版权归原作者所有，详见 [NOTICE.md](NOTICE.md)。

---

## 🤝 商务合作与企业定制

- **支持企业定制工作流程**（私有化部署、行业专属视觉流水线、定制训练与批量生产方案）
- **商务合作联系电话**：`13912376903`（微信同号）
