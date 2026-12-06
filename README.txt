FLUX LoRA Batch Trainer（本机精简版）

【项目署名】
画造 Studio（LoRA Batch Trainer）。项目署名和转载说明见 NOTICE.md。

【启动】
双击 start_web_ui.bat。启动窗口会显示项目地址（当前是占位地址）和 ComfyUI 日志。
优先使用上次连接成功的 ComfyUI。未配置或目录已失效时，在应用旁、常用用户目录及本地固定盘的浅层目录查找。
按安装结构识别，不要求文件夹使用固定名称。只找到一套就直接启动；找到多套就在黑色启动窗口输入编号，或按回车跳过。
找不到或跳过时仍会打开画造 Studio。在左下角「设置」填写整合包目录或 main.py 所在目录，点击「验证并连接」。只有连接成功才会保存。
FLUX.1-dev 训练默认从这套 ComfyUI 的 models 目录查找完整 Diffusers 模型；显式配置或手动选择的模型目录优先。清空训练页路径可恢复自动查找。
也支持从 diffusion_models、checkpoints 或 unet 自动发现 FLUX.1-dev 整合单文件（普通 FP8，内含 Transformer、VAE、CLIP-L 和 T5-XXL）；可在训练页手动选择 .safetensors。首次训练离线生成 BF16 缓存，需要至少 34 GiB 可用磁盘空间，不修改原文件。不支持 INT4 或带缩放参数的 FP8。
ComfyUI 在后台启动，就绪后浏览器只会自动打开画造 Studio（http://127.0.0.1:9099）；如果已经就绪，不会额外等待。
如果旧版工作台仍占用 9099，新版会打开 http://127.0.0.1:9101。
如果 ComfyUI 启动失败，仍会打开画造 Studio，并显示失败原因。训练页不依赖 ComfyUI 生图服务。
正式发布前，将 start_web_ui.bat 的 PROJECT_SOURCE_URL 替换为实际仓库地址，并移除启动提示中的「占位」字样。
关闭启动工作台的原窗口时，由它启动的 ComfyUI 会一起关闭；手动启动的 ComfyUI 和仅用于查看日志的重复启动窗口不受影响。
训练无需安装 Python 或 CUDA Toolkit。生图使用本机 ComfyUI，训练可以离线运行。

【目录说明】
start_web_ui.bat      唯一启动入口（每次启动自动修正运行路径）
verify_portable.bat   换机自检入口（到新电脑先运行它）
verify_portable.py    自检脚本
batch_web_server.py   网页控制台后端
web/                  控制台页面
runtime/python/       内置 Python 3.10.11 精简运行时
ai-toolkit/           训练引擎、虚拟环境与训练模型目录
input/                默认训练集根目录
output/               最终 LoRA 模型输出目录
history/              训练成功后的训练集自动归档到这里
cache/                离线缓存目录（可删除，启动时自动重建）
local_prompt/models/  Bonsai 2 27B 提示词优化模型
local_prompt/engine/  本地优化所需的 NInfer 引擎和运行库

【本地提示词优化】
在生图工作台的设置中，将「优化来源」选为「qwen3.8 27B」并保存。
本地优化无需 API Key，也无需运行 QwenStation。批量生图会先优化整批提示词，
待本地模型释放显存后再开始生图。
换目录或电脑时随项目一起复制整个 local_prompt/，约 8 GB。这些大文件不随 Git 克隆。
本地优化已在 Windows RTX 4090 上验证，需要兼容所附 NInfer 引擎的 NVIDIA 显卡和驱动。

【生图提示词预设】
- 「FLUX · 文生图」结合 Black Forest Labs 的 FLUX Image Best Practices，按题材选择描述重点，兼顾文身与通用图。
- 「Z-Image Base · 文身图」参考社区 ComfyUI-Z-Image-Utilities 所使用的官方 Turbo 增强思路，适配本工作台的 Base 文身图；区分闪稿、转印线稿和上身效果，不固定扩写长度。
- 提示词规则随当前生图或编辑模型自动匹配，手动优化和批量生成均使用对应预设；设置中的预设用于连接测试。继续使用现有本地/API 优化器，不依赖额外 ComfyUI 节点或 Codex Skill。
- 参考：https://github.com/black-forest-labs/skills/tree/main/skills/flux-image-best-practices
  https://github.com/Koko-boya/Comfyui-Z-Image-Utilities
  https://huggingface.co/spaces/Tongyi-MAI/Z-Image-Turbo/blob/main/pe.py

【本机训练模型的存放位置】
- FLUX.1-dev：主权重和 CLIP 引用 E:\ai-toolkit\models\FLUX.1-dev 内逐字节一致的完整训练权重。
  T5 和 VAE 继续通过 E:\SD Comfyui\models\huazao_shared_flux1 共享 ComfyUI 权重。
- Z-Image Base：通过目录链接引用 D:\模型训练\基础模型\Z-Image-Base，包含 Diffusers 配置、VAE 和分片。
  训练界面另外选择的 Z-Image 微调权重仍按原绝对路径加载。
- FLUX.2 Klein Base 9B：主权重、完整 Qwen3-8B 编码器和对应 VAE 保留在项目中。
  ComfyUI 出图用 Klein 9B 和 FP8 文本编码器与这些训练权重不同。
- 同机移动项目时保留 NTFS 目录链接。换机时需恢复同样的权重路径，
  或把完整兼容目录放到新电脑后在训练页选择。

【换电脑启动】
1. 复制应用目录后，双击 start_web_ui.bat，按上面的启动流程自动查找或手动连接 ComfyUI。
2. 选定安装后，画造启动 ComfyUI 时会关闭检测到的其他本地 ComfyUI 服务（前台或后台，正在执行的任务会中断）。
3. 训练页会在所选 ComfyUI 的 models 目录等常见位置查找完整 FLUX.1-dev。
   也可在训练页手动填写含 model_index.json 的完整训练模型目录，例如 D:\AI\Models\FLUX.1-dev。
   如果只有 ComfyUI 的 INT4 或单文件出图模型，可先跳过，稍后在训练页指定完整目录。
4. 设置保存在 runtime/machine_paths.json。以后双击 start_web_ui.bat 即可。
   如需更换当前正在运行的 ComfyUI，可先关闭画造，再用 start_migrated.bat 指定另一套安装。

【拷贝到另一台电脑】
1. 先关闭正在运行的黑色启动窗口，再拷贝整个 LoRA-Batch-Trainer 文件夹；
   盘符和目录可以任意，建议使用全英文路径；
   不要只拷贝其中几个子文件夹，runtime、ai-toolkit/models、ai-toolkit/venv 缺一不可。
   请放在本地固定盘等可写目录，不要放在 Program Files、OneDrive 同步目录或网络共享盘。
   路径尽量短（例如 D:\LoRA），避免超过 Windows 默认 260 字符路径限制。
   移动硬盘建议使用 NTFS 或 exFAT 格式（FAT32 无法存放超过 4GB 的模型文件）。
2. 按上方模型清单准备共享权重。目标电脑必须是 NVIDIA 显卡，并安装较新的显卡驱动。
   CUDA 12.8 运行库已经内置，不需要安装 CUDA Toolkit；建议驱动 570 或更高，直接装官网最新版。
3. 先双击 verify_portable.bat 做换机自检，全部显示 PASS 再继续；
   有 FAIL 时按提示处理（多为驱动或域策略问题）。
   自检会加载 CUDA 环境，请在没有训练任务运行时做自检。
4. 双击 start_web_ui.bat 即可使用。无需管理员权限，不写注册表，不安装任何软件。
5. 启动器每次都会把 ai-toolkit/venv/pyvenv.cfg 重写为当前路径，
   所以换电脑、换盘符、改文件夹名之后仍然可以直接运行。
6. 首次加载并量化模型通常需要 1-3 分钟，之后每个训练任务启动约 1-2 分钟。

注意：本包不是“只拷贝 venv”。runtime/python 是完整的基础 Python，
启动器会把它和 ai-toolkit/venv 关联起来，因此目标电脑不需要安装 Python，
也不需要使用 pip 安装任何库。

【训练集格式】
input/任务名/
  1.jpg + 1.txt
  2.jpg + 2.txt
标签写在同名 txt 中，第一段逗号前的词作为触发词，例如：
  AAD01, front view of a concept car, soft studio lighting
输出模型命名为：触发词-文件夹名.safetensors
例如：AAD01-奥迪concept c.safetensors

【使用说明】
- 页面中可以修改每张图的标签，训练时即时生效。
- 训练成功后，训练集文件夹会自动移动到 history，不限来源位置；history 内的训练集保留原位。
- “扫描任务库”扫描各子文件夹，“扫描当前文件夹”将上方已选文件夹内的图片作为一个任务。
- 服务只监听 127.0.0.1，局域网中的其他设备无法访问。
- 同一时间只运行一个训练任务，批量任务按队列顺序执行。
- 启动窗口会保留并实时显示 ComfyUI 日志。重复双击会打开已运行的工作台，并保留本次启动窗口供查看日志，不会启动第二个工作台。
- 训练使用 FP8 量化 + low_vram，显存占用随分辨率变化。

【硬件建议】
以下为 FLUX.1-dev 的单机配置建议：

部件        最低可用                         推荐                              舒适/高性能
GPU         RTX 3060 12GB（512-768 较慢）    RTX 4070 Ti Super 16GB / 4080     RTX 4090 24GB / RTX 5090 32GB
CPU         6 核 12 线程                     8 核 16 线程（Ryzen 7 / i7）      12 核以上（Ryzen 9 / i9）
内存        32GB                             64GB                              64-128GB
硬盘        NVMe SSD 1TB    NVMe SSD 2TB                      NVMe SSD 2TB 以上
电源        750W 金牌                        850W 金牌（RTX 4090）             1000W 以上（RTX 5090）
系统        Windows 10/11 64 位              Windows 11 64 位                  Windows 11 64 位
驱动        NVIDIA 570 以上                  最新 Game Ready / Studio 驱动     最新驱动

补充说明：
- 仅支持 NVIDIA 显卡（CUDA），AMD / Intel 显卡无法运行。
- 12GB 显存可以训练，但建议把分辨率降到 512 或 768；16GB 比较稳妥；24GB 可跑 1024。
- 内存建议 64GB，模型量化、数据加载和系统缓存会占用较多内存。
- 复制整套环境时，建议使用 USB 3.0 以上的移动硬盘或固态硬盘。
- 笔记本显卡要注意功耗和散热，长时间批量训练优先选台式机。
- 主板建议 PCIe 4.0 x16 插槽；训练主要吃显卡，CPU 次之。
- 包内的 FLUX.1-dev 模型遵循其原始非商用许可证，商用前请确认授权。

【离线说明】
本项目内置 Python 依赖，并读取本地共享的训练权重；
页面加载、任务扫描、模型加载均可离线完成。

【域内/受限电脑注意事项】
- 本包不会执行 pip install，也不会访问外部库仓库；所有 Python 库都已在包内。
- 如果公司电脑启用了 AppLocker、WDAC 或杀毒软件白名单，python.exe 和
  torch 的动态库可能被禁止运行。这属于域策略，需要让 IT 把整个文件夹加入白名单，
  便携包本身无法绕过这类限制。
- 建议复制到本地固定盘（例如 D:\LoRA），不要放在 OneDrive 同步的桌面或
  网络共享盘上，大量文件的同步会拖慢模型加载。
- 需要对整个文件夹有写入权限：output、history、cache 和
  ai-toolkit/venv/pyvenv.cfg 都必须可写。
- 目标电脑需要 IT 预先安装 NVIDIA 驱动（570 以上）；不需要安装 CUDA Toolkit。
- 系统要求 Windows 10/11 64 位；如果缺少 VC++ 运行库，
  请 IT 安装 Microsoft Visual C++ 2015-2022 x64。
- 包内 runtime/python 与 venv 已做路径重定位，不依赖目标电脑是否安装 Python。
- 到新电脑后先运行 verify_portable.bat；它不会训练，只做只读检查和写权限测试。

【常见问题】
- 提示缺少 runtime 或 ai-toolkit：说明文件夹没有完整拷贝，重新整体复制。
- 黑窗口一闪而过：在 cmd 中运行 start_web_ui.bat 查看报错；路径尽量不含特殊字符。
- SmartScreen 拦截：点击“更多信息” → “仍要运行”。
- 9099 端口被占用：关闭残留的 python 进程，或重启电脑后再启动。
- 显存不足：降低分辨率或训练步数，关闭浏览器硬件加速和其他占显存程序。
- 换电脑后模型加载失败：确认 ai-toolkit/models/FLUX.1-dev 完整，且显卡驱动足够新。
- 不要删除 runtime/、ai-toolkit/models/、ai-toolkit/venv/，否则便携包无法运行。

【旧文件】
旧版批处理与工作流已移到项目旁边的 LoRA-Batch-Trainer-待审核。


【新增：Z-Image Base 车型 LoRA】
- 页面新增“训练底模”：FLUX.1-dev / Z-Image Base（非 Turbo）。切换时会填入各自试训参数。
- Base 默认复用 E:\Models\Z-Image-Base，已检查现有 18 个模型文件大小与下载校验清单一致，无需重复下载。
- Base 默认：600 步，学习率 0.0001，Rank 32，768 分辨率，batch 1。这些是试训起点，不保证三张图的最佳效果。
- Base 使用 arch=zimage，训练 Transformer LoRA，冻结文本编码器与 VAE；不使用 Turbo 训练适配器。
- 3 张图可以开始试训，但车型其它视角是否准确、是否记住背景，需要实际抽卡验收。
- Base 输出批次带 _zimage-base，LoRA 文件名带 -zimage-base，避免与 FLUX 输出混淆。
- 每个任务的精确训练配置和完整日志保存在本批次目录中，批次说明记录底模类型与路径。
- 启动前检查所选模型结构、索引引用的分片和非空标签，错误时不会进入训练队列。
- 只有成功导出 LoRA 才归档训练集；失败或中止时保留输入目录。
- 当前 Base 权重在 E 盘，复制便携包到其它电脑时，须另行复制完整模型目录，并在页面修改路径。
- 提前基于原版 Base 训练的 LoRA，未来搭配全量微调汽车底模时仍需重新验收兼容性。

【FLUX.2 图像编辑与训练方案】
- 可选择直接包含 编号_start_1、编号_end 和 编号.txt 的目录；识别为一个图像编辑任务，完整使用所有配对。也可在任务根目录的子文件夹中放配对。
- start_1 是输入图，end 是训练目标；支持 start_1、start_2 等多张参考图；同一任务各组参考图数量须一致，编号须从 1 连续。配对不完整时会报错。
- 选择 FLUX.2 Klein Base 9B。快速试验为 100 步、512、Rank 16；标准为 1500 步、768、Rank 32；学习率均为 0.0001。
- 快速试验只用于检查流程与初步效果，不能保证 10 分钟或训练质量。标准耗时取决于图片、显存和当前负载，须用未参与训练的图片验证。
- FLUX.2 标准预设每 250 步保存检查点，最多保留 20 个；成功后复制至批次输出目录。
- 修改程序后请关闭并重新启动 start_web_ui.bat，使后端更新生效。

- 图片识别选择“智能识别”时，普通训练任务使用全部图片，并按每行四张展示；固定 1～4 张仍可用于少图试验。

【FLUX.2 高级训练设置】
- 默认通用标准：1500 步、768、学习率 0.0001、Rank 32、Alpha 32、每 250 步保存、梯度累积 1、weighted 时间步、标签丢弃率 0。
- 快速试验：100 步、512、Rank 16、Alpha 16、每 100 步保存；不保证十分钟内完成，也不代表最终效果。
- FLUX.2 参数区可调整保存间隔、梯度累积、时间步采样及标签丢弃率。当前引擎固定 Alpha 等于 Rank；编辑任务默认不丢弃英文指令。
- AdamW 8-bit、batch 1、BF16、FP8 量化与梯度检查点由程序设置，文本编码器冻结。
- 这是一组起始值，不保证所有数据最佳；使用未参与训练的图片，比较不同检查点的编辑效果。

【FLUX.2 Klein 9B 替换说明】
- 底模选择 FLUX.2 Klein Base 9B；训练权重目录 ai-toolkit/models/FLUX.2-klein-base-9B，含主权重、Qwen3-8B 和 FLUX.2 VAE。
- 9B 训练的 LoRA 应搭配 Klein 9B 推理；原有 4B LoRA 仍仅用于 4B。
- 默认参数是试训起点；24GB 显存可能因系统和其他 GPU 程序而不足，必要时关闭占用显存的软件并降低分辨率。
- 9B 权重使用 FLUX 非商业许可；商用权利请查看官方许可。

【Z-Image 微调模型作为 LoRA 底模】
- 选择 Z-Image Base，公共组件目录保留完整的 Z-Image Base 文件夹（含 transformer 配置、文本编码器、tokenizer 和 VAE）。
- 在“Z-Image 微调模型文件”选择独立的 .safetensors Transformer 权重；默认填入当前的微调模型路径，无需将权重复制或覆盖公共目录。
- 开始前会检查所选文件与公共模型的权重名称及张量尺寸；不同结构的模型会被拒绝。
- 每个批次的配置和批次说明记录公共组件目录及所选微调权重的原始路径。
- 原模型和微调权重均只读；训练使用临时数据，训练成功后仍按训练器既有规则处理输入目录。
- 修改后需关闭原有训练器，再运行 start_web_ui.bat。
