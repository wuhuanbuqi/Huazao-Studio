"""Local model selection and AI Toolkit configuration (no network on training)."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
import machine_paths


QWEN_21 = "qwen_image_2"
EDIT_MODELS = {"flux2_klein_9b", QWEN_21}
HIDDEN_MODELS = {"qwen_image", "qwen_image:2512"}
QWEN_21_PROCESSOR = ("preprocessor_config.json", "video_preprocessor_config.json",
                     "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")

DIFFUSERS = {
    "sd15": ("StableDiffusionPipeline", "unet vae text_encoder", "tokenizer"),
    "sdxl": ("StableDiffusionXLPipeline", "unet vae text_encoder text_encoder_2", "tokenizer tokenizer_2"),
    "qwen_image": ("QwenImagePipeline", "transformer vae text_encoder", "tokenizer"),
    "qwen_image:2512": ("QwenImagePipeline", "transformer vae text_encoder", "tokenizer"),
    QWEN_21: ("QwenImage21Pipeline", "transformer vae text_encoder", ""),
}
REPOS = {"flux": "black-forest-labs/FLUX.1-dev", "zimage_base": "Tongyi-MAI/Z-Image",
         "flux2_klein_4b": "black-forest-labs/FLUX.2-klein-base-4B", "flux2_klein_9b": "black-forest-labs/FLUX.2-klein-base-9B"}
MODELSCOPE = {"flux": "AI-ModelScope/FLUX.1-dev", "zimage_base": "Tongyi-MAI/Z-Image",
              "qwen_image": "Qwen/Qwen-Image", "qwen_image:2512": "Qwen/Qwen-Image-2512",
              QWEN_21: "Qwen/Qwen-Image-2.1"}

# Short smoke runs; use Toolkit's model-specific loader settings, not its full-run step counts.
QUICK_PRESETS = {
    "flux": (300, 0.00025, 16, 768),
    "flux2_klein_4b": (250, 0.0001, 16, 512),
    "flux2_klein_9b": (100, 0.0001, 16, 512),
    "zimage_base": (500, 0.0001, 16, 512),
    "qwen_image": (500, 0.0001, 16, 512),
    "qwen_image:2512": (500, 0.0001, 16, 512),
    QWEN_21: (300, 0.0001, 16, 512),
    "sd15": (500, 0.0001, 16, 512),
    "sdxl": (500, 0.0001, 16, 768),
}


@lru_cache(maxsize=16)
def _toolkit_entries(path, version):
    # Read the declarative presets without executing Toolkit UI code.
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r'^  \{\s*\n\s*name: "([^"\n]+)",', text, flags=re.MULTILINE)
    entries = {}
    for name, block in zip(blocks[1::2], blocks[2::2]):
        label = re.search(r'^\s*label: "([^"\n]+)"', block, re.MULTILINE)
        group = re.search(r'^\s*group: "([^"\n]+)"', block, re.MULTILINE)
        repo = re.search(r'"config\.process\[0\]\.model\.name_or_path":\s*\[\s*"([\w.-]+/[\w.-]+)"', block)
        if label and group and re.fullmatch(r"[a-zA-Z0-9_.:-]+", name):
            entries[name] = (label[1], group[1], repo[1] if repo else "")
    return entries


def _safetensors_header(path):
    with Path(path).open("rb") as f:
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise ValueError("权重文件头不完整")
        size = int.from_bytes(size_bytes, "little")
        if not 2 <= size <= 100_000_000:
            raise ValueError("权重文件头大小无效")
        header = json.loads(f.read(size))
        file_size = Path(path).stat().st_size
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            if not 0 <= start <= end <= file_size - 8 - size:
                raise ValueError("权重数据不完整")
        return header


def validate_flux_checkpoint(path):
    try:
        header = _safetensors_header(path)
        prefix = 'model.diffusion_model.'
        required = {
            prefix + 'img_in.weight': [3072, 64],
            prefix + 'txt_in.weight': [3072, 4096],
            prefix + 'guidance_in.in_layer.weight': [3072, 256],
            prefix + 'final_layer.linear.weight': [64, 3072],
            'vae.decoder.conv_in.weight': [512, 16, 3, 3],
            'text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight': [49408, 768],
            'text_encoders.t5xxl.transformer.shared.weight': [32128, 4096],
        }
        if any(header.get(key, {}).get('shape') != shape for key, shape in required.items()):
            return ['需要 FLUX.1-dev 整合单文件，内含 Transformer、VAE、CLIP-L 和 T5-XXL 权重']
        if any(tensor['dtype'] not in {'F8_E4M3', 'F8_E5M2', 'BF16', 'F16', 'F32'}
               or key.endswith(('.scaled_fp8', '.scale_weight', '.weight_scale', '.scale_input', '.input_scale'))
               for key, tensor in header.items() if key != '__metadata__'):
            return ['不支持带缩放参数的 FP8 或 INT4 等量化格式，请选择普通 FP8 整合版']
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return [f'无法读取 FLUX.1-dev 单文件：{exc}']
    return []


def validate_zimage_transformer(path, base_path):
    if not path:
        return []
    file = Path(path)
    if not file.is_absolute() or file.suffix.lower() != ".safetensors" or not file.is_file():
        return ["请选择本机绝对路径的 Z-Image safetensors 权重文件"]
    try:
        folder = Path(base_path) / "transformer"
        selected = _safetensors_header(file)
        expected = {}
        indexes = list(folder.glob("*.safetensors.index.json"))
        if indexes:
            index = json.loads(indexes[0].read_text(encoding="utf-8"))["weight_map"]
            shard_paths = [folder / name for name in set(index.values())]
        else:
            shard_paths = list(folder.glob("*.safetensors"))
        for shard in shard_paths:
            expected.update(_safetensors_header(shard))
        keys = set(expected) - {"__metadata__"}
        actual = set(selected) - {"__metadata__"}
        if actual != keys:
            return ["所选权重与公共 Z-Image 模型的 Transformer 结构不一致"]
        if any(selected[key].get("shape") != expected[key].get("shape") for key in keys):
            return ["所选权重与公共 Z-Image 模型的张量尺寸不一致"]
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        return [f"无法检查 Z-Image 权重：{exc}"]
    return []


def training_models_dir(toolkit_path):
    root = Path(toolkit_path)
    unified = root.parent / "models" / "lora_training"
    if root.name.casefold() == "ai-toolkit" or unified.is_dir():
        return unified
    return root / "models"


def profiles(toolkit_path):
    models_dir = training_models_dir(toolkit_path)
    comfy_root = machine_paths.startup_comfy_root()
    flux_path = machine_paths.find_flux(comfy_root, machine_paths.settings().get('flux_model'))
    if flux_path is None:
        flux_path = (next(machine_paths.flux_candidates(comfy_root)) if comfy_root else
                     models_dir / "FLUX.1-dev")
    result = {
        "flux": {"label": "FLUX.1-dev", "path": str(flux_path),
                 "defaults": {"training_steps": 300, "learning_rate": 0.00025, "lora_rank": 16, "resolution": 768}},
        "flux2_klein_9b": {"label": "FLUX.2 Klein Base 9B", "path": str(models_dir / "FLUX.2-klein-base-9B"),
                          "defaults": {"training_steps": 1500, "learning_rate": 0.0001, "lora_rank": 32, "resolution": 768}},
        "zimage_base": {"label": "Z-Image Base", "path": str(models_dir / "Z-Image-Base"),
                        "defaults": {"training_steps": 600, "learning_rate": 0.0001, "lora_rank": 32, "resolution": 768}},
    }
    root = Path(toolkit_path)
    entries = {}
    for directory in ("extensions_built_in", "extensions"):
        for path in sorted((root / directory).glob("*/ui.tsx")):
            try:
                entries.update(_toolkit_entries(path, path.stat().st_mtime_ns))
            except (OSError, UnicodeError):
                continue
    if (root / "run.py").is_file():
        for name, label, repo in (("sd15", "SD 1.5", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
                                  ("sdxl", "SDXL", "stabilityai/stable-diffusion-xl-base-1.0")):
            entries.setdefault(name, (label, "image", repo))
    for name, (label, group, repo) in entries.items():
        name = "zimage_base" if name == "zimage" else name
        result.setdefault(name, {"label": label, "path": str(models_dir / (repo.split("/")[-1] or name.replace(":", "-"))),
                                 "defaults": {"training_steps": 800, "learning_rate": 0.0001, "lora_rank": 16, "resolution": 512 if name == "sd15" else 768}})
        result[name].update(group=group, repo=repo)
    for name, profile in result.items():
        profile.setdefault("group", "image")
        profile["supported"] = name in REPOS or name in DIFFUSERS
        profile["hidden"] = name in HIDDEN_MODELS
        if name == QWEN_21:
            profile.update(label="Qwen-Image-2.1", repo=MODELSCOPE[name])
        if name in QUICK_PRESETS:
            profile["defaults"] = dict(zip(("training_steps", "learning_rate", "lora_rank", "resolution"), QUICK_PRESETS[name]))
        profile["repo"] = profile.get("repo") or REPOS.get(name, "")
        profile["download_url"] = (f"https://modelscope.cn/models/{MODELSCOPE[name]}/files" if name in MODELSCOPE else
                                   "https://modelscope.cn/models?" + urlencode({"name": profile["repo"].split("/")[-1] or profile["label"]}))
        profile["download_direct"] = name in MODELSCOPE
    return result


def validate_model(model_type, model_path):
    root = Path(model_path)
    if model_type not in REPOS and model_type not in DIFFUSERS:
        return ["AI Toolkit 提供此底模，但当前图片批量训练页尚未接入它的训练配置"]
    if not root.is_absolute():
        return ["模型路径必须是本机绝对路径"]
    if model_type == 'flux' and root.suffix.lower() == '.safetensors' and not root.is_dir():
        return validate_flux_checkpoint(root)
    errors = []
    if model_type in ("flux2_klein_9b", "flux2_klein_4b"):
        weight = f"flux-2-klein-base-{model_type[-2:]}.safetensors"
        for name in (weight, "ae.safetensors", "qwen3/config.json", "qwen3/tokenizer_config.json", "qwen3/tokenizer.json", "qwen3/model.safetensors.index.json"):
            file = root / name
            if not file.is_file() or file.stat().st_size < 16:
                errors.append(f"缺少或未下载完成：{name}")
        expected_sizes = {"flux-2-klein-base-9b.safetensors": 18157185168, "ae.safetensors": 336211292,
                          "qwen3/model-00001-of-00005.safetensors": 3996250744,
                          "qwen3/model-00002-of-00005.safetensors": 3993160032,
                          "qwen3/model-00003-of-00005.safetensors": 3959604768,
                          "qwen3/model-00004-of-00005.safetensors": 3187841392,
                          "qwen3/model-00005-of-00005.safetensors": 1244659840}
        for name, size in (expected_sizes.items() if model_type.endswith("9b") else []):
            file = root / name
            if file.is_file() and file.stat().st_size != size:
                errors.append(f"文件大小不符，可能尚未下载完成：{name}")
        try:
            if not errors:
                config = json.loads((root / "qwen3/config.json").read_text(encoding="utf-8"))
                if config.get("model_type") != "qwen3" or config.get("hidden_size") != (4096 if model_type.endswith("9b") else 2560):
                    errors.append("文本编码器版本不符，需要对应的 Qwen3-4B 或 Qwen3-8B")
                for name in (weight, "ae.safetensors"):
                    if not set(_safetensors_header(root / name)) - {"__metadata__"}:
                        errors.append(f"权重不包含张量：{name}")
                _validate_shards(root / "qwen3", errors)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"无法读取模型组件：{exc}")
        return errors
    try:
        if not (root / "model_index.json").is_file():
            if model_type == "flux":
                return [f"此目录没有完整的 FLUX.1-dev Diffusers 训练模型：{root}（缺少 model_index.json）"]
            return ["模型目录不完整：缺少 model_index.json"]
        index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
        expected, components, tokenizers = DIFFUSERS.get(model_type, (
            "ZImagePipeline" if model_type == "zimage_base" else "FluxPipeline",
            "transformer vae text_encoder text_encoder_2" if model_type == "flux" else "transformer vae text_encoder",
            "tokenizer tokenizer_2" if model_type == "flux" else "tokenizer"))
        if index.get("_class_name") != expected:
            errors.append(f"模型类型不符，需要 {expected}")
        for component in components.split():
            folder = root / component
            if not (folder / "config.json").is_file():
                errors.append(f"缺少 {component}/config.json")
            if model_type != "flux":
                _validate_shards(folder, errors)
                continue
            indices = list(folder.glob("*.safetensors.index.json"))
            if indices:
                for shard_index in indices:
                    weight_map = json.loads(shard_index.read_text(encoding="utf-8"))["weight_map"]
                    for name in set(weight_map.values()):
                        shard = folder / name
                        if not shard.is_file() or shard.stat().st_size < 16:
                            errors.append(f"权重缺失或为空：{component}/{name}")
            elif not any(p.stat().st_size > 16 for p in folder.glob("*.safetensors")):
                errors.append(f"缺少 {component} 权重")
        for component in tokenizers.split():
            if not (root / component / "tokenizer_config.json").is_file():
                errors.append(f"缺少 {component}/tokenizer_config.json")
        if model_type == QWEN_21:
            for name in QWEN_21_PROCESSOR:
                file = root / "processor" / name
                if not file.is_file() or not file.stat().st_size:
                    errors.append(f"缺少或为空：processor/{name}")
            for component, key, value in (
                ("transformer", "_class_name", "QwenImage21Transformer2DModel"),
                ("text_encoder", "model_type", "qwen3_vl"),
                ("vae", "_class_name", "AutoencoderKLQwenImage21"),
            ):
                config = root / component / "config.json"
                if config.is_file() and json.loads(config.read_text(encoding="utf-8")).get(key) != value:
                    errors.append(f"{component} 版本不符，需要 {value}")
        if not (root / "scheduler" / "scheduler_config.json").is_file():
            errors.append("缺少 scheduler/scheduler_config.json")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"模型目录不完整：{exc}")
    return errors


def _validate_shards(folder, errors):
    indices = list(folder.glob("*.safetensors.index.json"))
    paths = set(folder.glob("*.safetensors")) if not indices else set()
    for index in indices:
        for name in set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("分片文件名无效")
            paths.add(folder / name)
    if not paths:
        errors.append(f"缺少 {folder.name} 权重")
    for path in sorted(paths):
        if not path.is_file():
            errors.append(f"缺少 {folder.name}/{path.name}")
        elif not set(_safetensors_header(path)) - {"__metadata__"}:
            errors.append(f"权重不包含张量：{folder.name}/{path.name}")


def resolve_model(params, toolkit_path):
    model_type = params.get("model_type", "flux")
    available = profiles(toolkit_path)
    if model_type not in available:
        raise ValueError("不支持的模型类型")
    profile = available[model_type]
    model_path = str(params.get("model_path") or profile["path"]).strip().strip('"')
    if not Path(model_path).is_absolute():
        raise ValueError("模型路径必须是本机绝对路径")
    errors = validate_model(model_type, model_path)
    transformer_path = str(params.get("transformer_path") or "").strip().strip('"')
    if model_type == "zimage_base" and transformer_path and not errors:
        errors.extend(validate_zimage_transformer(transformer_path, model_path))
    if errors:
        raise ValueError("；".join(errors[:8]))
    return model_type, model_path, profile


def validate_training(params, tasks):
    mode = params.get("training_mode")
    if mode not in (None, "quick", "standard"):
        raise ValueError("未知训练模式")
    if not tasks or any(not task.get("images") for task in tasks):
        raise ValueError("请至少选择一组有图片的训练任务")
    for task in tasks:
        is_edit = task.get("task_type") == "image_edit"
        if is_edit and params.get("model_type") not in EDIT_MODELS:
            raise ValueError("图像编辑配对需要选择 Qwen-Image-2.1 或 FLUX.2 Klein Base 9B")
        reference_count = None
        for image in task["images"]:
            refs = image.get("control_paths") or ([image["control_path"]] if image.get("control_path") else [])
            if is_edit:
                if not refs or any(not Path(ref).is_file() for ref in refs):
                    raise ValueError("编辑任务缺少输入原图")
                if reference_count is None:
                    reference_count = len(refs)
                if len(refs) != reference_count:
                    raise ValueError("同一编辑任务每组必须有相同数量的参考图")
            if not is_edit and refs:
                raise ValueError("图像配对任务类型无效，请重新扫描")
            if not Path(image["path"]).is_file():
                raise ValueError(f"图片不存在：{image['path']}")
            if not str(image.get("caption", "")).strip():
                raise ValueError("每张图片都需要非空标签")
    steps = int(params.get("training_steps", 300))
    rank = int(params.get("lora_rank", 16))
    resolution = int(params.get("resolution", 768))
    lr = float(params.get("learning_rate", 0.00025))
    if not 1 <= steps <= 50000 or rank not in (8, 16, 32, 64):
        raise ValueError("训练步数应在 1～50000，Rank 应为 8/16/32/64")
    auto_lr = mode == "standard" and params.get("optimizer") in ("prodigy", "prodigy8bit")
    if resolution not in (512, 768, 1024) or not math.isfinite(lr) or not (0.1 <= lr <= 10 if auto_lr else 0 < lr <= 0.01):
        raise ValueError("分辨率或学习率无效；Prodigy 学习率倍率应在 0.1～10")
    if mode == "standard" or params.get("model_type") == "flux2_klein_9b":
        accumulation = int(params.get("gradient_accumulation_steps", 1))
        save_every = int(params.get("save_every", 250 if steps >= 500 else steps))
        dropout = float(params.get("caption_dropout_rate", 0.0))
        timestep = params.get("timestep_type", "weighted")
        if not 1 <= accumulation <= 16 or not 1 <= save_every <= 50000:
            raise ValueError("梯度累积应在 1～16，保存间隔应在 1～50000")
        timestep_options = ("weighted", "linear", "sigmoid", "shift") if params.get("model_type") == QWEN_21 else ("weighted", "linear", "sigmoid")
        if not math.isfinite(dropout) or not 0 <= dropout <= 1 or timestep not in timestep_options:
            raise ValueError("标签丢弃率应在 0～1，且时间步采样必须为当前底模支持的方式")

    if mode == "standard":
        if params.get("optimizer", "adamw8bit") not in ("adamw8bit", "adam8bit", "adamw", "adam", "adafactor", "adagrad", "lion8bit", "ademamix8bit", "prodigy", "prodigy8bit"):
            raise ValueError("不支持的优化器")
        scheduler = params.get("lr_scheduler", "constant")
        if scheduler not in ("constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear"):
            raise ValueError("不支持的学习率调度器")
        d_coef = float(params.get("d_coef", 1.0))
        if not math.isfinite(d_coef) or not 0 < d_coef <= 10:
            raise ValueError("Prodigy D 系数需大于 0 且不超过 10")
        warmup = int(params.get("warmup_steps", 100))
        batch = int(params.get("batch_size", 1))
        decay = float(params.get("weight_decay", 0.01))
        grad = float(params.get("max_grad_norm", 1.0))
        if not 0 <= warmup <= 50000 or (scheduler == "constant_with_warmup" and warmup > steps) or not 1 <= batch <= 16:
            raise ValueError("预热步数需在 0 到训练步数之间，批大小需为 1～16")
        if not math.isfinite(decay) or not 0 <= decay <= 1 or not math.isfinite(grad) or not 0 <= grad <= 100:
            raise ValueError("权重衰减需在 0～1，梯度裁剪需在 0～100")
        for key in ("gradient_checkpointing", "cache_latents_to_disk"):
            if key in params and not isinstance(params[key], bool):
                raise ValueError(f"{key} 必须是开关值")


def build_config(run_name, output_base, images_dir, params, toolkit_path, control_dir=None):
    model_type, model_path, _ = resolve_model(params, toolkit_path)
    steps = int(params.get("training_steps", 300))
    rank = int(params.get("lora_rank", 16))
    is_base = model_type == "zimage_base"
    model = {"name_or_path": model_path, "quantize": True, "low_vram": True,
             "layer_offloading": False,
             "quantize_kwargs": {"quantize_device": "cuda", "keep_on_quantize_device": False}}
    train = {"batch_size": 1, "steps": steps, "gradient_accumulation_steps": 1,
             "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True,
             "noise_scheduler": "flowmatch", "optimizer": "adamw8bit",
             "lr": float(params.get("learning_rate", 0.00025)),
             "cache_text_embeddings": is_base, "dtype": "bf16", "disable_sampling": True}
    if is_base or model_type in ("flux2_klein_9b", "flux2_klein_4b") or model_type.startswith("qwen_image"):
        # The v2 loader supplies quantize_device itself; legacy FLUX kwargs
        # would pass that argument twice in quantize_module.
        model.pop("quantize_kwargs")
        model.update({"arch": "zimage" if is_base else model_type, "extras_name_or_path": model_path,
                      "quantize_te": True, "qtype": "qfloat8", "qtype_te": "qfloat8",
                      "model_kwargs": {"use_comfy_weights": False}})
        if is_base and params.get("transformer_path"):
            model["name_or_path"] = str(params["transformer_path"]).strip().strip('"')
        train.update({"timestep_type": "weighted", "unload_text_encoder": True, "cache_text_embeddings": True})
        if model_type == "flux2_klein_9b":
            model["model_kwargs"] = {"match_target_res": True}
    elif model_type in ("sdxl", "sd15"):
        model = {"name_or_path": model_path, "arch": model_type, "quantize": False, "quantize_te": False}
        train["noise_scheduler"] = "ddpm"
    else:
        model["is_flux"] = True
        if not Path(model_path).is_file():
            model["vae_path"] = str(Path(model_path) / "vae")
    if control_dir and model_type not in EDIT_MODELS:
        raise ValueError("图像编辑配对需要选择 Qwen-Image-2.1 或 FLUX.2 Klein Base 9B")
    dataset = {"folder_path": images_dir, "caption_ext": "txt", "caption_dropout_rate": 0.0,
               "shuffle_tokens": False, "cache_latents_to_disk": False,
               "resolution": [int(params.get("resolution", 768))], "bucket_no_upscale": True}
    if params.get("training_mode") == "quick" and model_type.startswith("qwen_image"):
        dataset["cache_latents_to_disk"] = True
    if control_dir:
        dataset["control_path"] = control_dir
    standard = params.get("training_mode") == "standard"
    if standard or model_type == "flux2_klein_9b":
        dataset["caption_dropout_rate"] = float(params.get("caption_dropout_rate", 0.0))
        train["gradient_accumulation_steps"] = int(params.get("gradient_accumulation_steps", 1))
        train["timestep_type"] = params.get("timestep_type", "weighted")
    if standard:
        scheduler = params.get("lr_scheduler", "constant")
        train.update({"optimizer": params.get("optimizer", "adamw8bit"),
                      "optimizer_params": {"weight_decay": float(params.get("weight_decay", 0.01))},
                      "lr_scheduler": scheduler,
                      "batch_size": int(params.get("batch_size", 1)),
                      "gradient_checkpointing": params.get("gradient_checkpointing", True),
                      "max_grad_norm": float(params.get("max_grad_norm", 1.0))})
        if train["optimizer"] in ("prodigy", "prodigy8bit"):
            train["optimizer_params"]["d_coef"] = float(params.get("d_coef", 1.0))
        if scheduler == "constant_with_warmup":
            train["lr_scheduler_params"] = {"num_warmup_steps": int(params.get("warmup_steps", 100))}
        dataset["cache_latents_to_disk"] = params.get("cache_latents_to_disk", False)
    if dataset["caption_dropout_rate"] > 0:
        # Toolkit skips caption dropout when text embeddings are cached.
        train["cache_text_embeddings"] = False
        train["unload_text_encoder"] = False
    if model_type == QWEN_21:
        model.update(qtype="convrot8", qtype_te="convrot8",
                     model_kwargs={"use_comfy_weights": False, "rgba": False})
        train.update(timestep_type="shift", unload_text_encoder=False, cache_text_embeddings=False)
    # The toolkit PEFT path forces alpha = rank for transformer LoRAs.
    alpha = rank
    save_every = int(params.get("save_every", 250 if steps >= 500 else steps)) if (standard or model_type == "flux2_klein_9b") else steps
    return {"job": "extension", "config": {"name": run_name, "process": [{
        "type": "sd_trainer", "training_folder": output_base, "device": "cuda:0",
        "network": {"type": "lora", "linear": rank, "linear_alpha": alpha},
        "save": {"dtype": "bfloat16" if (is_base or model_type == "flux2_klein_9b") else "float16", "save_every": save_every,
                 "max_step_saves_to_keep": 20 if (standard or model_type == "flux2_klein_9b") else 1},
        "datasets": [dataset],
        "train": train, "model": model}]}, "meta": {"name": run_name, "version": "1.1"}}
