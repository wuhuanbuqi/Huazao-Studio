# -*- coding: utf-8 -*-
"""
FLUX / Z-Image Base LoRA 训练工作站 (Standalone App) - Web 服务后端
彻底脱离 ComfyUI，直接驱动包内 ai-toolkit\run.py 训练引擎。
纯 Python 标准库编写，零额外依赖。
"""

import base64
import hashlib
import os
import sys
import json
import time
import re
import glob
import shutil
import socket
import threading
import subprocess
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import mimetypes
from model_profiles import QWEN_21, profiles, resolve_model, validate_model, validate_training, build_config, validate_zimage_transformer
import comfy_generation
import image_upscale
import captioner
from pathlib import Path
import glm_config
import mix_history
import model_downloads
import machine_paths
from lora_triggers import dataset_trigger, save_trigger

if sys.platform == 'win32':
    try:
        os.system('chcp 65001 >nul')
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PORT = 9099
UPDATE_PORT = 9101
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(SCRIPT_DIR, "web")

_LAUNCH_NOTICE_LINES = (
    "=" * 68,
    "   画造 Studio（Huazao Studio）v1.1.3 · 免费学习交流版",
    "=" * 68,
    "  开源地址：https://github.com/wuhuanbuqi/Huazao-Studio",
    "-" * 68,
    "  【重要声明 · 使用前请仔细阅读】",
    "  1. 本软件及前端工作台完全免费，源码公开仅用于个人学习、",
    "     技术研究与创作交流。",
    "  2. 严禁任何形式的商业使用、付费打包倒卖、去除版权声明或",
    "     修改官方联系方式后进行二次分发。",
    "  3. 若您是通过付费购买或收费代装获得本软件，说明您已遭遇",
    "     违规倒卖，请立即停止使用并联系原渠道申请退款。",
    "  4. 本软件按现状提供，请遵守当地法律法规合法使用。",
    "-" * 68,
    "  支持企业定制工作流程 · 商务合作：13912376903（微信同号）",
    "=" * 68,
)
_LAUNCH_NOTICE_TEXT = "\n".join(_LAUNCH_NOTICE_LINES)
_NOTICE_DIGEST = "6c44605edaa71829bb67e245cc82805c775e4e1d79aa6f200f8e0c90827c0929"


def _verify_release_integrity():
    if hashlib.sha256(_LAUNCH_NOTICE_TEXT.encode("utf-8")).hexdigest() != _NOTICE_DIGEST:
        raise RuntimeError("完整性校验失败：启动声明内容已被修改，拒绝启动前端。")
    index_path = Path(WEB_DIR) / "index.html"
    if not index_path.is_file():
        raise RuntimeError("完整性校验失败：缺少前端入口文件，拒绝启动。")
    html_raw = index_path.read_text(encoding="utf-8", errors="replace")
    html_clean = re.sub(r"<!--[\s\S]*?-->", "", html_raw)
    contact_css = re.search(r"\.settings-contact\s*\{([^}]*)\}", html_clean)
    if not contact_css:
        raise RuntimeError("完整性校验失败：设置页面官方联系信息样式缺失，拒绝启动前端。")
    css_body = re.sub(r"\s+", "", contact_css.group(1)).lower()
    if any(hide in css_body for hide in ("display:none", "visibility:hidden", "opacity:0", "font-size:0")):
        raise RuntimeError("完整性校验失败：设置页面官方联系信息已被隐藏，拒绝启动前端。")
    contact_block = re.search(
        r'<div([^>]*class=["\'][^"\']*settings-contact[^"\']*["\'][^>]*)>(.*?)<div[^>]*class=["\'][^"\']*settings-actions',
        html_clean,
        re.S,
    )
    if not contact_block:
        raise RuntimeError("完整性校验失败：设置页面官方联系信息模块已被删除，拒绝启动前端。")
    attrs = re.sub(r"\s+", "", contact_block.group(1)).lower()
    body = contact_block.group(2)
    if "hidden" in attrs or any(hide in attrs for hide in ("display:none", "visibility:hidden", "opacity:0")):
        raise RuntimeError("完整性校验失败：设置页面官方联系信息已被隐藏，拒绝启动前端。")
    if "支持企业定制工作流程" not in body or "商务合作联系电话：13912376903（微信同号）" not in body:
        raise RuntimeError("完整性校验失败：官方联系信息或定制说明已被删改，拒绝启动前端。")
INPUT_DIR = os.path.join(SCRIPT_DIR, "input")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
HISTORY_DIR = os.path.join(SCRIPT_DIR, "history")
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")
for _dir in (INPUT_DIR, OUTPUT_DIR, HISTORY_DIR, CACHE_DIR):
    os.makedirs(_dir, exist_ok=True)

CATALOG_FILENAME = "训练记录.md"
BATCH_NOTE_FILENAME = "批次说明.md"
HISTORY_BATCH_LABEL = "历史输出（未分批）"
REGISTRY_PATH = os.path.join(SCRIPT_DIR, "realtime-lora-captioner", "lora-registry.md")
LEGACY_TRIGGER_BRANDS = {
    "AAD01": "奥迪",
    "HPZ01": "高合",
    "w3dg3ev": "现代",
}

ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;?]*[a-zA-Z]')
PROGRESS_RE = re.compile(r'\d+%\|.*?\|\s*(\d+)/(\d+)')
RATE_RE = re.compile(r'([0-9.]+)\s*(it/s|s/it)')
ETA_RE = re.compile(r'<([0-9:]+)')
LOSS_RE = re.compile(r'loss[:=]\s*([-+0-9.eE]+)', re.IGNORECASE)

def parse_progress_line(line):
    line = ANSI_ESCAPE_RE.sub('', line)
    m = PROGRESS_RE.search(line)
    if not m:
        return None
    rate = RATE_RE.search(line)
    eta = ETA_RE.search(line)
    loss = LOSS_RE.search(line)
    return {
        "step": int(m.group(1)),
        "total": int(m.group(2)),
        "eta": eta.group(1) if eta else "",
        "speed": f"{rate.group(1)}{rate.group(2)}" if rate else "",
        "loss": float(loss.group(1)) if loss else 0.0
    }

def detect_ai_toolkit_path():
    # 便携包优先使用自带的 ai-toolkit，找不到时再兼容旧的外部安装
    candidates = [
        os.path.join(SCRIPT_DIR, "ai-toolkit"),
        r"E:\ai-toolkit",
        r"D:\ai-toolkit",
        r"C:\ai-toolkit",
    ]
    for p in candidates:
        if os.path.exists(os.path.join(p, "run.py")):
            return p
    return candidates[0]

AI_TOOLKIT_PATH = detect_ai_toolkit_path()
VENV_PYTHON = os.path.join(AI_TOOLKIT_PATH, "venv", "Scripts", "python.exe")
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable

def check_system_environment(model_type="flux", model_path="", transformer_path="", model_paths=None):
    toolkit_ok = os.path.exists(os.path.join(AI_TOOLKIT_PATH, "run.py"))
    python_ok = os.path.exists(VENV_PYTHON)
    available = profiles(AI_TOOLKIT_PATH)
    profile = available.get(model_type, available["flux"])
    selected_path = (model_path or profile["path"]).strip().strip('"')
    transformer_path = transformer_path.strip().strip('"')
    model_errors = validate_model(model_type, selected_path)
    if model_type == "zimage_base" and transformer_path and not model_errors:
        model_errors.extend(validate_zimage_transformer(transformer_path, selected_path))
    model_ok = not model_errors and model_type in available
    
    gpu_info = "未检测到 NVIDIA GPU"
    vram_status = "无法读取显存信息"
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
        if res.returncode == 0 and res.stdout.strip():
            parts = [x.strip() for x in res.stdout.strip().split(",")]
            if len(parts) >= 3:
                gpu_name, total_mb, free_mb = parts[0], parts[1], parts[2]
                gpu_info = f"{gpu_name} ({round(float(total_mb)/1024, 1)}GB)"
                vram_status = f"可用显存: {round(float(free_mb)/1024, 1)} GB"
    except Exception:
        pass

    gpu_ready = gpu_info != "未检测到 NVIDIA GPU"
    for name, item in available.items():
        item['local_ready'] = False
        if not (item['supported'] and not item['hidden'] and toolkit_ok and python_ok and gpu_ready):
            continue
        candidate = (model_paths or {}).get(name)
        if name == model_type:
            item['local_ready'] = model_ok
        else:
            try:
                item['local_ready'] = not validate_model(name, candidate if isinstance(candidate, str) and candidate else item['path'])
            except (ValueError, OSError):
                pass

    return {
        "ready": toolkit_ok and python_ok and model_ok,
        "models": available,
        "model_type": model_type,
        "model_path": selected_path,
        "model_errors": model_errors,
        "toolkit_path": AI_TOOLKIT_PATH,
        "python_path": VENV_PYTHON,
        "gpu_info": gpu_info,
        "vram_status": vram_status,
        "input_dir": INPUT_DIR,
        "output_dir": OUTPUT_DIR,
        "history_dir": HISTORY_DIR
    }

def scan_edit_pairs(folder):
    """Detect numbered start/end pairs as one image-editing task."""
    names = os.listdir(folder)
    image_names = [n for n in names if n.lower().endswith(IMAGE_EXTENSIONS)]
    ends = {}
    starts = {}
    for name in image_names:
        stem = os.path.splitext(name)[0]
        m = re.fullmatch(r"(.+)_end", stem, re.IGNORECASE)
        if m:
            ends.setdefault(m.group(1), []).append(name)
        m = re.fullmatch(r"(.+)_start(?:_(\d+))?", stem, re.IGNORECASE)
        if m:
            starts.setdefault(m.group(1), []).append((m.group(2), name))
    if not ends and not starts:
        return None
    if set(ends) != set(starts):
        raise ValueError("编辑配对不完整：每组需要一个编号_end 和一个编号_start_1 图片")
    images = []
    reference_count = None
    for key in sorted(ends, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)):
        refs = starts[key]
        numbered = [(int(num) if num is not None else 1, name) for num, name in refs]
        numbered.sort()
        if len(ends[key]) != 1 or [n for n, _ in numbered] != list(range(1, len(numbered) + 1)):
            raise ValueError(f"编辑配对 {key} 需要一张 end，start 编号从 1 连续且不能重复")
        if reference_count is None:
            reference_count = len(numbered)
        if len(numbered) != reference_count:
            raise ValueError("同一编辑任务每组必须有相同数量的参考图")
        caption_path = os.path.join(folder, key + ".txt")
        if not os.path.isfile(caption_path):
            raise ValueError(f"编辑配对 {key} 缺少提示词 {key}.txt")
        with open(caption_path, encoding="utf-8-sig") as f:
            caption = f.read().strip()
        images.append({"index": len(images) + 1, "path": os.path.join(folder, ends[key][0]),
                       "control_path": os.path.join(folder, numbered[0][1]),
                       "control_paths": [os.path.join(folder, name) for _, name in numbered],
                       "filename": ends[key][0], "caption": caption})
    return {"task_name": os.path.basename(os.path.normpath(folder)), "folder_path": folder,
            "task_type": "image_edit", "num_images": len(images), "images": images, "selected": True}


def scan_single_task(folder, mode="auto"):
    """Treat images directly inside one selected folder as a single task."""
    if not os.path.isdir(folder):
        return None
    edit_task = scan_edit_pairs(folder)
    if edit_task:
        return edit_task
    images = [os.path.join(folder, name) for name in sorted(os.listdir(folder))
              if name.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(folder, name))]
    if not images:
        return None
    selected_images = images[:int(mode)] if mode in ("1", "2", "3", "4") else images
    common_prompt = ""
    prompt_txt = os.path.join(folder, "prompt.txt")
    if os.path.isfile(prompt_txt):
        try:
            with open(prompt_txt, "r", encoding="utf-8-sig") as tf:
                common_prompt = tf.read().strip()
        except (OSError, UnicodeError):
            pass
    images_info = []
    for idx, img_path in enumerate(selected_images, 1):
        base_txt = os.path.splitext(img_path)[0] + ".txt"
        caption = ""
        if os.path.isfile(base_txt):
            try:
                with open(base_txt, "r", encoding="utf-8-sig") as tf:
                    caption = tf.read().strip()
            except (OSError, UnicodeError):
                pass
        images_info.append({"index": idx, "path": img_path, "filename": os.path.basename(img_path),
                            "caption": caption or common_prompt})
    return {"task_name": os.path.basename(os.path.normpath(folder)), "folder_path": folder,
            "num_images": len(images_info), "images": images_info, "selected": True}


def scan_folder_tasks(batch_root_dir, mode="auto", scope="children"):
    if not os.path.isdir(batch_root_dir):
        return []
    if scope == "single":
        task = scan_single_task(batch_root_dir, mode)
        return [task] if task else []
    if scope != "children":
        raise ValueError("未知的扫描方式")
    direct_edit = scan_edit_pairs(batch_root_dir)
    if direct_edit:
        return [direct_edit]
    tasks = []
    for item in sorted(os.listdir(batch_root_dir)):
        sub_path = os.path.join(batch_root_dir, item)
        if os.path.isdir(sub_path):
            task = scan_single_task(sub_path, mode)
            if task:
                tasks.append(task)
    return tasks

INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

def sanitize_file_component(value, max_len=80):
    text = INVALID_FILENAME_RE.sub("_", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip().strip(".")
    return text[:max_len].rstrip(" .") or "task"

def build_model_name(task):
    task_name = sanitize_file_component(task.get("task_name", "task"))
    trigger = dataset_trigger(task.get("images", []))
    return f"{trigger}-{task_name}" if trigger else task_name


def export_lora_assets(source, target, task):
    target = Path(target)
    trigger = save_trigger(target, dataset_trigger(task["images"]))
    cover = Path(task["images"][0]["path"])
    shutil.copyfile(cover, target.with_suffix(cover.suffix.lower()))
    # Publish the weight last so the library never sees a half-copied model.
    temporary = target.with_suffix(".safetensors.part")
    try:
        shutil.copy2(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return trigger


def load_brand_pinyin_map():
    mapping = {}
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("|"):
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) < 2:
                    continue
                brand, pinyin = cells[0], cells[1]
                if not brand or brand in ("品牌", "---") or not re.fullmatch(r"[A-Z]+", pinyin):
                    continue
                mapping[pinyin] = brand
    except Exception:
        pass
    return mapping


def split_output_model_name(filename):
    stem = os.path.splitext(filename)[0]
    if "-" in stem:
        trigger, model = stem.split("-", 1)
        return trigger.strip(), model.strip(), stem
    return "", stem, stem


def resolve_output_brand(trigger, brand_map):
    if trigger in LEGACY_TRIGGER_BRANDS:
        return LEGACY_TRIGGER_BRANDS[trigger]
    match = re.fullmatch(r"[JMSK]([A-Z]+)\d{2,}", trigger)
    if not match:
        match = re.fullmatch(r"([A-Z]+)\d{2,}", trigger)
    if match:
        return brand_map.get(match.group(1), "未识别品牌")
    return "未识别品牌"


def collect_output_models(save_dir):
    save_dir = os.path.abspath(save_dir)
    brand_map = load_brand_pinyin_map()
    records = []
    if not os.path.isdir(save_dir):
        return records
    for root, dirs, files in os.walk(save_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        rel_dir = os.path.relpath(root, save_dir)
        if rel_dir == ".":
            batch_name = HISTORY_BATCH_LABEL
        else:
            first_part = rel_dir.split(os.sep)[0]
            batch_name = HISTORY_BATCH_LABEL if first_part == HISTORY_BATCH_LABEL else first_part
        for filename in files:
            if not filename.lower().endswith(".safetensors"):
                continue
            path = os.path.join(root, filename)
            trigger, model, stem = split_output_model_name(filename)
            mtime = os.path.getmtime(path)
            records.append({
                "file_name": filename,
                "path": path,
                "stem": stem,
                "trigger": trigger,
                "model": model,
                "brand": resolve_output_brand(trigger, brand_map),
                "batch": batch_name,
                "mtime": mtime,
                "mtime_text": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
            })
    records.sort(key=lambda item: (item["mtime"], item["stem"].lower()))
    return records


def format_batch_span(items):
    times = [item["mtime"] for item in items]
    start = time.strftime("%Y-%m-%d %H:%M", time.localtime(min(times)))
    end = time.strftime("%Y-%m-%d %H:%M", time.localtime(max(times)))
    return start if start == end else f"{start} ~ {end}"


def write_batch_note(batch_dir, batch_started_at, params):
    files = sorted(
        (name for name in os.listdir(batch_dir) if name.lower().endswith(".safetensors")),
        key=lambda name: os.path.getmtime(os.path.join(batch_dir, name)),
    )
    if not files:
        return
    brand_map = load_brand_pinyin_map()
    lines = [
        f"# 训练批次 {os.path.basename(batch_dir)}",
        "",
        f"- 开始时间：{batch_started_at or '未知'}",
        f"- 最后更新：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 模型数量：{len(files)}",
    ]
    if params:
        lines.extend([
            f"- 训练模式：{params.get('training_mode', 'legacy')}",
            f"- 底模类型：{params.get('model_type', 'flux')}",
            f"- 底模路径：{params.get('model_path', '-')}",
            f"- 训练步数：{params.get('training_steps', '-')}",
            f"- 学习率：{params.get('learning_rate', '-')}",
            f"- LoRA Rank：{params.get('lora_rank', '-')}",
            f"- 分辨率：{params.get('resolution', '-')}",
        ])
        if params.get("transformer_path"):
            lines.append(f"- Z-Image 微调权重：{params['transformer_path']}")
    lines.extend([
        "",
        "## 模型列表",
        "",
        "| 品牌 | 触发词 | 模型 | 完成时间 |",
        "|---|---|---|---|",
    ])
    for name in files:
        path = os.path.join(batch_dir, name)
        trigger, model, stem = split_output_model_name(name)
        brand = resolve_output_brand(trigger, brand_map)
        mtime_text = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
        lines.append(f"| {brand} | `{trigger or '-'}` | {model} | {mtime_text} |")
    lines.append("")
    with open(os.path.join(batch_dir, BATCH_NOTE_FILENAME), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def write_training_catalog(save_dir, batch_dir=None, batch_started_at="", params=None):
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    records = collect_output_models(save_dir)
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    brand_groups = {}
    batch_groups = {}
    for item in records:
        brand_groups.setdefault(item["brand"], []).append(item)
        batch_groups.setdefault(item["batch"], []).append(item)

    brand_names = sorted(brand_groups, key=lambda name: (-len(brand_groups[name]), name))
    batch_names = [name for name in batch_groups if name != HISTORY_BATCH_LABEL]
    batch_names.sort(key=lambda name: min(item["mtime"] for item in batch_groups[name]), reverse=True)
    history_items = batch_groups.get(HISTORY_BATCH_LABEL, [])

    lines = [
        "# LoRA 训练记录",
        "",
        f"最后更新：{now}",
        "",
        f"- 已训练模型：**{len(records)}** 个",
        f"- 涉及品牌：**{len(brand_groups)}** 个",
        f"- 批次文件夹：**{len(batch_names)}** 个",
    ]
    if history_items:
        lines.append(f"- 历史输出（未分批）：**{len(history_items)}** 个")
    lines.extend([
        "",
        "## 品牌目录",
        "",
        "| 品牌 | 数量 | 触发词 | 已训练模型 |",
        "|---|---:|---|---|",
    ])
    for brand in brand_names:
        items = brand_groups[brand]
        triggers = sorted({item["trigger"] for item in items if item["trigger"]})
        models = "、".join(item["stem"] for item in items)
        lines.append(f"| {brand} | {len(items)} | {'、'.join(triggers) if triggers else '-'} | {models} |")

    lines.extend([
        "",
        "## 批次目录",
        "",
        "| 批次 | 数量 | 完成时间 |",
        "|---|---:|---|",
    ])
    for batch in batch_names:
        items = batch_groups[batch]
        lines.append(f"| {batch} | {len(items)} | {format_batch_span(items)} |")
    if history_items:
        lines.append(f"| {HISTORY_BATCH_LABEL} | {len(history_items)} | {format_batch_span(history_items)} |")

    lines.extend(["", "## 按批次明细", ""])
    for batch in batch_names:
        items = sorted(batch_groups[batch], key=lambda item: item["mtime"])
        lines.append(f"### {batch}（{len(items)}）")
        for item in items:
            lines.append(f"- `{item['stem']}` · {item['brand']} · {item['mtime_text']}")
        lines.append("")
    if history_items:
        items = sorted(history_items, key=lambda item: item["mtime"])
        lines.append(f"### {HISTORY_BATCH_LABEL}（{len(items)}）")
        for item in items:
            lines.append(f"- `{item['stem']}` · {item['brand']} · {item['mtime_text']}")
        lines.append("")

    catalog_path = os.path.join(save_dir, CATALOG_FILENAME)
    with open(catalog_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    if batch_dir and os.path.isdir(batch_dir):
        write_batch_note(batch_dir, batch_started_at, params)
    return catalog_path


def archive_used_dataset(task):
    """Move a successfully trained dataset to history; leave history sources in place."""
    source_input = task.get("folder_path", "")
    if not source_input or not os.path.isabs(source_input):
        raise ValueError("训练集路径无效，未归档")
    source = os.path.realpath(source_input)
    history = os.path.realpath(HISTORY_DIR)
    source_key = os.path.normcase(source)
    history_key = os.path.normcase(history)

    def is_within(path, parent):
        try:
            return os.path.commonpath([path, parent]) == parent
        except ValueError:
            return False

    if is_within(source_key, history_key):
        return None
    # Never move a drive root, the project, its parent, or standard shared roots.
    protected = [SCRIPT_DIR, INPUT_DIR, OUTPUT_DIR, CACHE_DIR, os.path.expanduser("~"),
                 os.path.join(os.path.expanduser("~"), "Desktop"), os.environ.get("SystemRoot", "")]
    if source_key == os.path.normcase(os.path.splitdrive(source)[0] + os.sep):
        raise ValueError("不能归档磁盘根目录")
    if any(p and (source_key == os.path.normcase(os.path.realpath(p)) or
                  is_within(os.path.normcase(os.path.realpath(p)), source_key)) for p in protected):
        raise ValueError("不能归档项目或系统公共目录，请选择具体训练集文件夹")
    if is_within(history_key, source_key):
        raise ValueError("训练集目录包含 history，不能归档")
    if not os.path.isdir(source):
        raise ValueError("训练集目录不存在，未归档")
    # Do not move a link target instead of the folder the user selected.
    if os.path.normcase(os.path.abspath(source_input)) != source_key:
        raise ValueError("训练集路径包含链接或联接，未自动归档")

    os.makedirs(history, exist_ok=True)
    base_name = os.path.basename(os.path.normpath(source))
    dest = os.path.join(history, base_name)
    if os.path.exists(dest):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        dest = os.path.join(history, f"{base_name}_{stamp}")
        suffix = 2
        while os.path.exists(dest):
            dest = os.path.join(history, f"{base_name}_{stamp}_{suffix}")
            suffix += 1
    if not is_within(os.path.normcase(os.path.abspath(dest)), history_key):
        raise ValueError("归档目标不在 history 内")
    shutil.move(source, dest)
    return dest

def choose_folder_dialog():
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    if not os.path.exists(desktop):
        desktop = os.path.expanduser("~")

    if sys.platform == 'win32':
        try:
            ps_cmd = (
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$owner = New-Object System.Windows.Forms.Form; "
                "$owner.TopMost = $true; $owner.ShowInTaskbar = $false; $owner.Opacity = 0; "
                "$owner.Show(); $owner.Activate(); "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$f.Description = '请选择文件夹'; "
                "$f.SelectedPath = [Environment]::GetFolderPath('Desktop'); "
                "$f.ShowNewFolderButton = $true; "
                "if($f.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK){ [Console]::Write($f.SelectedPath) }; "
                "$f.Dispose(); $owner.Dispose()"
            )
            res = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps_cmd],
                                 capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
            if res.returncode == 0:
                return res.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise RuntimeError('系统文件夹选择窗口未能返回，请直接输入或粘贴文件夹路径。')

    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        selected = filedialog.askdirectory(title="请选择文件夹", initialdir=desktop)
        root.destroy()
        return selected.strip() if selected else ""
    except Exception:
        return ""


def choose_safetensors_dialog(all_files=False):
    if sys.platform != "win32":
        return ""
    command = ("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); "
               "Add-Type -AssemblyName System.Windows.Forms; "
               "$f = New-Object System.Windows.Forms.OpenFileDialog; "
               "$f.Title = '选择 Safetensors 模型权重'; "
               + ("$f.Filter = '所有文件 (*.*)|*.*'; " if all_files else "$f.Filter = 'Safetensors (*.safetensors)|*.safetensors'; ") +
               "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($f.FileName) }")
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", command],
                                capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""

_RAISE_EXPLORER_WINDOW = r'''
$ErrorActionPreference = 'Stop'
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class ExplorerFocus {
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool ShowWindowAsync(IntPtr hwnd, int command);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern int GetWindowLong(IntPtr hwnd, int index);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr hwnd, IntPtr after, int x, int y, int cx, int cy, uint flags);
    public static void Raise(IntPtr hwnd) {
        if (IsIconic(hwnd)) ShowWindowAsync(hwnd, 9); // SW_RESTORE
        if (SetForegroundWindow(hwnd)) return;
        // Windows can deny focus to a background process. Raise the window without retaining topmost state.
        if ((GetWindowLong(hwnd, -20) & 8) == 0) {
            if (SetWindowPos(hwnd, new IntPtr(-1), 0, 0, 0, 0, 0x13))
                SetWindowPos(hwnd, new IntPtr(-2), 0, 0, 0, 0, 0x13);
        }
    }
}
"@
$shell = New-Object -ComObject Shell.Application
$target = [IO.Path]::GetFullPath($env:HUAZAO_EXPLORER_FOLDER).TrimEnd('\')
$deadline = [DateTime]::UtcNow.AddSeconds(4)
do {
    foreach ($window in $shell.Windows()) {
        try {
            if ([IO.Path]::GetFileName($window.FullName) -ine 'explorer.exe') { continue }
            $folder = $window.Document.Folder.Self.Path
            if (!$folder -or ![IO.Path]::IsPathRooted($folder)) { continue }
            if ([IO.Path]::GetFullPath($folder).TrimEnd('\') -ieq $target -and $window.HWND) {
                [ExplorerFocus]::Raise([IntPtr]([long]$window.HWND))
                exit
            }
        } catch { continue }
    }
    Start-Sleep -Milliseconds 120
} while ([DateTime]::UtcNow -lt $deadline)
'''


def raise_explorer_window(directory):
    command = base64.b64encode(_RAISE_EXPLORER_WINDOW.encode('utf-16-le')).decode('ascii')
    try:
        subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-STA', '-EncodedCommand', command],
            env=dict(os.environ, HUAZAO_EXPLORER_FOLDER=str(directory)),
            creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=7,
        )
    except (OSError, subprocess.TimeoutExpired):
        # Opening the folder should still work if the optional foreground request fails.
        pass


def open_output_directory(target):
    if not isinstance(target, str) or not target.strip():
        raise ValueError('本次训练的输出目录尚未就绪')
    directory = Path(target.strip().strip('"'))
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError(f'输出目录不存在：{directory}')
    directory = directory.resolve()
    if sys.platform == 'win32':
        subprocess.Popen(['explorer.exe', str(directory)])
        raise_explorer_window(directory)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(directory.resolve())])
    return str(directory)


class TrainingManager:
    def __init__(self):
        # 可重入锁：stop_training 与队列收尾会在持锁状态下调用 add_log
        self.lock = threading.RLock()
        self.worker_thread = None
        self.current_process = None
        self.is_running = False
        self.stop_requested = False
        self.stop_remaining = False
        self.suspended_processes = []
        
        self.status = {
            "state": "idle",
            "current_task_name": "",
            "queue_current": 0,
            "queue_total": 0,
            "step": 0,
            "total_steps": 300,
            "percent": 0,
            "loss": 0.0,
            "speed": "",
            "eta": "",
            "logs": [],
            "completed_files": [],
            "batch_name": "",
            "batch_dir": "",
            "catalog_path": "",
            "error_msg": ""
        }

    def get_status(self):
        with self.lock:
            # 浅拷贝字典，logs 只取最新 30 行
            st = dict(self.status)
            st["logs"] = list(self.status["logs"][-30:])
            st['can_pause'] = (st['state'] == 'training' and self.current_process is not None
                               and self.current_process.returncode is None)
            return st

    def add_log(self, text):
        with self.lock:
            self.status["logs"].append(text)
            if len(self.status["logs"]) > 100:
                self.status["logs"] = self.status["logs"][-100:]

    def start_training(self, tasks, params):
        try:
            validate_training(params, tasks)
            model_type, model_path, _ = resolve_model(params, AI_TOOLKIT_PATH)
            params = dict(params, model_type=model_type, model_path=model_path)
            destination = params.get("output_destination", "folder")
            if destination == "library" and params.get("copy_to_pool"):
                raise ValueError("自动复制到卡池时，请选择保存到指定目录以保留备份")
            if destination == "library":
                if comfy_generation.MODEL_DIR is None:
                    raise ValueError("未配置 ComfyUI 模型库，请先连接 ComfyUI 或选择指定目录")
                params["save_dir"] = str(comfy_generation.MODEL_DIR / "训练产物" / model_type.replace(":", "-"))
            elif destination != "folder":
                raise ValueError("未知的输出方式")
            if params.get("copy_to_pool"):
                if comfy_generation.MODEL_DIR is None:
                    raise ValueError("未配置 ComfyUI 模型库，无法自动复制到卡池")
                params["pool_dir"] = str(comfy_generation.MODEL_DIR)
            save_dir = Path(str(params.get("save_dir") or OUTPUT_DIR).strip().strip('"') or OUTPUT_DIR)
            if not save_dir.is_absolute():
                raise ValueError("输出目录必须是本机绝对路径")
            save_dir.mkdir(parents=True, exist_ok=True)
            params["save_dir"] = str(save_dir)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return False, str(exc)
        with self.lock:
            if self.is_running:
                return False, "已有训练任务正在进行中！"
            self.is_running = True
            self.stop_requested = False
            self.stop_remaining = False
            self.status = {
                "state": "training",
                "current_task_name": "",
                "queue_current": 0,
                "queue_total": len(tasks),
                "step": 0,
                "total_steps": int(params.get("training_steps", 300)),
                "percent": 0,
                "loss": 0.0,
                "speed": "",
                "eta": "",
                "logs": [f"[{time.strftime('%H:%M:%S')}] 任务队列初始化，共包含 {len(tasks)} 组待训练任务。"],
                "completed_files": [],
                "batch_name": "",
                "batch_dir": "",
                "catalog_path": "",
                "error_msg": ""
            }

        self.worker_thread = threading.Thread(target=self._run_queue, args=(tasks, params), daemon=True)
        self.worker_thread.start()
        return True, "已启动训练任务队列！"

    def set_training_paused(self, pause):
        try:
            import psutil
        except ImportError:
            return False, '当前运行环境缺少 psutil，无法控制训练进程'

        with self.lock:
            expected = 'training' if pause else 'paused'
            process = self.current_process
            if not self.is_running or self.status['state'] != expected or process is None or process.poll() is not None:
                return False, '当前没有可暂停的训练进程' if pause else '当前没有可继续的训练进程'
            try:
                if pause:
                    root = psutil.Process(process.pid)
                    pending = [root]
                    while pending:
                        child = pending.pop()
                        try:
                            child.suspend()
                        except psutil.NoSuchProcess:
                            if child == root:
                                raise
                        else:
                            self.suspended_processes.append(child)
                            pending.extend(child.children())
                else:
                    self._resume_suspended(psutil)
            except (psutil.Error, OSError) as exc:
                if pause:
                    try:
                        self._resume_suspended(psutil)
                    except (psutil.Error, OSError):
                        self.status['state'] = 'paused'
                return False, f'无法{"暂停" if pause else "继续"}训练：{exc}'
            self.status['state'] = 'paused' if pause else 'training'
            message = '训练已暂停' if pause else '训练已继续'
            self.add_log(f"[{time.strftime('%H:%M:%S')}] {message}")
            return True, message

    def _resume_suspended(self, psutil):
        # Resume children before their parent, and retain handles for retry on failure.
        while self.suspended_processes:
            process = self.suspended_processes[-1]
            try:
                process.resume()
            except psutil.NoSuchProcess:
                pass
            self.suspended_processes.pop()

    def stop_training(self):
        with self.lock:
            if not self.is_running:
                return True, "当前没有运行中的任务"
            self.stop_requested = True
            self.status["state"] = "stopping"
            self.add_log(f"[{time.strftime('%H:%M:%S')}] 收到用户中止请求，正在停止当前进程...")
            process = self.current_process
        if process:
            try:
                # Windows 下使用 taskkill /F /T 强行终止进程树以释放 GPU 显存
                if sys.platform == 'win32':
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, timeout=10)
            except Exception:
                pass
            try:
                process.kill()
            except Exception:
                pass
        return True, "已发送中止指令"

    def stop_remaining_training(self):
        with self.lock:
            if not self.is_running or self.stop_requested:
                return True, '没有可取消的后续任务'
            if self.status['queue_total'] <= max(1, self.status['queue_current']):
                return True, '没有后续任务'
            self.stop_remaining = True
            self.status['stop_remaining'] = True
            return True, '当前训练会继续，后续训练已取消'

    def _run_queue(self, tasks, params):
        training_steps = int(params.get("training_steps", 300))
        learning_rate = float(params.get("learning_rate", 0.00025))
        lora_rank = int(params.get("lora_rank", 16))
        resolution = int(params.get("resolution", 1024))
        save_dir = params.get("save_dir", "").strip().strip('"').strip("'")
        if not save_dir:
            save_dir = OUTPUT_DIR
        save_dir = os.path.abspath(save_dir)
        os.makedirs(save_dir, exist_ok=True)

        batch_name = time.strftime("%Y-%m-%d_%H-%M-%S") + ({"zimage_base": "_zimage-base", "flux2_klein_9b": "_flux2-klein-9b", QWEN_21: "_qwen-image-2.1"}.get(params.get("model_type"), "_flux"))
        batch_dir = os.path.join(save_dir, batch_name)
        batch_started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        batch_params = {
            "model_type": params["model_type"],
            "model_path": params["model_path"],
            "training_steps": training_steps,
            "learning_rate": learning_rate,
            "lora_rank": lora_rank,
            "resolution": resolution,
            "training_mode": params.get("training_mode", "legacy"),
        }
        if params.get("transformer_path"):
            batch_params["transformer_path"] = params["transformer_path"]
        if params.get("training_mode") == "standard" or params["model_type"] == "flux2_klein_9b":
            for key in ("save_every", "gradient_accumulation_steps", "timestep_type", "caption_dropout_rate", "optimizer", "lr_scheduler", "warmup_steps", "batch_size", "weight_decay", "max_grad_norm", "gradient_checkpointing", "cache_latents_to_disk", "d_coef"):
                if key in params:
                    batch_params[key] = params[key]
        os.makedirs(batch_dir, exist_ok=True)
        with self.lock:
            self.status["batch_name"] = batch_name
            self.status["batch_dir"] = batch_dir
            self.status["catalog_path"] = os.path.join(save_dir, CATALOG_FILENAME)
        self.add_log(f"[{time.strftime('%H:%M:%S')}] 本批次输出目录: {batch_dir}")
        self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练记录文件: {os.path.join(save_dir, CATALOG_FILENAME)}")

        self.add_log(f"底模：{params['model_type']} | {params['model_path']}")
        if params.get("transformer_path"):
            self.add_log(f"Z-Image 微调权重：{params['transformer_path']}")
        run_script = os.path.join(AI_TOOLKIT_PATH, "run.py")
        output_base = os.path.join(AI_TOOLKIT_PATH, "output")
        os.makedirs(output_base, exist_ok=True)

        for q_idx, task in enumerate(tasks, 1):
            task_name = task["task_name"]
            with self.lock:
                if self.stop_requested or (q_idx > 1 and self.stop_remaining):
                    break
                self.status["current_task_name"] = task_name
                self.status["queue_current"] = q_idx
                self.status["step"] = 0
                self.status["total_steps"] = training_steps
                self.status["percent"] = 0
                self.status["loss"] = 0.0
                self.status["speed"] = "模型加载与显存量化中"
                self.status["eta"] = "--"

            self.add_log("=" * 60)
            self.add_log(f"[{time.strftime('%H:%M:%S')}] 开始训练第 [{q_idx}/{len(tasks)}] 组: {task_name}")

            # 准备训练数据文件夹
            # 为保证标签与界面编辑内容完全一致，建立专属训练数据目录
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            run_name = f"{task_name}_{timestamp}"
            task_train_dir = os.path.join(output_base, f"temp_{run_name}")
            images_dir = os.path.join(task_train_dir, "images")
            os.makedirs(images_dir, exist_ok=True)
            task_started = False
            task_completed = False

            try:
                control_dir = None
                if task.get("task_type") == "image_edit":
                    first = task["images"][0]
                    count = len(first.get("control_paths") or [first["control_path"]])
                    control_dirs = [os.path.join(task_train_dir, f"controls_{i + 1}") for i in range(count)]
                    for path in control_dirs:
                        os.makedirs(path, exist_ok=True)
                    control_dir = control_dirs[0] if count == 1 else control_dirs
                for idx, img in enumerate(task["images"], 1):
                    ext = os.path.splitext(img["path"])[1]
                    target_img = os.path.join(images_dir, f"{idx:03d}{ext}")
                    target_txt = os.path.join(images_dir, f"{idx:03d}.txt")
                    shutil.copy2(img["path"], target_img)
                    if control_dir:
                        refs = img.get("control_paths") or [img["control_path"]]
                        for ref, folder in zip(refs, control_dirs):
                            control_ext = os.path.splitext(ref)[1]
                            shutil.copy2(ref, os.path.join(folder, f"{idx:03d}{control_ext}"))
                    with open(target_txt, "w", encoding="utf-8") as tf:
                        tf.write(img["caption"])

                # JSON is also valid YAML; Toolkit accepts .json directly.
                config = build_config(run_name, output_base, images_dir, params, AI_TOOLKIT_PATH, control_dir)
                config_yaml_path = os.path.join(task_train_dir, "config.json")
                with open(config_yaml_path, "w", encoding="utf-8") as yf:
                    json.dump(config, yf, ensure_ascii=False, indent=2)
                # Preserve exact configuration and source-model provenance outside temporary data.
                os.makedirs(batch_dir, exist_ok=True)
                with open(os.path.join(batch_dir, sanitize_file_component(run_name) + ".config.json"), "w", encoding="utf-8") as yf:
                    json.dump(config, yf, ensure_ascii=False, indent=2)

                # 启动训练子进程
                env = os.environ.copy()
                env['PYTHONIOENCODING'] = 'utf-8'
                env['PYTHONUNBUFFERED'] = '1'
                # 便携包全程离线运行：模型与依赖都已在包内，缓存也写回包内目录
                env['HF_HOME'] = os.path.join(CACHE_DIR, "huggingface")
                env['TORCH_HOME'] = os.path.join(CACHE_DIR, "torch")
                env['HF_HUB_OFFLINE'] = '1'
                env['TRANSFORMERS_OFFLINE'] = '1'
                env['HF_DATASETS_OFFLINE'] = '1'

                startupinfo = None
                if sys.platform == 'win32':
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

                task_started = True
                entry_script = run_script
                if params['model_type'] == 'flux' and os.path.isfile(params['model_path']):
                    entry_script = str(Path(__file__).resolve().with_name('flux_checkpoint.py'))
                with self.lock:
                    if self.stop_requested:
                        break
                    process = self.current_process = subprocess.Popen(
                        [VENV_PYTHON, "-u", entry_script, config_yaml_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding='utf-8',
                        errors='replace',
                        bufsize=1,
                        startupinfo=startupinfo,
                        cwd=AI_TOOLKIT_PATH,
                        env=env,
                    )

                # 流式解析输出与提取进度
                buffer = ""
                while True:
                    char = process.stdout.read(1)
                    if not char and process.poll() is not None:
                        break
                    if char:
                        if char in ['\r', '\n']:
                            line_str = buffer.strip()
                            if line_str:
                                with open(os.path.join(batch_dir, sanitize_file_component(run_name) + ".log"), "a", encoding="utf-8") as log_file:
                                    log_file.write(line_str + "\n")
                                progress = parse_progress_line(line_str)
                                if progress:
                                    cur_s = progress["step"]
                                    tot_s = progress["total"]
                                    eta_str = progress["eta"]
                                    speed_str = progress["speed"]
                                    loss_v = progress["loss"]

                                    # Shard loading may also be 2/2 (or the same total as
                                    # a short training run). Only this job's tqdm bar
                                    # represents optimizer progress.
                                    clean_line = ANSI_ESCAPE_RE.sub('', line_str)
                                    is_real_train = clean_line.startswith(run_name + ':') and tot_s == training_steps
                                    if is_real_train:
                                        calculated_pct = int(round((cur_s / training_steps) * 100))
                                        calculated_pct = min(100, max(0, calculated_pct))
                                        with self.lock:
                                            self.status["percent"] = calculated_pct
                                            self.status["step"] = cur_s
                                            self.status["total_steps"] = training_steps
                                            if eta_str:
                                                self.status["eta"] = eta_str
                                            if speed_str:
                                                self.status["speed"] = speed_str
                                            if loss_v > 0:
                                                self.status["loss"] = round(loss_v, 4)
                                    else:
                                        # 属于前置数据集扫描或子阶段（例如扫描 3 张图），绝不篡改训练总步数与进度
                                        self.add_log(f"[{time.strftime('%H:%M:%S')}] 正在读取与预处理训练素材 ({cur_s}/{tot_s})...")
                                else:
                                    # 常规输出
                                    self.add_log(line_str)
                            buffer = ""
                        else:
                            buffer += char

                process.wait()
                with self.lock:
                    self.current_process = None
                    self.suspended_processes.clear()

                if self.stop_requested:
                    self.add_log(f"[{time.strftime('%H:%M:%S')}] 任务 {task_name} 已由用户手动中止。")
                    break

                if process.returncode != 0:
                    raise RuntimeError(f"训练进程异常退出，代码: {process.returncode}")

                # 训练成功，查找并移动 LoRA 文件
                lora_source_dir = os.path.join(output_base, run_name)
                found_loras = glob.glob(os.path.join(lora_source_dir, "*.safetensors"))
                if found_loras:
                    latest_lora = max(found_loras, key=os.path.getmtime)
                    model_name = build_model_name(task)
                    if params["model_type"] == "zimage_base":
                        model_name += "-zimage-base"
                    elif params["model_type"] == "flux2_klein_9b":
                        model_name += "-flux2-klein-9b"
                    elif params["model_type"] == QWEN_21:
                        model_name += "-qwen-image-2.1"
                    target_lora_name = f"{model_name}.safetensors"
                    os.makedirs(batch_dir, exist_ok=True)
                    target_lora_path = os.path.join(batch_dir, target_lora_name)
                    trigger = export_lora_assets(latest_lora, target_lora_path, task)
                    if params.get("output_destination") != "library" and (params.get("training_mode") == "standard" or params["model_type"] == "flux2_klein_9b"):
                        for checkpoint in found_loras:
                            if checkpoint != latest_lora:
                                checkpoint_name = sanitize_file_component(os.path.splitext(os.path.basename(checkpoint))[0])
                                shutil.copy2(checkpoint, os.path.join(batch_dir, checkpoint_name + ".safetensors"))
                    task_completed = True
                    with self.lock:
                        self.status["completed_files"].append({
                            "task_name": task_name,
                            "model_name": model_name,
                            "model_type": params["model_type"],
                            "file_path": target_lora_path,
                            "file_name": target_lora_name,
                            "trigger": trigger,
                            "batch_name": batch_name,
                            "batch_dir": batch_dir
                        })
                    self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练成功！LoRA 已安全存入: {target_lora_path}")
                    if params.get("pool_dir"):
                        try:
                            pool = Path(params["pool_dir"]) / "卡池" / comfy_generation.POOL_SUBDIR_BY_MODEL.get(params["model_type"], "Flux1") / batch_name
                            pool.mkdir(parents=True, exist_ok=True)
                            export_lora_assets(target_lora_path, pool / target_lora_name, task)
                            self.add_log(f"[{time.strftime('%H:%M:%S')}] 已复制到 ComfyUI 卡池：{pool / target_lora_name}")
                        except Exception as copy_error:
                            self.add_log(f"[{time.strftime('%H:%M:%S')}] 卡池复制失败，原始输出已保留：{copy_error}")
                            with self.lock:
                                self.status["error_msg"] = f"卡池复制失败：{copy_error}"
                    try:
                        catalog_path = write_training_catalog(save_dir, batch_dir, batch_started_at, batch_params)
                        self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练记录已更新: {catalog_path}")
                    except Exception as catalog_error:
                        self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练记录更新失败: {catalog_error}")
                else:
                    raise RuntimeError(f"训练进程结束，但未在 {lora_source_dir} 发现 LoRA 权重")

            except Exception as e:
                import traceback
                err_detail = traceback.format_exc()
                self.add_log(f"[{time.strftime('%H:%M:%S')}] 任务 {task_name} 发生错误: {str(e)}")
                with self.lock:
                    self.status["error_msg"] = str(e)
            finally:
                if task_completed and params.get("training_mode") == "standard":
                    self.add_log(f"[{time.strftime('%H:%M:%S')}] 标准训练保留原始数据集。")
                if task_completed and params.get("training_mode") != "standard":
                    try:
                        archived_path = archive_used_dataset(task)
                        if archived_path:
                            self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练集已归档到: {archived_path}")
                        else:
                            self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练集位于 history，保留原位置。")
                    except Exception as e:
                        self.add_log(f"[{time.strftime('%H:%M:%S')}] 训练集归档失败: {e}")
                # 清理临时素材目录
                try:
                    shutil.rmtree(task_train_dir, ignore_errors=True)
                except Exception:
                    pass

        with self.lock:
            self.is_running = False
            self.current_process = None
            self.suspended_processes.clear()
            if self.stop_requested or (self.stop_remaining and self.status['queue_current'] < self.status['queue_total']):
                self.status["state"] = "stopped"
            elif self.status.get("error_msg"):
                self.status["state"] = "error"
            else:
                self.status["state"] = "completed"
                self.status["percent"] = 100
                self.add_log(f"[{time.strftime('%H:%M:%S')}] 恭喜！全部任务队列已执行完毕！")

        if self.status.get("completed_files"):
            try:
                write_training_catalog(save_dir, batch_dir, batch_started_at, batch_params)
            except Exception:
                pass

trainer_mgr = TrainingManager()
comfy_generation.training_active = lambda: trainer_mgr.is_running

class StandaloneTrainerHandler(BaseHTTPRequestHandler):
    def _upscale_response(self, action):
        try:
            data, code = action(), 200
        except (ValueError, RuntimeError, OSError) as exc:
            data, code = {'success': False, 'error': str(exc)}, 400
        self._upscale_json(data, code)

    def _upscale_json(self, data, code):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

    def _upscale_download(self, prompt_id):
        try:
            result = image_upscale.result(prompt_id)
            if result['state'] != 'complete':
                raise ValueError('图片尚未放大完成')
            upstream = urllib.request.urlopen(result['url'], timeout=30)
        except (ValueError, RuntimeError, OSError) as exc:
            self._upscale_json({'success': False, 'error': str(exc)}, 400)
            return
        with upstream:
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            filename = urllib.parse.quote(result['filename'], safe='')
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + filename)
            if length := upstream.headers.get('Content-Length'):
                self.send_header('Content-Length', length)
            self.end_headers()
            shutil.copyfileobj(upstream, self.wfile)

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def _mix_history_response(self, body=None, action=None):
        try:
            if body is None:
                data = {'records': mix_history.records()}
            else:
                request = json.loads(body.decode('utf-8'))
                if action == 'rename':
                    data = {'record': mix_history.rename(request)}
                elif action == 'delete':
                    data = {'id': mix_history.delete(request)}
                else:
                    data = {'record': mix_history.save(request)}
            data['success'] = True
            self.send_response(200)
        except (OSError, ValueError) as exc:
            data = {'success': False, 'error': str(exc)}
            self.send_response(400)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == '/api/upscale/options':
            self._upscale_response(image_upscale.options)
            return
        if path == '/api/upscale/status':
            self._upscale_response(lambda: image_upscale.result(query.get('id', [''])[0]))
            return
        if path == '/api/upscale/download':
            self._upscale_download(query.get('id', [''])[0])
            return
        if path == '/api/caption/info':
            self._upscale_response(captioner.info)
            return
        if path == '/api/caption/scan':
            self._upscale_response(lambda: captioner.scan_folder(query.get('folder', [''])[0]))
            return
        if path == '/api/caption/status':
            self._upscale_response(lambda: captioner.job_status(query.get('id', [''])[0]))
            return

        if path == "/api/prompt/capabilities":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b'{"success":true,"structured_output":true,"mix_prompt_controls":true,"local_prompt":true,"mix_history":true,"comfy_takeover":true,"model_prompt_presets":true}')
            return

        if path == "/api/generate/mix-history":
            self._mix_history_response()
            return

        if path == "/api/glm/settings":
            try:
                data = glm_config.public()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/batch/status":
            try:
                data = comfy_generation.batch_status(query.get("id", [""])[0])
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/samplers":
            try:
                data = comfy_generation.sampler_options()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(503)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/controlnet":
            try:
                data = comfy_generation.controlnet_options()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(503)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/comfy-list":
            try:
                data = comfy_generation.list_comfy_installations()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/system":
            data = comfy_generation.computer_status()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == '/api/generate/gallery/download':
            try:
                url = query.get('url', [''])[0]
                if not any(item['url'] == url for item in comfy_generation.gallery()['images']):
                    raise ValueError('图片不在当前图库中')
                with urllib.request.urlopen(url, timeout=30) as response:
                    self.send_response(200)
                    self.send_header('Content-Type', response.headers.get('Content-Type', 'application/octet-stream'))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    shutil.copyfileobj(response, self.wfile)
            except (ValueError, OSError):
                self.send_error(404, 'Image not found')
            return

        if path in ("/api/generate/loras", "/api/generate/history", "/api/generate/gallery"):
            try:
                data = {"success": True, "loras": comfy_generation.list_loras()} if path.endswith("loras") else (comfy_generation.gallery() if path.endswith("gallery") else comfy_generation.history(query.get("id", [""])[0]))
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/status":
            model = query.get("model_type", ["flux"])[0]
            try:
                paths = json.loads(query.get('model_paths', ['{}'])[0])
            except ValueError:
                paths = {}
            env_info = check_system_environment(model, query.get("model_path", [""])[0], query.get("transformer_path", [""])[0], paths if isinstance(paths, dict) else {})
            env_info["can_download"] = model in model_downloads.REPOSITORIES
            env_info["model_download"] = model_downloads.status(model)
            env_info["training_state"] = trainer_mgr.get_status()["state"]
            env_info["library_dir"] = str(comfy_generation.MODEL_DIR / "训练产物") if comfy_generation.MODEL_DIR else ""
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(env_info).encode("utf-8"))
            return

        if path == "/api/select_folder":
            try:
                folder = choose_folder_dialog()
                result = {"success": True, "path": folder} if folder else {"success": False, "cancelled": True}
            except RuntimeError as exc:
                result = {"success": False, "error": str(exc)}
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode("utf-8"))
            return

        if path in ("/api/select_zimage_weights", "/api/select_flux_checkpoint", "/api/select_model_component"):
            selected = choose_safetensors_dialog(path == "/api/select_model_component")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"success": bool(selected), "path": selected}, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/thumbnail":
            img_path = query.get("path", [""])[0]
            if os.path.exists(img_path) and os.path.isfile(img_path):
                mime, _ = mimetypes.guess_type(img_path)
                mime = mime or "application/octet-stream"
                try:
                    with open(img_path, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except Exception as e:
                    self.send_error(500, str(e))
                    return
            else:
                self.send_error(404, "Image not found")
                return

        if path == "/api/train/status":
            st = trainer_mgr.get_status()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "data": st}).encode("utf-8"))
            return

        # 静态文件处理
        if path == "/" or path == "":
            filepath = os.path.join(WEB_DIR, "index.html")
        else:
            rel = path.lstrip("/")
            filepath = os.path.join(WEB_DIR, rel)

        filepath = os.path.realpath(filepath)
        if not Path(filepath).is_relative_to(Path(WEB_DIR).resolve()):
            self.send_error(404, "File Not Found")
            return

        if os.path.basename(filepath).lower() == "index.html" and Path(filepath).parent == Path(WEB_DIR).resolve():
            try:
                _verify_release_integrity()
            except RuntimeError as exc:
                body = f"<html><body style='font-family:sans-serif;padding:40px;color:#b42318'><h2>无法启动前端</h2><p>{exc}</p></body></html>".encode("utf-8")
                self.send_response(403)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

        if os.path.exists(filepath) and os.path.isfile(filepath):
            mime, _ = mimetypes.guess_type(filepath)
            mime = mime or "text/plain"
            try:
                with open(filepath, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", f"{mime}; charset=utf-8" if "text" in mime else mime)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except Exception as e:
                self.send_error(500, str(e))
        else:
            self.send_error(404, "File Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        content_length = int(self.headers.get('Content-Length', 0))
        if path == '/api/generate/comfy-path':
            def connect_comfy():
                origin = self.headers.get('Origin')
                host = self.headers.get('Host', '')
                allowed_hosts = {f'{name}:{self.server.server_port}' for name in ('127.0.0.1', 'localhost')}
                if (host not in allowed_hosts or self.headers.get_content_type() != 'application/json'
                        or (origin is not None and origin != 'http://' + host)):
                    raise ValueError('仅接受工作台页面的请求')
                if not 0 < content_length <= 16384:
                    raise ValueError('请求格式无效')
                data = json.loads(self.rfile.read(content_length))
                if not isinstance(data, dict):
                    raise ValueError('请求格式无效')
                return {'success': True, 'path': comfy_generation.configure_comfy_path(data.get('path'))}

            self._upscale_response(connect_comfy)
            return
        if path == '/api/upscale/start':
            def submit_upscale():
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                if not 0 < content_length <= 28_000_000:
                    raise ValueError('请求过大，请选择不超过 20 MB 的图片')
                data = json.loads(self.rfile.read(content_length))
                if not isinstance(data, dict):
                    raise ValueError('请求格式无效')
                return image_upscale.submit(data)

            self._upscale_response(submit_upscale)
            return
        post_data = self.rfile.read(content_length)
        if path == '/api/generate/gallery/delete':
            try:
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                data = json.loads(post_data.decode('utf-8'))
                result = comfy_generation.delete_gallery_image(data.get('url', ''))
            except (ValueError, OSError, TypeError) as exc:
                result = {'success': False, 'error': str(exc)}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.end_headers()
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            return
        if path == '/api/import_model_component':
            try:
                data = json.loads(post_data.decode('utf-8'))
                model = data.get('model_type', '')
                root = Path(data.get('model_path', ''))
                source = Path(data.get('source', ''))
                message = data.get('message', '')
                if not root.is_absolute() or root.suffix.lower() == '.safetensors' or not source.is_absolute() or not source.is_file():
                    raise ValueError('请选择有效的模型目录和文件')
                if message not in validate_model(model, str(root)):
                    raise ValueError('缺失项已变化，请刷新后重试')
                match = re.search(r'(?:缺少或未下载完成：|缺少或为空：|权重缺失或为空：|缺少 )([\w.\-/]+)', message)
                if '缺少 model_index.json' in message:
                    relative = 'model_index.json'
                elif match:
                    relative = match.group(1)
                    if message.endswith(' 权重'):
                        relative = relative + '/' + source.name
                else:
                    raise ValueError('此错误无法通过选择单个文件修复，请选择完整模型目录')
                parts = relative.split('/')
                if any(part in ('', '.', '..') for part in parts) or source.name != parts[-1]:
                    raise ValueError(f'请选择文件名为 {parts[-1]} 的对应文件')
                if message.endswith(' 权重') and source.suffix.lower() != '.safetensors':
                    raise ValueError('请选择 safetensors 权重文件')
                target = root.joinpath(*parts)
                if not target.resolve().is_relative_to(root.resolve()):
                    raise ValueError('模型文件路径无效')
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.resolve() != target.resolve():
                    if target.exists():
                        raise ValueError('目标文件已存在，请先检查模型目录')
                    shutil.copy2(source, target)
                result = {'success': True}
            except (ValueError, OSError, TypeError) as exc:
                result = {'success': False, 'error': str(exc)}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.end_headers()
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            return

        if path in ('/api/upscale/cancel', '/api/train/stop-remaining'):
            def stop_task():
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                if path == '/api/upscale/cancel':
                    return image_upscale.cancel(str(json.loads(post_data).get('id', '')))
                ok, message = trainer_mgr.stop_remaining_training()
                return {'success': ok, 'message': message}
            self._upscale_response(stop_task)
            return

        if path in ('/api/caption/suggest-trigger', '/api/caption/start', '/api/caption/cancel', '/api/caption/save', '/api/caption/import-input'):
            def run_caption_post():
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                data = json.loads(post_data)
                if not isinstance(data, dict):
                    raise ValueError('请求格式无效')
                if path == '/api/caption/suggest-trigger':
                    if data.get('manual'):
                        return {'success': True, **captioner.check_trigger(data.get('trigger', ''))}
                    return {'success': True, **captioner.suggest_trigger(
                        data.get('vehicle_type', 'J'), data.get('brand', ''), data.get('pinyin', '')
                    )}
                if path == '/api/caption/start':
                    return captioner.start_job(data)
                if path == '/api/caption/cancel':
                    return captioner.cancel_job(data.get('id', ''))
                if path == '/api/caption/import-input':
                    return captioner.import_to_input(
                        data.get('folder', ''),
                        data.get('target_name', ''),
                        data.get('items'),
                    )
                return captioner.save_captions(data.get('folder', ''), data.get('items', []), data.get('registry_update'), data.get('registry_updates'))

            self._upscale_response(run_caption_post)
            return

        if path in {'/api/train/pause', '/api/train/resume', '/api/open_folder'}:
            try:
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                request = json.loads(post_data)
                if not isinstance(request, dict):
                    raise ValueError('请求格式无效')
                if path == '/api/open_folder':
                    if request.get('lora_dir') is True:
                        target = comfy_generation.lora_folder_path(request.get('root', ''), request.get('subfolder', ''))
                    else:
                        target = trainer_mgr.get_status()['batch_dir'] if request.get('batch') is True else request.get('path')
                    opened = open_output_directory(target)
                    result, code = {'success': True, 'path': opened}, 200
                else:
                    ok, message = trainer_mgr.set_training_paused(path == '/api/train/pause')
                    result, code = ({'success': True, 'message': message}, 200) if ok else ({'success': False, 'error': message}, 409)
            except (ValueError, OSError) as exc:
                result, code = {'success': False, 'error': str(exc)}, 400
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode('utf-8'))
            return

        if path in {"/api/train/model-download", "/api/train/model-download/preview", "/api/train/model-download/cancel"}:
            try:
                origin = self.headers.get('Origin')
                if self.headers.get_content_type() != 'application/json' or (origin and origin != 'http://' + self.headers.get('Host', '')):
                    raise ValueError('仅接受工作台页面的请求')
                request = json.loads(post_data)
                model = request.get('model_type')
                if trainer_mgr.is_running and not path.endswith('/cancel'):
                    raise ValueError('请等待训练结束后再下载底模')
                if path.endswith('/preview'):
                    result, code = {'success': True, 'plan': model_downloads.preview(
                        model, AI_TOOLKIT_PATH, request.get('directory'), request.get('model_path'),
                        request.get('scan_folders'))}, 200
                else:
                    job = (model_downloads.cancel(model) if path.endswith('/cancel') else
                           model_downloads.start(model, AI_TOOLKIT_PATH, request.get('token'), request.get('filename')))
                    result, code = {'success': True, 'job': job}, 202
            except (ValueError, AttributeError, OSError, KeyError, TypeError) as exc:
                result, code = {'success': False, 'error': str(exc)}, 400
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode('utf-8'))
            return

        if path in ("/api/generate/lora-trigger", "/api/generate/lora-complete", "/api/generate/lora-cover", "/api/train/copy-to-comfy"):
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请求格式无效")
                origin = self.headers.get("Origin")
                if origin and origin != "http://" + self.headers.get("Host", ""):
                    raise ValueError("仅接受工作台页面的请求")
                data = json.loads(post_data or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("请求格式无效")
                if path == "/api/generate/lora-trigger":
                    trigger = comfy_generation.update_lora_trigger(data.get("id"), data.get("trigger"))
                    result, status = {"success": True, "trigger": trigger}, 200
                elif path == "/api/generate/lora-complete":
                    scope = "all" if data.get("scope") == "all" else "pool"
                    result, status = comfy_generation.complete_lora_assets(Path(SCRIPT_DIR), scope=scope), 200
                elif path == "/api/generate/lora-cover":
                    img_url = comfy_generation.update_lora_cover(data.get("id"), data.get("image"))
                    result, status = {"success": True, "img": img_url}, 200
                else:
                    completed = trainer_mgr.get_status().get("completed_files") or []
                    if not completed:
                        raise ValueError("当前没有已完成的训练 LoRA 可复制")
                    result, status = comfy_generation.copy_trained_loras_to_comfy(completed), 200
            except RuntimeError as exc:
                result, status = {"success": False, "error": str(exc)}, 409
            except (ValueError, OSError, AttributeError) as exc:
                result, status = {"success": False, "error": str(exc)}, 400
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            return

        if path in ("/api/generate/mix-history", "/api/generate/mix-history/rename", "/api/generate/mix-history/delete"):
            self._mix_history_response(post_data, action=path.rsplit('/', 1)[-1])
            return

        if path == "/api/glm/settings":
            try:
                data = glm_config.save(json.loads(post_data.decode("utf-8") or "{}"))
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/upload":
            try:
                data = comfy_generation.upload_edit_image(json.loads(post_data.decode("utf-8")).get("image", ""))
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/controlnet/preprocess":
            try:
                data = comfy_generation.controlnet_preprocess(json.loads(post_data.decode("utf-8")))
                self.send_response(200)
            except ValueError as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(503)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/comfy-verify":
            try:
                payload = json.loads(post_data.decode("utf-8") or "{}")
                data = comfy_generation.verify_comfy_features(path=payload.get("path"))
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path in ("/api/generate/batch", "/api/generate/batch/cancel"):
            try:
                origin = self.headers.get('Origin')
                if path.endswith('/cancel') and (self.headers.get_content_type() != 'application/json' or
                        (origin and origin != 'http://' + self.headers.get('Host', ''))):
                    raise ValueError('仅接受工作台页面的请求')
                data = json.loads(post_data.decode("utf-8") or "{}")
                data = comfy_generation.batch_cancel(str(data.get("job_id", "")), data.get('mode', 'current')) if path.endswith('/cancel') else comfy_generation.batch_start(data)
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/glm/models":
            try:
                import prompt_api
                posted = json.loads(post_data.decode('utf-8') or '{}')
                saved = glm_config.internal()
                api_url = str(posted.get('api_url', saved['api_url'])).strip()
                key = str(posted.get('api_key', '')).strip() or saved['_key']
                data = {'success': True, 'models': prompt_api.model_list(api_url, key)}
                self.send_response(200)
            except Exception as exc:
                data = {'success': False, 'error': str(exc)}
                self.send_response(400)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
            return

        if path in ("/api/glm/test", "/api/glm/optimize"):
            try:
                data = json.loads(post_data.decode('utf-8') or '{}')
                text = str(data.get('text', '')).strip()
                if len(text) > 20000: raise ValueError('提示词过长')
                is_test = path.endswith('/test')
                data = comfy_generation.glm_request(text, test=is_test, variation=None if is_test else data.get('variation'),
                                                    model=None if is_test else data.get('model'))
                if path.endswith('/test'): data.pop('text', None)
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/unload":
            try:
                with comfy_generation.gpu_access():
                    data = comfy_generation.unload_vram()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/comfy-stop":
            origin = self.headers.get('Origin')
            host = self.headers.get('Host', '')
            allowed_hosts = {f'{name}:{self.server.server_port}' for name in ('127.0.0.1', 'localhost')}
            if (host not in allowed_hosts or self.headers.get_content_type() != 'application/json'
                    or (origin is not None and origin != 'http://' + host)):
                self._upscale_json({'success': False, 'error': '仅接受工作台页面的请求'}, 403)
                return
            try:
                data = comfy_generation.stop_comfy()
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/generate/start":
            try:
                data = comfy_generation.submit(json.loads(post_data.decode("utf-8")))
                self.send_response(200)
            except Exception as exc:
                data = {"success": False, "error": str(exc)}
                self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/scan":
            try:
                data = json.loads(post_data.decode('utf-8'))
                folder = data.get("folder", "").strip().strip('"').strip("'")
                mode = data.get("mode", "auto")
                if not folder:
                    folder = INPUT_DIR

                tasks = scan_folder_tasks(folder, mode, data.get("scope", "children"))
                for task in tasks:
                    task["trigger"] = dataset_trigger(task["images"])
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "success": True,
                    "folder": folder,
                    "count": len(tasks),
                    "tasks": tasks
                }).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"success": False, "error": str(e)}).encode('utf-8'))
            return

        if path == "/api/train/start":
            try:
                data = json.loads(post_data.decode('utf-8'))
                tasks = data.get("tasks", [])
                params = {
                    "model_type": data.get("model_type", "flux"),
                    "model_path": data.get("model_path", ""),
                    "training_steps": data.get("training_steps", 300),
                    "learning_rate": data.get("learning_rate", 0.00025),
                    "lora_rank": data.get("lora_rank", 16),
                    "resolution": data.get("resolution", 1024),
                    "save_dir": data.get("save_dir", ""),
                    "output_destination": data.get("output_destination", "folder"),
                    "copy_to_pool": data.get("copy_to_pool") is True,
                    "training_mode": data.get("training_mode"),
                }
                if params["model_type"] == "zimage_base":
                    params["transformer_path"] = data.get("transformer_path", "")
                if params.get("training_mode") == "standard" or params["model_type"] == "flux2_klein_9b":
                    params.update({
                        "save_every": data.get("save_every", 250),
                        "gradient_accumulation_steps": data.get("gradient_accumulation_steps", 1),
                        "timestep_type": data.get("timestep_type", "weighted"),
                        "caption_dropout_rate": data.get("caption_dropout_rate", 0.0),
                    })
                if params.get("training_mode") == "standard":
                    for key, default in {"optimizer": "adamw8bit", "lr_scheduler": "constant", "warmup_steps": 100,
                                         "batch_size": 1, "weight_decay": 0.01, "max_grad_norm": 1.0,
                                         "gradient_checkpointing": True, "cache_latents_to_disk": False, "d_coef": 1.0}.items():
                        params[key] = data.get(key, default)
                try:
                    with comfy_generation.gpu_access():
                        ok, msg = trainer_mgr.start_training(tasks, params)
                except RuntimeError as exc:
                    ok, msg = False, str(exc)
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"success": ok, "message": msg}).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"success": False, "error": str(e)}).encode('utf-8'))
            return

        if path == "/api/train/stop":
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                self._upscale_json({'success': False, 'error': '仅接受工作台页面的请求'}, 403)
                return
            ok, msg = trainer_mgr.stop_training()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"success": ok, "message": msg}).encode('utf-8'))
            return

class StandaloneHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

def _running_capabilities(port):
    return _read_running_server(port, '/api/prompt/capabilities')


def _running_comfy_state(port):
    return _read_running_server(port, '/api/generate/system', timeout=8)


def _read_running_server(port, path, timeout=1):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f'http://127.0.0.1:{port}{path}', timeout=timeout) as response:
            data = json.load(response)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _follow_comfy_log(stop):
    path = None
    identity = None
    offset = 0
    while not stop.is_set():
        root = comfy_generation.COMFY_ROOT or machine_paths.configured_comfy_root()
        current_path = root / 'user' / 'comfyui_8188.log' if root else None
        if path != current_path:
            path, identity, offset = current_path, None, 0
            if path:
                print(f'ComfyUI 日志：{path}')
        if path is None:
            stop.wait(1)
            continue
        try:
            with path.open('rb') as log:
                stat = os.fstat(log.fileno())
                current = (stat.st_dev, stat.st_ino, stat.st_ctime_ns)
                if current != identity or stat.st_size < offset:
                    offset = max(0, stat.st_size - 8192) if identity is None else 0
                    identity = current
                log.seek(offset)
                data = log.read()
                end = data.rfind(b'\n') + 1
                if end:
                    text = data[:end].decode('utf-8', errors='replace').replace('\r\n', '\n')
                    print(text, end='', flush=True)
                    offset += end
        except OSError:
            pass
        stop.wait(0.5)


def _finish_browser_startup(port, error):
    import webbrowser

    url = f'http://127.0.0.1:{port}/'
    if error is not None:
        print(f'ComfyUI 未就绪：{error}\n正在打开画造 Studio：{url}')
    else:
        print(f'ComfyUI 已就绪，正在打开画造 Studio：{url}')
    try:
        if not webbrowser.open(url):
            print(f'请手动打开：{url}')
    except Exception as exc:
        print(f'无法自动打开浏览器，请手动打开 {url}（{exc}）')


def _wait_for_running_comfy(port, status):
    started = time.monotonic()
    deadline = started + 130
    while time.monotonic() < deadline:
        if status.get('state') == 'idle':
            return None
        if status.get('state') == 'ready':
            pid = status.get('comfy_pid')
            if type(pid) is not int or pid <= 0:
                return '已有工作台没有可接管的 ComfyUI 实例'
            try:
                comfy_generation.stop_other_comfy(keep_pid=pid)
            except RuntimeError as exc:
                return str(exc)
            return None
        if status.get('state') == 'error':
            return status.get('message') or '已有工作台的 ComfyUI 启动失败'
        time.sleep(2)
        status = _running_comfy_state(port)
    return '等待已有工作台的 ComfyUI 就绪超时'


def _show_launch_notice(wait_seconds=4):
    print(_LAUNCH_NOTICE_TEXT, flush=True)
    for remaining in range(wait_seconds, 0, -1):
        print(f"\r  正在进入工作台，请稍候 ({remaining}s)... ", end="", flush=True)
        time.sleep(1)
    print("\r  声明已确认，正在启动工作台服务...            ", flush=True)


def run_server(port=PORT):
    launcher_console = os.environ.get('HUAZAO_LAUNCHER_CONSOLE') == '1'
    try:
        _verify_release_integrity()
    except RuntimeError as exc:
        print(f"\n[错误] {exc}", flush=True)
        sys.exit(1)
    if launcher_console:
        _show_launch_notice(4)
    if port == PORT and _running_capabilities(UPDATE_PORT).get('comfy_takeover'):
        port = UPDATE_PORT
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        occupied = probe.connect_ex(('127.0.0.1', port)) == 0
    if occupied:
        capabilities = _running_capabilities(port)
        if capabilities.get('comfy_takeover'):
            print('正在检查已有工作台的 ComfyUI 状态…')
            existing = _running_comfy_state(port)
            error = _wait_for_running_comfy(port, existing)
            if error is None or not launcher_console or existing.get('comfy_path_setup'):
                _finish_browser_startup(port, error)
                if launcher_console:
                    stop_log = threading.Event()
                    threading.Thread(target=_follow_comfy_log, args=(stop_log,), daemon=True).start()
                    print('这是查看日志的窗口；关闭它不会停止已运行的工作台或 ComfyUI。')
                    try:
                        stop_log.wait()
                    except KeyboardInterrupt:
                        pass
                    finally:
                        stop_log.set()
                return
            print(f'已有工作台的 ComfyUI 未就绪：{error}。此窗口将重新启动 ComfyUI。')
            port = UPDATE_PORT if port == PORT and not _running_capabilities(UPDATE_PORT) else 0
        elif port != PORT or not (capabilities.get('mix_prompt_controls') or capabilities.get('local_prompt')):
            raise RuntimeError(f'端口 {port} 已被其他服务占用')
        else:
            port = UPDATE_PORT
            print(f'检测到旧版工作台仍在运行，新版将使用端口 {port}。')
    try:
        httpd = StandaloneHTTPServer(('127.0.0.1', port), StandaloneTrainerHandler)
    except OSError as exc:
        if port != UPDATE_PORT or getattr(exc, 'winerror', None) != 10048:
            raise
        port = 0
        httpd = StandaloneHTTPServer(('127.0.0.1', port), StandaloneTrainerHandler)
    if port == 0:
        port = httpd.server_port
    print("=" * 65)
    print("   FLUX / Z-Image Base LoRA 训练工作站 (Standalone App) 已启动")
    print(f"   本地控制台地址: http://127.0.0.1:{port}")
    print("   支持 FLUX / Z-Image Base，本地模型离线训练，仅监听本机访问")
    print("=" * 65)

    stop_log = threading.Event()
    if launcher_console:
        threading.Thread(target=_follow_comfy_log, args=(stop_log,), daemon=True).start()
        print('关闭此启动窗口会停止工作台，并关闭由它启动的 ComfyUI。')

    try:
        print('画造 Studio 已就绪，正在打开浏览器…（请在左下角「设置」中选择并启动本次需要的 ComfyUI）')
        threading.Thread(target=_finish_browser_startup, args=(port, None), daemon=True).start()
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        stop_log.set()
        comfy_generation.stop_owned_comfy()
        httpd.server_close()

if __name__ == '__main__':
    run_server()
