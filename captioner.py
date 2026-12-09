# -*- coding: utf-8 -*-
"""Realtime LoRA Captioner: feature-isolating captioning with online VLM or local Florence-2 + Qwen3.8."""
import base64
import datetime
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import CancelledError
from pathlib import Path

from PIL import Image, ImageOps
try:
    from text_unidecode import unidecode
except ImportError:
    unidecode = None

import comfy_generation
import glm_config
import local_prompt
import machine_paths
import prompt_api

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'input'
REGISTRY_PATH = ROOT / 'runtime' / 'lora_registry.md'
FLORENCE_WORKER = ROOT / 'florence_worker.py'
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
VEHICLE_TYPES = {'J': '轿车 / 跑车', 'M': 'MPV', 'S': 'SUV', 'K': '卡车'}
CUSTOM_PREFIX_RE = re.compile(r'^[A-Z]{1,8}$')
TRIGGER_RE = re.compile(r'^([JMSK])([A-Z]{1,8})(\d{2,})$')

_DEFAULT_REGISTRY_HEADER = """# LoRA 个人触发词登记表

> 触发词规则：`<车型前缀><品牌拼音首字母><两位序号>`（如 `JFLL01`、`EVXM01`）。同品牌编号按流水顺延，仅保存在本地 `runtime/lora_registry.md`，不会随一键更新覆盖。

最后更新：{today}

| 品牌 | 拼音 | 已用编号 | 下一个编号 | 已分配车型 / 备注 |
|---|---|---|---|---|
"""


def _normalize_prefix(vehicle_type):
    vtype = str(vehicle_type or '').strip().upper()
    if not vtype:
        return ''
    if not CUSTOM_PREFIX_RE.fullmatch(vtype):
        raise ValueError('车型前缀仅支持 1–8 位英文字母（如 J / S / M / K / EV）')
    return vtype


def _ensure_registry_file():
    if REGISTRY_PATH.is_file():
        return
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    REGISTRY_PATH.write_text(_DEFAULT_REGISTRY_HEADER.format(today=today), encoding='utf-8')

_VISION_SYSTEM_PROMPT = (
    'You are an expert LoRA dataset captioner using the Feature Isolation strategy.\n'
    'Given an image and a trigger word, output ONE single-line English training caption starting with the exact trigger word followed by a comma.\n'
    'INCLUDE (variable elements to decouple from weights):\n'
    '- Precise camera angle / elevation (e.g., front three-quarter view, rear three-quarter view, side profile view, overhead angle)\n'
    '- Base body color and broad category (e.g., a metallic orange electric concept car, a white SUV)\n'
    '- Temporary or unwanted artifacts if visible (e.g., license plate, a watermark in the bottom right corner, reflections)\n'
    '- Environment, floor surface, background, and lighting (e.g., standing on a round white studio turntable floor, bright white studio background, soft studio lighting)\n'
    'OMIT (core design identity that MUST bind to the trigger word):\n'
    '- NEVER describe unique geometric shapes, body lines, creases, headlight/taillight shapes, signature grilles, A/B/C pillar styles, or wheel rim designs.\n'
    'OUTPUT RULES:\n'
    '- Output ONLY one plain English line starting with "<trigger>, ".\n'
    '- Do NOT output explanations, Chinese text, quotes, newlines, or markdown.'
)

_TEXT_ISOLATE_SYSTEM_PROMPT = (
    'You rewrite a raw visual description into a concise single-line English LoRA training caption using Feature Isolation.\n'
    'KEEP ONLY: camera angle/view, base color and broad category (e.g., black electric concept car / white SUV / silver sedan), temporary artifacts (license plate, watermark, reflections), and environment/floor/background/lighting.\n'
    'STRICTLY REMOVE all core design/styling details even if mentioned in the raw text: body lines, angular/sleek styling, headlights, taillights, grille patterns, grille dots, vents, spoilers, pillar styles, and wheel rim designs.\n'
    'Example: "sleek black car with glowing white headlights and grid grille on a studio floor" -> "<trigger>, front view of a black car standing on a studio floor".\n'
    'Output ONLY ONE single plain English line starting with "<trigger>, ". No markdown, no quotes, no commentary.'
)

_jobs_lock = threading.Lock()
_jobs = {}
_active_job_id = None


def _parse_used_numbers(used_text):
    nums = []
    for token in re.findall(r'\d+', str(used_text or '')):
        nums.append(int(token))
    return nums


def load_registry():
    """Parse realtime-lora-captioner/lora-registry.md into structured rows."""
    if not REGISTRY_PATH.is_file():
        return {'updated': '', 'rows': [], 'brand_count': 0, 'total_cars': 0, 'path': str(REGISTRY_PATH)}
    text = REGISTRY_PATH.read_text(encoding='utf-8')
    updated = ''
    rows = []
    for line in text.splitlines():
        m_upd = re.match(r'^最后更新：\s*(.+)$', line.strip())
        if m_upd:
            updated = m_upd.group(1).strip()
            continue
        stripped = line.strip()
        if not stripped.startswith('|') or stripped.startswith('| 品牌') or set(stripped.replace('|', '').replace('-', '').strip()) == set():
            continue
        parts = [c.strip() for c in stripped.strip('|').split('|')]
        if len(parts) < 5:
            continue
        brand, pinyin, used_str, next_str, notes = parts[:5]
        used_nums = _parse_used_numbers(used_str)
        next_match = re.search(r'\d+', next_str)
        next_num = int(next_match.group(0)) if next_match else (max(used_nums) + 1 if used_nums else 1)
        rows.append({
            'brand': brand,
            'pinyin': pinyin.upper(),
            'used': used_str,
            'used_nums': used_nums,
            'count': len(used_nums),
            'next_num': next_num,
            'notes': notes,
        })
    return {
        'updated': updated,
        'rows': rows,
        'brand_count': len(rows),
        'total_cars': sum(r['count'] for r in rows),
        'path': str(REGISTRY_PATH),
    }


def _find_brand_row(rows, brand='', pinyin=''):
    b_norm = (brand or '').strip().casefold()
    p_norm = re.sub(r'[^A-Za-z]', '', pinyin or '').upper()
    if b_norm:
        for row in rows:
            if row['brand'].casefold() == b_norm:
                return row
    if p_norm:
        for row in rows:
            if row['pinyin'].upper() == p_norm:
                return row
    if b_norm:
        for row in rows:
            if b_norm in row['brand'].casefold() or row['brand'].casefold() in b_norm:
                return row
    return None


def check_trigger(trigger):
    """Check whether a manual trigger conflicts with existing registry numbers."""
    text = str(trigger or '').strip()
    if not text:
        return {'valid': False, 'conflict': False, 'message': '请输入触发词'}
    reg = load_registry()
    upper = text.upper()
    vtype = py = num_str = ''
    row = None

    m_any = re.fullmatch(r'([A-Z]{2,16})(\d{2,})', upper)
    if m_any:
        head, num_str = m_any.groups()
        for cand in sorted(reg['rows'], key=lambda r: len(r['pinyin']), reverse=True):
            cand_py = cand['pinyin'].upper()
            if cand_py and head.endswith(cand_py) and len(head) > len(cand_py):
                prefix = head[:-len(cand_py)]
                if CUSTOM_PREFIX_RE.fullmatch(prefix):
                    vtype, py, row = prefix, cand_py, cand
                    break

    if not py:
        m = TRIGGER_RE.fullmatch(upper)
        if not m:
            return {'valid': True, 'conflict': False, 'parsed': None, 'message': '自定义触发词格式'}
        vtype, py, num_str = m.groups()
        row = _find_brand_row(reg['rows'], pinyin=py)

    num = int(num_str)
    if row and num in row['used_nums']:
        return {
            'valid': True,
            'conflict': True,
            'parsed': {'vehicle_type': vtype, 'pinyin': py, 'number': num, 'brand': row['brand']},
            'message': f'编号冲突：{row["brand"]}（{py}）已使用 {num:02d}，建议使用 {vtype}{py}{row["next_num"]:02d}',
        }
    return {
        'valid': True,
        'conflict': False,
        'parsed': {'vehicle_type': vtype, 'pinyin': py, 'number': num, 'brand': row['brand'] if row else ''},
        'message': f'可用编号（{row["brand"] if row else "新品牌 " + py} #{num:02d}）',
    }


def suggest_trigger(vehicle_type='J', brand='', pinyin=''):
    """Suggest next non-conflicting trigger word from local lora_registry.md."""
    vtype = _normalize_prefix(vehicle_type)
    reg = load_registry()
    row = _find_brand_row(reg['rows'], brand=brand, pinyin=pinyin)
    py = row['pinyin'] if row else re.sub(r'[^A-Za-z]', '', pinyin or '').upper()
    if not py and brand and unidecode:
        py = ''.join(unidecode(char).strip()[:1] for char in brand if char.isalnum())
        py = re.sub(r'[^A-Za-z]', '', py).upper()[:10]
    if not vtype:
        return {
            'trigger': '',
            'pinyin': py,
            'number': row['next_num'] if row else 1,
            'vehicle_type': '',
            'matched_brand': row['brand'] if row else (brand.strip() or ''),
            'is_new_brand': row is None,
            'conflict': False,
            'message': '请输入自定义车型前缀（1–8 位英文字母，如 EV / P）',
        }
    if not py:
        return {
            'trigger': '',
            'pinyin': '',
            'number': 1,
            'vehicle_type': vtype,
            'matched_brand': row['brand'] if row else '',
            'is_new_brand': row is None,
            'conflict': False,
            'message': '请输入品牌拼音首字母（如奥迪 AD、法拉利 FLL）',
        }
    num = max(row['next_num'], (max(row['used_nums']) + 1) if row['used_nums'] else 1) if row else 1
    trigger = f'{vtype}{py}{num:02d}'
    return {
        'trigger': trigger,
        'pinyin': py,
        'number': num,
        'vehicle_type': vtype,
        'matched_brand': row['brand'] if row else (brand.strip() or py),
        'is_new_brand': row is None,
        'conflict': False,
        'message': f'已匹配品牌「{row["brand"]}」，下一编号 {num:02d}' if row else f'新品牌「{brand.strip() or py}」，起始编号 01',
    }


def update_registry(brand, pinyin, number, dataset_name, vehicle_type='', vehicle_label=''):
    """Append a newly captioned set to local lora_registry.md without altering history."""
    brand = str(brand or '').strip()
    py = re.sub(r'[^A-Za-z]', '', str(pinyin or '')).upper()
    num = int(number)
    dataset_name = str(dataset_name or '').strip() or f'{py}{num:02d}'
    if not py or num < 1:
        raise ValueError('更新登记表需要有效的品牌拼音首字母与编号')
    _ensure_registry_file()

    lines = REGISTRY_PATH.read_text(encoding='utf-8').splitlines()
    today = datetime.date.today().isoformat()
    num_pad = f'{num:02d}'
    vtype = str(vehicle_type or '').strip().upper()
    vlabel = str(vehicle_label or '').strip()[:20]
    std_names = {'M': 'MPV', 'S': 'SUV', 'K': '卡车', 'J': '轿车/跑车'}
    if vtype in std_names:
        vtype_note = std_names[vtype]
    elif vlabel and vtype:
        vtype_note = f'{vlabel}/{vtype}'
    elif vtype:
        vtype_note = f'前缀 {vtype}'
    else:
        vtype_note = ''
    note_entry = f'{num_pad} {dataset_name}' + (f'（{vtype_note}）' if vtype_note else '')

    updated_lines = []
    matched = False
    for line in lines:
        if line.strip().startswith('最后更新：'):
            updated_lines.append(f'最后更新：{today}')
            continue
        stripped = line.strip()
        if (stripped.startswith('|') and not stripped.startswith('| 品牌')
                and set(stripped.replace('|', '').replace('-', '').strip()) != set()):
            parts = [c.strip() for c in stripped.strip('|').split('|')]
            if len(parts) >= 5 and (parts[1].upper() == py or (brand and parts[0].casefold() == brand.casefold())):
                matched = True
                used_nums = _parse_used_numbers(parts[2])
                if num in used_nums:
                    return load_registry()
                used_nums.append(num)
                used_text = ', '.join(f'{n:02d}' for n in sorted(set(used_nums)))
                next_num = max(used_nums) + 1
                notes = f'{parts[4]}、{note_entry}' if parts[4] else note_entry
                updated_lines.append(f'| {parts[0]} | {parts[1]} | {used_text} | {next_num:02d} | {notes} |')
                continue
        updated_lines.append(line)

    if not matched:
        brand_label = brand or py
        updated_lines.append(f'| {brand_label} | {py} | {num_pad} | {num + 1:02d} | {note_entry} |')

    temp = REGISTRY_PATH.with_suffix('.tmp')
    temp.write_text('\n'.join(updated_lines) + '\n', encoding='utf-8')
    os.replace(temp, REGISTRY_PATH)
    return load_registry()


def _find_florence_env():
    candidates = []
    for root in (comfy_generation.COMFY_ROOT, machine_paths.configured_comfy_root()):
        if root:
            candidates.append(Path(root))
    candidates.extend(machine_paths.discover_comfy_roots())
    seen = set()
    for root in candidates:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        model_dir = resolved / 'models' / 'LLM' / 'Florence-2-Flux-Large'
        node_py = resolved / 'custom_nodes' / 'ComfyUI-Florence2' / 'modeling_florence2.py'
        py_exe = machine_paths.comfy_python(resolved)
        if model_dir.is_dir() and node_py.is_file() and py_exe and py_exe.is_file():
            return {'comfy_root': resolved, 'python': py_exe, 'model_dir': model_dir}
    return None


def list_input_folders():
    if not INPUT_DIR.is_dir():
        return []
    return [
        {'name': p.name, 'path': str(p)}
        for p in sorted(INPUT_DIR.iterdir(), key=lambda x: x.name.casefold())
        if p.is_dir() and not p.name.startswith('.')
    ]


def info():
    online = glm_config.public()
    online['default_vision_model'] = online['model'] or 'glm-4v-flash'
    fl = _find_florence_env()
    qwen_ready = local_prompt.MODEL.is_file() and local_prompt.ENGINE.is_file()
    local_ready = bool(fl) and qwen_ready
    notes = []
    if not fl:
        notes.append('未检测到 ComfyUI 的 Florence-2-Flux-Large 视觉模型或插件')
    if not qwen_ready:
        notes.append('未检测到本地 Qwen3.8-27B 模型或推理引擎')
    return {
        'success': True,
        'online': online,
        'local': {
            'ready': local_ready,
            'florence_ready': bool(fl),
            'qwen_ready': qwen_ready,
            'comfy_root': str(fl['comfy_root']) if fl else '',
            'note': '本地离线双引擎就绪（Florence-2 看图 + Qwen3.8-27B 特征隔离）' if local_ready else '；'.join(notes),
        },
        'registry': load_registry(),
        'input_dir': str(INPUT_DIR) if INPUT_DIR.is_dir() else '',
        'input_subfolders': list_input_folders(),
        'vehicle_types': VEHICLE_TYPES,
    }


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r'(\d+)', path.name)]


def scan_folder(folder):
    raw = str(folder or '').strip().strip('"')
    if not raw:
        raise ValueError('请选择素材文件夹')
    root = Path(raw)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(f'素材目录不存在：{raw}')
    root = root.resolve()
    images = []
    directories = [root] + sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')), key=_natural_key)
    for p in (image for directory in directories for image in sorted(directory.iterdir(), key=_natural_key)):
        if not p.is_file() or p.suffix.casefold() not in IMAGE_EXTS:
            continue
        if not p.resolve().is_relative_to(root):
            continue
        txt_path = p.with_suffix('.txt')
        caption = ''
        has_txt = False
        if txt_path.is_file():
            caption = ' '.join(txt_path.read_text(encoding='utf-8-sig', errors='replace').splitlines()).strip()
            has_txt = bool(caption)
        width = height = 0
        try:
            with Image.open(p) as img:
                width, height = ImageOps.exif_transpose(img).size
        except OSError:
            pass
        images.append({
            'path': str(p),
            'group': str(p.parent),
            'group_name': p.parent.name,
            'filename': p.name,
            'txt_name': txt_path.name,
            'caption': caption,
            'has_txt': has_txt,
            'width': width,
            'height': height,
        })
    return {
        'success': True,
        'folder': str(root),
        'folder_name': root.name,
        'images': images,
    }


def clean_caption(text, trigger=''):
    """Normalize model output into one plain English line starting with trigger."""
    raw = str(text or '').strip()
    raw = re.sub(r'<think>[\s\S]*?</think>', '', raw, flags=re.IGNORECASE).strip()
    fenced = re.fullmatch(r'```(?:\w+)?\s*([\s\S]*?)\s*```', raw, flags=re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    if raw.startswith('{'):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for key in ('rewritten_prompt', 'caption', 'prompt', 'text'):
                    if isinstance(parsed.get(key), str) and parsed[key].strip():
                        raw = parsed[key].strip()
                        break
        except ValueError:
            pass
    line = ' '.join(raw.splitlines()).strip()
    line = re.sub(r'^(?:caption|output|result)\s*[:：]\s*', '', line, flags=re.IGNORECASE).strip()
    line = line.strip('"\'`').strip()
    trig = str(trigger or '').strip()
    if trig:
        pattern = re.compile(rf'^{re.escape(trig)}(?:[\s,，]+|$)', re.IGNORECASE)
        body = pattern.sub('', line, count=1).strip(' ,，')
        return f'{trig}, {body}' if body else trig
    return line


def save_captions(folder, items, registry_update=None, registry_updates=None):
    raw_folder = str(folder or '').strip().strip('"')
    if not raw_folder:
        raise ValueError('请先选择素材目录')
    root = Path(raw_folder).resolve()
    if not root.is_dir():
        raise ValueError(f'素材目录不存在：{raw_folder}')
    if not isinstance(items, list) or not items:
        raise ValueError('没有可保存的标签')

    saved = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('保存项格式无效')
        img_raw = str(item.get('path') or '').strip()
        if not img_raw:
            raise ValueError('缺少图片路径')
        img_path = Path(img_raw).resolve()
        if not img_path.is_relative_to(root) or img_path.suffix.casefold() not in IMAGE_EXTS or not img_path.is_file():
            raise ValueError(f'图片不在所选素材目录内：{img_raw}')
        text = ' '.join(str(item.get('caption') or '').splitlines()).strip()
        if not text:
            continue
        txt_path = img_path.with_suffix('.txt')
        txt_path.write_text(text + '\n', encoding='utf-8')
        saved.append(str(txt_path))

    reg_data = None
    if isinstance(registry_update, dict) and registry_update.get('enabled'):
        reg_data = update_registry(
            registry_update.get('brand', ''),
            registry_update.get('pinyin', ''),
            registry_update.get('number', 0),
            registry_update.get('dataset_name', root.name),
            registry_update.get('vehicle_type', ''),
            registry_update.get('vehicle_label', ''),
        )
    for entry in registry_updates or []:
        if isinstance(entry, dict) and entry.get('enabled') and any(str(Path(path).parent) == entry.get('folder') for path in saved):
            reg_data = update_registry(entry.get('brand', ''), entry.get('pinyin', ''), entry.get('number', 0), entry.get('dataset_name', ''), entry.get('vehicle_type', ''), entry.get('vehicle_label', ''))
    return {'success': True, 'saved_count': len(saved), 'saved': saved, 'registry': reg_data}


def import_to_input(folder, target_name='', items=None):
    """Copy current dataset images and captions into ROOT/input/<target_name> for training."""
    raw_folder = str(folder or '').strip().strip('"')
    if not raw_folder:
        raise ValueError('请先选择素材文件夹')
    root = Path(raw_folder).resolve()
    if not root.is_dir():
        raise ValueError(f'素材目录不存在：{raw_folder}')

    caption_override = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            img_raw = str(item.get('path') or '').strip()
            if not img_raw:
                continue
            try:
                img_path = Path(img_raw).resolve()
            except OSError:
                continue
            if not img_path.is_relative_to(root) or img_path.suffix.casefold() not in IMAGE_EXTS or not img_path.is_file():
                continue
            text = ' '.join(str(item.get('caption') or '').splitlines()).strip()
            if text:
                caption_override[img_path] = text

    input_root = INPUT_DIR.resolve()
    img_files = [
        p for p in sorted(root.iterdir(), key=_natural_key)
        if p.is_file() and p.suffix.casefold() in IMAGE_EXTS
    ]
    if not img_files:
        raise ValueError('当前目录没有可导入的图片文件')

    if root.is_relative_to(input_root) and root != input_root:
        caption_count = 0
        for img in img_files:
            txt_path = img.with_suffix('.txt')
            if img in caption_override:
                txt_path.write_text(caption_override[img] + '\n', encoding='utf-8')
                caption_count += 1
            elif txt_path.is_file() and txt_path.read_text(encoding='utf-8-sig', errors='replace').strip():
                caption_count += 1
        return {
            'success': True,
            'already_in_input': True,
            'target_dir': str(root),
            'target_name': root.name,
            'image_count': len(img_files),
            'caption_count': caption_count,
            'input_subfolders': list_input_folders(),
        }

    raw_name = str(target_name or '').strip() or root.name
    clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', raw_name).strip('. ')
    if not clean_name or clean_name in ('.', '..'):
        clean_name = f'dataset_{datetime.date.today().strftime("%Y%m%d")}'

    input_root.mkdir(parents=True, exist_ok=True)
    dest = (input_root / clean_name).resolve()
    if not dest.is_relative_to(input_root) or dest == input_root:
        raise ValueError('目标文件夹名称无效')
    dest.mkdir(parents=True, exist_ok=True)

    caption_count = 0
    for img in img_files:
        shutil.copy2(img, dest / img.name)
        dest_txt = dest / img.with_suffix('.txt').name
        if img in caption_override:
            dest_txt.write_text(caption_override[img] + '\n', encoding='utf-8')
            caption_count += 1
        elif img.with_suffix('.txt').is_file():
            shutil.copy2(img.with_suffix('.txt'), dest_txt)
            if dest_txt.read_text(encoding='utf-8-sig', errors='replace').strip():
                caption_count += 1

    return {
        'success': True,
        'already_in_input': False,
        'target_dir': str(dest),
        'target_name': clean_name,
        'image_count': len(img_files),
        'caption_count': caption_count,
        'input_subfolders': list_input_folders(),
    }


def _encode_image_data_uri(path: Path, max_edge=1024):
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert('RGB')
        w, h = rgb.size
        if max(w, h) > max_edge:
            scale = max_edge / max(w, h)
            rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format='JPEG', quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        return f'data:image/jpeg;base64,{b64}'


def _caption_with_api_vision(img_path: Path, trigger: str, cfg: dict):
    data_uri = _encode_image_data_uri(img_path)
    user_text = (
        f'Trigger word: {trigger}\n'
        'Describe ONLY variable elements (camera angle, base color & broad category, temporary plates/watermarks, floor/background/lighting). '
        'Do NOT describe signature body shapes, headlights, taillights, grille, pillars, or wheel design. '
        f'Return ONE single English line starting with "{trigger}, ".'
    )
    payload = {
        'model': cfg['model'],
        'messages': [
            {'role': 'system', 'content': _VISION_SYSTEM_PROMPT},
            {'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': data_uri}},
                {'type': 'text', 'text': user_text},
            ]},
        ],
        'temperature': 0.25,
        'max_tokens': 300,
    }
    data = prompt_api.call(cfg['api_url'], cfg['_key'], '/chat/completions', payload, timeout=90)
    try:
        content = data['choices'][0]['message']['content']
    except (KeyError, IndexError, TypeError):
        raise ValueError('视觉 API 未返回有效内容') from None
    return clean_caption(content, trigger)


def _isolate_with_text_llm(base_url, api_key, model_name, raw_caption, trigger, *, local=False):
    user_text = (
        f'Trigger word: {trigger}\n'
        f'Raw visual description: {raw_caption}\n'
        f'Output ONE single English line starting with "{trigger}, ".'
    )
    payload = {
        'model': model_name,
        'messages': [
            {'role': 'system', 'content': _TEXT_ISOLATE_SYSTEM_PROMPT},
            {'role': 'user', 'content': user_text},
        ],
        'temperature': 0.25,
        'top_p': 0.8,
        'max_tokens': 300,
    }
    data = prompt_api.call(base_url, api_key, '/chat/completions', payload, local=local, timeout=120 if local else 60)
    try:
        content = data['choices'][0]['message']['content']
    except (KeyError, IndexError, TypeError):
        raise ValueError('文本模型未返回有效标签') from None
    return clean_caption(content, trigger)


def _run_florence_batch(fl_env, image_paths, on_item, cancelled):
    if not FLORENCE_WORKER.is_file():
        raise FileNotFoundError(f'缺少 Florence 工作脚本：{FLORENCE_WORKER.name}')
    # Ensure sufficient VRAM by unloading ComfyUI models if needed.
    try:
        free_mib = comfy_generation._free_vram_mib()
    except Exception:
        free_mib = 99999
    if free_mib < 6000:
        try:
            comfy_generation.unload_vram()
        except Exception:
            pass

    results = {}
    with tempfile.NamedTemporaryFile('w', suffix='.json', encoding='utf-8', delete=False) as tf:
        json.dump([str(p) for p in image_paths], tf, ensure_ascii=False)
        manifest_path = Path(tf.name)

    env = os.environ.copy()
    env.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'PYTHONIOENCODING': 'utf-8'})
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    proc = subprocess.Popen(
        [str(fl_env['python']), str(FLORENCE_WORKER), '--comfy-root', str(fl_env['comfy_root']), '--manifest', str(manifest_path)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        creationflags=flags,
    )
    tail = []
    try:
        with local_prompt.windows_process_job(proc) if os.name == 'nt' else _noop_ctx():
            for line in proc.stdout:
                if cancelled():
                    proc.kill()
                    raise CancelledError()
                line = line.rstrip('\r\n')
                if line.startswith('@@FLORENCE_JSON@@'):
                    item = json.loads(line[len('@@FLORENCE_JSON@@'):])
                    results[item['path']] = item['caption']
                    on_item(item)
                elif line.strip():
                    tail.append(line)
                    if len(tail) > 25:
                        tail.pop(0)
            rc = proc.wait()
            if cancelled():
                raise CancelledError()
            if rc != 0:
                raise RuntimeError('Florence-2 看图失败：' + '\n'.join(tail[-6:]))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        manifest_path.unlink(missing_ok=True)
    return results


class _noop_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def start_job(data):
    global _active_job_id
    if not isinstance(data, dict):
        raise ValueError('请求参数无效')
    trigger = str(data.get('trigger') or '').strip()
    group_triggers = data.get('group_triggers')
    if group_triggers is not None and (not isinstance(group_triggers, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) or not v.strip() or len(v.strip()) > 80
        for k, v in group_triggers.items()
    )):
        raise ValueError('请为每个素材文件夹确认有效的触发词')
    if group_triggers is None and (not trigger or len(trigger) > 80):
        raise ValueError('请先确认有效的触发词')
    raw_folder = str(data.get('folder') or '').strip().strip('"')
    if not raw_folder:
        raise ValueError('请先选择素材文件夹')
    root = Path(raw_folder).resolve()
    if not root.is_dir():
        raise ValueError(f'素材目录不存在：{raw_folder}')

    engine = data.get('engine', 'api')
    if engine not in ('api', 'local'):
        raise ValueError('打标引擎必须为 api 或 local')
    use_vision = bool(data.get('use_vision', True))
    skip_existing = bool(data.get('skip_existing', True))
    auto_save = bool(data.get('auto_save', False))
    vision_model = str(data.get('vision_model') or '').strip()
    registry_update = data.get('registry_update')
    registry_updates = data.get('registry_updates', [])
    if not isinstance(registry_updates, list) or any(not isinstance(entry, dict) for entry in registry_updates):
        raise ValueError('登记表参数无效')

    req_images = data.get('images')
    if not isinstance(req_images, list) or not req_images:
        raise ValueError('没有可打标的图片')
    targets = []
    triggers_by_image = {}
    for raw in req_images:
        p = Path(str(raw)).resolve()
        if not p.is_relative_to(root) or p.suffix.casefold() not in IMAGE_EXTS or not p.is_file():
            raise ValueError(f'图片不在所选素材目录内：{raw}')
        if skip_existing and p.with_suffix('.txt').is_file() and p.with_suffix('.txt').read_text(encoding='utf-8-sig', errors='replace').strip():
            continue
        image_trigger = group_triggers.get(str(p.parent), '').strip() if group_triggers is not None else trigger
        if not image_trigger:
            raise ValueError(f'请确认文件夹 {p.parent.name} 的触发词')
        targets.append(p)
        triggers_by_image[str(p)] = image_trigger
    if not targets:
        raise ValueError('所选图片均已有标签，如需重打请取消勾选「跳过已有标签」')

    api_cfg = None
    fl_env = None
    if engine == 'api':
        api_cfg = glm_config.internal()
        if vision_model:
            api_cfg['model'] = vision_model
        if not api_cfg.get('_key'):
            raise ValueError('请先在左下角「设置」填写 API Key，或改用本地离线引擎')
        if not use_vision:
            fl_env = _find_florence_env()
            if not fl_env:
                raise ValueError('关闭视觉看图时需使用本地 Florence-2 看图，当前未检测到 Florence-2')
    else:
        fl_env = _find_florence_env()
        if not fl_env:
            raise ValueError('未检测到 ComfyUI 的 Florence-2-Flux-Large 视觉模型或插件')
        if not (local_prompt.MODEL.is_file() and local_prompt.ENGINE.is_file()):
            raise ValueError('未检测到本地 Qwen3.8-27B 模型或推理引擎')

    with _jobs_lock:
        if _active_job_id and _jobs.get(_active_job_id, {}).get('state') == 'running':
            raise RuntimeError('已有打标任务正在运行，请等待完成或停止后再试')
        job_id = secrets.token_hex(12)
        cancel_ev = threading.Event()
        job = _jobs[job_id] = {
            'state': 'running',
            'phase': '准备打标…',
            'total': len(targets),
            'completed': 0,
            'current_file': '',
            'results': {},
            'raw_captions': {},
            'saved_paths': [],
            'registry': None,
            'error': '',
            '_cancel': cancel_ev,
        }
        _active_job_id = job_id

    def cancelled():
        return cancel_ev.is_set()

    def worker():
        global _active_job_id
        try:
            if engine == 'api' and use_vision:
                for idx, img_path in enumerate(targets):
                    if cancelled():
                        raise CancelledError()
                    with _jobs_lock:
                        job.update(phase=f'在线视觉 API 打标中（{idx + 1}/{len(targets)}）', current_file=img_path.name)
                    cap = _caption_with_api_vision(img_path, triggers_by_image[str(img_path)], api_cfg)
                    if auto_save and cap:
                        img_path.with_suffix('.txt').write_text(cap + '\n', encoding='utf-8')
                    with _jobs_lock:
                        job['results'][str(img_path)] = cap
                        if auto_save and cap:
                            job['saved_paths'].append(str(img_path))
                        job['completed'] = idx + 1
            else:
                # Stage 1: Florence-2 vision captioning
                with comfy_generation.gpu_access():
                    if comfy_generation.training_active():
                        raise RuntimeError('当前有训练任务占用显存，请等训练结束或改用在线视觉 API')
                    with _jobs_lock:
                        job['phase'] = f'正在加载本地 Florence-2 视觉模型…'

                    def on_fl_item(item):
                        fname = Path(item['path']).name
                        with _jobs_lock:
                            job['raw_captions'][item['path']] = item['caption']
                            done = len(job['raw_captions'])
                            job.update(
                                phase=f'Florence-2 正在看图（{done}/{len(targets)}）',
                                current_file=fname,
                            )

                    raw_map = _run_florence_batch(fl_env, targets, on_fl_item, cancelled)

                    if engine == 'api':
                        # API text isolation
                        for idx, img_path in enumerate(targets):
                            if cancelled():
                                raise CancelledError()
                            with _jobs_lock:
                                job.update(phase=f'API 特征隔离精修（{idx + 1}/{len(targets)}）', current_file=img_path.name)
                            cap = _isolate_with_text_llm(
                                api_cfg['api_url'], api_cfg['_key'], api_cfg['model'],
                                raw_map.get(str(img_path), ''), triggers_by_image[str(img_path)], local=False,
                            )
                            if auto_save and cap:
                                img_path.with_suffix('.txt').write_text(cap + '\n', encoding='utf-8')
                            with _jobs_lock:
                                job['results'][str(img_path)] = cap
                                if auto_save and cap:
                                    job['saved_paths'].append(str(img_path))
                                job['completed'] = idx + 1
                    else:
                        # Stage 2: Local Qwen3.8-27B feature isolation
                        with _jobs_lock:
                            job['phase'] = '正在释放 Florence-2 显存并准备本地 Qwen3.8-27B…'
                        comfy_generation._prepare_local_gpu(cancelled)
                        with _jobs_lock:
                            job['phase'] = '正在启动本地 Qwen3.8-27B（Bonsai）…'
                        with local_prompt.session(cancelled) as base_url:
                            for idx, img_path in enumerate(targets):
                                if cancelled():
                                    raise CancelledError()
                                with _jobs_lock:
                                    job.update(phase=f'Qwen3.8-27B 特征隔离精修（{idx + 1}/{len(targets)}）', current_file=img_path.name)
                                cap = _isolate_with_text_llm(
                                    base_url, '', local_prompt.MODEL_ID,
                                    raw_map.get(str(img_path), ''), triggers_by_image[str(img_path)], local=True,
                                )
                                if auto_save and cap:
                                    img_path.with_suffix('.txt').write_text(cap + '\n', encoding='utf-8')
                                with _jobs_lock:
                                    job['results'][str(img_path)] = cap
                                    if auto_save and cap:
                                        job['saved_paths'].append(str(img_path))
                                    job['completed'] = idx + 1

            reg_data = None
            if (
                auto_save
                and job['saved_paths']
                and isinstance(registry_update, dict)
                and registry_update.get('enabled')
                and (str(registry_update.get('brand') or '').strip() or str(registry_update.get('pinyin') or '').strip())
            ):
                reg_data = update_registry(
                    registry_update.get('brand', ''),
                    registry_update.get('pinyin', ''),
                    registry_update.get('number', 0),
                    registry_update.get('dataset_name', root.name),
                    registry_update.get('vehicle_type', ''),
                    registry_update.get('vehicle_label', ''),
                )
            if auto_save:
                for entry in registry_updates:
                    if entry.get('enabled') and any(str(Path(path).parent) == entry.get('folder') for path in job['saved_paths']):
                        reg_data = update_registry(entry.get('brand', ''), entry.get('pinyin', ''), entry.get('number', 0), entry.get('dataset_name', ''), entry.get('vehicle_type', ''), entry.get('vehicle_label', ''))

            with _jobs_lock:
                job.update(state='complete', phase='打标完成', current_file='', registry=reg_data)
        except CancelledError:
            with _jobs_lock:
                job.update(state='cancelled', phase='已停止打标', current_file='')
        except Exception as exc:
            with _jobs_lock:
                job.update(state='error', phase='打标失败', error=str(exc)[:800], current_file='')
        finally:
            with _jobs_lock:
                if _active_job_id == job_id:
                    _active_job_id = None

    threading.Thread(target=worker, name='captioner-job', daemon=True).start()
    return {'success': True, 'job_id': job_id, 'total': len(targets)}


def job_status(job_id):
    with _jobs_lock:
        job = _jobs.get(str(job_id or ''))
        if not job:
            raise ValueError('打标任务不存在或应用已重启')
        return {'success': True, **{k: v for k, v in job.items() if not k.startswith('_')}}


def cancel_job(job_id):
    with _jobs_lock:
        job = _jobs.get(str(job_id or ''))
        if not job:
            return {'success': True, 'message': '任务已结束'}
        if job['state'] != 'running':
            return {'success': True, 'message': '任务已结束'}
        job['_cancel'].set()
        job['phase'] = '正在停止打标…'
        return {'success': True, 'message': '正在停止打标…'}
