"""User-editable system prompt files; read afresh for every request."""
from pathlib import Path
PROMPT_DIR = Path(__file__).resolve().parent / 'system_prompts'
PRESET_FILES = {
    'FLUX · 文生图': 'flux_text.txt',
    'Z-Image Base · 文身图': 'zimage_tattoo.txt',
    'Qwen Image 2.1 · 文生图': 'qwen_text.txt',
    'FLUX.2 · 图片编辑': 'image_edit.txt',
    'Qwen Image 2.1 · 图片编辑': 'qwen_edit_skill.txt',
}
DEFAULT_PRESET = 'FLUX · 文生图'
MODEL_PRESETS = {
    'flux': DEFAULT_PRESET,
    'zimage': 'Z-Image Base · 文身图',
    'flux2_edit': 'FLUX.2 · 图片编辑',
    'qwen_edit': 'Qwen Image 2.1 · 图片编辑',
}
PRESET_MIGRATIONS = {
    'FLUX · 文生图（旧版）': DEFAULT_PRESET,
    'FLUX · 图片编辑': 'FLUX.2 · 图片编辑',
    'F2 / Qwen · 图片编辑（Qwen 官方）': 'FLUX.2 · 图片编辑',
    'FLUX.2 · 图片编辑（英文）': 'FLUX.2 · 图片编辑',
    'Qwen Image 2.1 · 图片编辑（旧版 Skill）': 'Qwen Image 2.1 · 图片编辑',
    'Qwen Image 2.1 · 文生图（官方）': 'Qwen Image 2.1 · 文生图',
}


def settings_for_model(settings, model):
    preset = MODEL_PRESETS.get(model) if isinstance(model, str) else None
    return dict(settings, preset=preset) if preset else settings


def read_prompt(preset):
    if preset not in PRESET_FILES: raise ValueError('提示词预设不存在')
    text = (PROMPT_DIR / PRESET_FILES[preset]).read_text(encoding='utf-8')
    if not text.strip(): raise ValueError('提示词文件为空')
    if len(text) > 100000: raise ValueError('提示词文件过长')
    return text
