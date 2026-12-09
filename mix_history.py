"""Persist reusable LoRA mix settings in the project runtime directory."""
import json
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

import comfy_generation

HISTORY = Path(__file__).resolve().parent / 'runtime' / 'mix_history.json'
_lock = RLock()


def records():
    with _lock:
        if not HISTORY.is_file():
            return []
        return json.loads(HISTORY.read_text(encoding='utf-8'))


def _write(history):
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    temp = HISTORY.with_suffix('.tmp')
    temp.write_text(json.dumps(history, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(HISTORY)


def _record_index(history, data):
    if not isinstance(data, dict) or not isinstance(data.get('id'), str) or not data['id']:
        raise ValueError('记录编号无效')
    for index, entry in enumerate(history):
        if entry['id'] == data['id']:
            return index
    raise ValueError('记录已不存在，请刷新参数历史')


def rename(data):
    name = data.get('name') if isinstance(data, dict) else None
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError('请输入 1–100 个字符的记录名称')
    with _lock:
        history = records()
        entry = history[_record_index(history, data)]
        entry['name'] = name.strip()
        _write(history)
    return entry


def delete(data):
    with _lock:
        history = records()
        entry = history.pop(_record_index(history, data))
        _write(history)
    return entry['id']


def save(data):
    if not isinstance(data, dict):
        raise ValueError('混抽参数格式无效')
    model = data.get('model')
    mix = data.get('mix')
    enabled = data.get('enabled')
    if model not in ('flux', 'zimage', 'flux2_edit') or not isinstance(mix, dict) or type(enabled) is not bool:
        raise ValueError('混抽参数格式无效')
    fixed, pool, ranges, slots = comfy_generation._prepare_mix({'model': model, 'mix': mix})
    if not fixed and not pool:
        raise ValueError('请先选择要保存的 LoRA')
    prompt = mix.get('prompt')
    if not isinstance(prompt, dict) or prompt.get('mode') not in ('off', 'once', 'per_image'):
        raise ValueError('提示词优化模式无效')
    variation = prompt.get('variation')
    if type(variation) is not int or not 1 <= variation <= 5:
        raise ValueError('提示词发散程度无效')
    name = data.get('name', '')
    if not isinstance(name, str) or len(name) > 100:
        raise ValueError('记录名称无效')
    mode = mix.get('mode', 'manual')
    entry = {
        'id': uuid4().hex, 'name': name.strip(), 'saved_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'model': model, 'enabled': enabled,
        'mix': {
            'fixed': fixed, 'pool': pool, 'count': len(ranges), 'mode': mode,
            'ranges': [list(pair) for pair in ranges] if mode == 'manual' else [],
            'slots': slots,
            'use_triggers': mix.get('use_triggers', False),
            'prompt': {'mode': prompt['mode'], 'variation': variation},
        },
    }
    with _lock:
        _write([entry, *records()])
    return entry
