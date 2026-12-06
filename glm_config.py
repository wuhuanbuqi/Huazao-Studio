"""Read and persist local GLM preferences without returning secret values to clients."""
import json
import os
import re
from pathlib import Path
from local_prompt import ENGINE, MODEL
from prompt_presets import PRESET_FILES, DEFAULT_PRESET, PRESET_MIGRATIONS

SETTINGS = Path(__file__).resolve().parent / 'runtime' / 'glm_settings.json'
FIELDS = ('provider','preset','model','api_url','temperature','top_p','max_tokens','seed')

def defaults():
    provider = 'local' if MODEL.is_file() and ENGINE.is_file() else 'api'
    return {'provider':provider, 'preset':DEFAULT_PRESET, 'api_url':'https://open.bigmodel.cn/api/paas/v4', 'model':'glm-4v-flash', 'temperature':0.9, 'top_p':0.7, 'max_tokens':1024, 'seed':'0', '_workflow_key':''}


def presets():
    return list(PRESET_FILES)


def internal():
    base=defaults()
    saved=json.loads(SETTINGS.read_text(encoding='utf-8')) if SETTINGS.is_file() else {}
    for name in FIELDS:
        if name in saved: base[name]=saved[name]
    base['preset'] = PRESET_MIGRATIONS.get(base.get('preset'), base.get('preset'))
    if base.get('preset') not in PRESET_FILES: base['preset'] = DEFAULT_PRESET
    base['_key'] = str(saved.get('api_key') or base['_workflow_key'] or os.environ.get('ZHIPUAI_API_KEY','')).strip()
    base['_custom_key'] = bool(saved.get('api_key'))
    base.pop('_workflow_key',None)
    return base

def public():
    settings=internal()
    return {'success':True, **{k:settings[k] for k in FIELDS}, 'presets':presets(), 'key_configured':bool(settings['_key']), 'custom_key':settings['_custom_key'], 'api_key':settings['_key']}

def save(data):
    if not isinstance(data,dict): raise ValueError('GLM 配置格式无效')
    current=internal()
    cfg={k:data.get(k,current[k]) for k in FIELDS}
    if cfg['provider'] not in ('api', 'local'): raise ValueError('提示词优化来源无效')
    cfg['preset']=str(cfg['preset']).strip()
    cfg['model']=str(cfg['model']).strip()
    if cfg['preset'] not in presets(): raise ValueError('提示词预设不存在')
    if not cfg['model'] or len(cfg['model'])>200: raise ValueError('模型名称无效')
    from urllib.parse import urlsplit
    cfg['api_url'] = str(cfg['api_url']).strip().rstrip('/')
    parts = urlsplit(cfg['api_url'])
    if parts.scheme not in ('http','https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment: raise ValueError('API 地址无效，请填写基础 URL')
    try:
        cfg['temperature']=float(cfg['temperature']);cfg['top_p']=float(cfg['top_p']);cfg['max_tokens']=int(cfg['max_tokens']);seed=int(cfg['seed'])
    except (ValueError,TypeError,OverflowError): raise ValueError('GLM 数值参数无效')
    if not 0<=cfg['temperature']<=1 or not 0<=cfg['top_p']<=1 or not 1<=cfg['max_tokens']<=4096 or not 0<=seed<=2**64-1: raise ValueError('GLM 参数超出范围')
    cfg['seed']=str(seed)
    old=json.loads(SETTINGS.read_text(encoding='utf-8')) if SETTINGS.is_file() else {}
    key_action=data.get('key_action','keep')
    if key_action=='replace':
        key=str(data.get('api_key','')).strip()
        if not key or len(key)>2000: raise ValueError('请输入有效的 API Key')
        cfg['api_key']=key
    elif key_action=='keep':
        if old.get('api_key'):cfg['api_key']=old['api_key']
    elif key_action!='workflow':raise ValueError('密钥选项无效')
    SETTINGS.parent.mkdir(parents=True,exist_ok=True)
    temp=SETTINGS.with_suffix('.tmp')
    temp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,SETTINGS)
    return public()
