"""Fixed ComfyUI workflows for the Studio image upscaler."""
import base64
import io
import json
import re
import secrets
import urllib.parse
from pathlib import Path

import comfy_generation as comfy


WORKFLOW_DIR = Path(__file__).resolve().parent / 'workflows'
METHODS = {'model': '模型放大', 'ttp': 'TTP高清放大', 'seedvr2': 'SEEDVR2.5放大', 'ttp_qwen': 'Qwen2.1 image放大'}
QWEN_TURBO = '功能\\qwen2.1\\qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors'
PREFIX = '画造/放大'
RESOLUTIONS = {2048: '2K', 4096: '4K'}


def _choices(nodes, node, field):
    fields = nodes.get(node, {}).get('input', {})
    spec = fields.get('required', {}).get(field) or fields.get('optional', {}).get(field, [])
    if not spec:
        return []
    return spec[0] if isinstance(spec[0], list) else spec[1].get('options', []) if len(spec) > 1 else []


def _workflow(method):
    if method not in METHODS:
        raise ValueError('放大方式无效')
    return json.loads((WORKFLOW_DIR / (method + '.json')).read_text(encoding='utf-8'))


def _qwen_turbo(graph):
    graph['turbo'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {
        'model': ['consistency', 0], 'lora_name': QWEN_TURBO, 'strength_model': 0.5}}
    graph['cache']['inputs']['model'] = ['turbo', 0]


def _missing_assets(graph, nodes):
    fields = {
        'Florence2ModelLoader': ('model',), 'DualCLIPLoader': ('clip_name1', 'clip_name2'),
        'NunchakuFluxDiTLoader': ('model_path',), 'NunchakuFluxLoraLoader': ('lora_name',),
        'UNETLoader': ('unet_name',), 'CLIPLoader': ('clip_name',), 'LoraLoaderModelOnly': ('lora_name',),
        'VAELoader': ('vae_name',),
    }
    return list(dict.fromkeys(
        value for node in graph.values() for field in fields.get(node['class_type'], ())
        if (value := node['inputs'][field]) not in _choices(nodes, node['class_type'], field)
    ))


def options():
    nodes = comfy.request('/object_info', timeout=15)
    models = _choices(nodes, 'UpscaleModelLoader', 'model_name')
    dits = _choices(nodes, 'SeedVR2LoadDiTModel', 'model')
    vaes = _choices(nodes, 'SeedVR2LoadVAEModel', 'model')
    installed = set(comfy.request('/models/seedvr2')) if dits and vaes else set()
    vae = next((v for v in vaes if v in installed), '')
    seed_models = [m for m in dits if m in installed] if vae else []
    methods = {}
    for method, name in METHODS.items():
        graph = _workflow(method)
        if method == 'ttp_qwen':
            _qwen_turbo(graph)
        missing = sorted({node['class_type'] for node in graph.values()} - nodes.keys())
        model_id, model_field = {'seedvr2': ('dit', 'model'), 'ttp_qwen': ('model', 'unet_name')}.get(method, ('model', 'model_name'))
        default = graph[model_id]['inputs'][model_field]
        choices = seed_models if method == 'seedvr2' else models
        if method == 'ttp_qwen':
            choices = [default] if default in _choices(nodes, 'UNETLoader', model_field) else []
        error = '缺少 ComfyUI 节点：' + '、'.join(missing) if missing else ''
        if not error:
            assets = _missing_assets(graph, nodes)
            if assets:
                error = '工作流缺少模型文件：' + '、'.join(assets)
        if not error and not choices:
            error = '未检测到已安装的 SeedVR2 DiT 和 VAE 权重' if method == 'seedvr2' else '未检测到放大模型'
        methods[method] = {'name': name, 'models': choices, 'default': default, 'error': error}
        if method == 'ttp_qwen':
            methods[method]['prompt'] = graph['condition']['inputs']['prompt']
        if method == 'ttp':
            controls = {}
            for key, node_id, field in (('sampler', 'sampler', 'sampler_name'), ('scheduler', 'scheduler', 'scheduler')):
                node = graph[node_id]
                values = _choices(nodes, node['class_type'], field)
                default = node['inputs'][field]
                controls[key] = {'choices': values, 'default': default if default in values else next(iter(values), '')}
            controls['denoise'] = graph['scheduler']['inputs']['denoise']
            methods[method]['controls'] = controls
            if not error and any(not controls[key]['choices'] for key in ('sampler', 'scheduler')):
                methods[method]['error'] = '未检测到 TTP 可用的采样器或调度器'
    return {'success': True, 'methods': methods, 'vae': vae, 'resolutions': RESOLUTIONS}


def _image_size(encoded):
    from PIL import Image, ImageOps

    if not isinstance(encoded, str) or len(encoded) > 28_000_000:
        raise ValueError('请选择不超过 20 MB 的图片')
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 20 * 1024 * 1024:
            raise ValueError()
        with Image.open(io.BytesIO(raw), formats=['PNG', 'JPEG', 'WEBP']) as img:
            if img.width * img.height > 16_000_000 or min(img.size) < 16 or max(img.size) > 8192:
                raise ValueError()
            return ImageOps.exif_transpose(img).size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError('请选择有效的 PNG、JPEG 或 WebP 图片（短边至少 16 px，不超过 1600 万像素）') from exc


def target_size(size, value, custom=False):
    if type(value) is not int or (not 64 <= value <= 8192 if custom else value not in RESOLUTIONS):
        raise ValueError('输出长边必须在 64 到 8192 像素之间' if custom else '请选择 2K 或 4K 输出尺寸')
    if value <= max(size):
        raise ValueError('输出长边必须大于原图长边')
    return tuple(round(side * value / max(size)) for side in size)


def _ttp_settings(data, controls):
    settings = {}
    for key, label in (('sampler', '采样器'), ('scheduler', '调度器')):
        value = data.get(key, controls[key]['default'])
        if value not in controls[key]['choices']:
            raise ValueError(f'所选 TTP {label}不可用，请重新选择')
        settings[key] = value
    denoise = data.get('denoise', controls['denoise'])
    if type(denoise) not in (int, float) or not 0 <= denoise <= 1:
        raise ValueError('TTP 重绘幅度必须在 0 到 1 之间')
    return dict(settings, denoise=denoise)


def build_graph(method, model, image, target, vae='', ttp_settings=None, qwen_settings=None):
    graph = _workflow(method)
    width, height = target
    graph['load']['inputs']['image'] = image
    graph['save']['inputs']['filename_prefix'] = PREFIX
    graph['final_size']['inputs'].update(width=width, height=height)
    if method == 'seedvr2':
        graph['dit']['inputs']['model'] = model
        graph['vae']['inputs']['model'] = vae
        graph['canvas']['inputs'].update(width=width, height=height)
    elif method == 'ttp_qwen':
        _qwen_turbo(graph)
        graph['canvas']['inputs'].update(width=width, height=height)
        if qwen_settings:
            graph['tile_size']['inputs'].update(width_factor=qwen_settings['tiles_x'], height_factor=qwen_settings['tiles_y'])
            graph['condition']['inputs']['prompt'] = qwen_settings['prompt']
        graph['sample']['inputs']['seed'] = secrets.randbits(48)
    else:
        graph['model']['inputs']['model_name'] = model
        if method == 'ttp':
            graph['noise']['inputs']['noise_seed'] = secrets.randbits(48)
            graph['caption']['inputs']['seed'] = secrets.randbits(48)
            if ttp_settings:
                graph['sampler']['inputs']['sampler_name'] = ttp_settings['sampler']
                graph['scheduler']['inputs'].update(scheduler=ttp_settings['scheduler'], denoise=ttp_settings['denoise'])
    return graph


def submit(data):
    method, model = data.get('method'), data.get('model')
    if not isinstance(method, str) or method not in METHODS or not isinstance(model, str):
        raise ValueError('请选择放大方式和模型')
    encoded = data.get('image')
    size = _image_size(encoded)
    target = target_size(size, data.get('size'), custom=method == 'ttp_qwen')
    qwen_settings = None
    if method == 'ttp_qwen':
        x, y = data.get('tiles_x', 3), data.get('tiles_y', 3)
        prompt = data.get('prompt', _workflow(method)['condition']['inputs']['prompt'])
        if type(x) is not int or type(y) is not int or not (1 <= x <= 10 and 1 <= y <= 10):
            raise ValueError('横向和纵向分块数必须为 1 到 10')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20000:
            raise ValueError('请输入不超过 20000 字的提示词')
        qwen_settings = {'tiles_x': x, 'tiles_y': y, 'prompt': prompt.strip()}
    with comfy.gpu_access():
        if comfy.training_active():
            raise RuntimeError('当前有训练任务占用显存，请在训练结束或停止后再放大')
        available = options()
        selected = available['methods'][method]
        if selected['error'] or model not in selected['models']:
            raise ValueError(selected['error'] or '所选放大模型已不可用，请重新检测')
        settings = _ttp_settings(data, selected['controls']) if method == 'ttp' else None
        queue = comfy.request('/queue')
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError('ComfyUI 正在处理其他任务，请稍后再试')
        image = comfy.upload_edit_image(encoded)['name']
        graph = build_graph(method, model, image, target, available['vae'], settings, qwen_settings)
        result = comfy.submit_graph(graph)
    return {'success': True, 'prompt_id': result['prompt_id']}


_cancelled = {}

def cancel(prompt_id):
    if not re.fullmatch(r'[0-9a-fA-F-]{36}', prompt_id):
        raise ValueError('任务编号无效')
    queue = comfy.request('/queue')
    active = next((item for key in ('queue_running', 'queue_pending') for item in queue.get(key, [])
                   if item[1] == prompt_id), None)
    if active is None:
        return {'success': True, 'message': '任务已结束'}
    if active[2].get('save', {}).get('inputs', {}).get('filename_prefix') != PREFIX:
        raise ValueError('找不到该放大任务')
    if len(_cancelled) >= 128:
        _cancelled.pop(next(iter(_cancelled)), None)
    _cancelled[prompt_id] = True
    try:
        comfy.stop_comfy_prompt(prompt_id)
    except Exception:
        _cancelled.pop(prompt_id, None)
        raise
    return {'success': True, 'message': '正在停止当前任务…'}


def result(prompt_id):
    if not re.fullmatch(r'[0-9a-fA-F-]{36}', prompt_id):
        raise ValueError('任务编号无效')
    record = comfy.request('/history/' + prompt_id).get(prompt_id)
    if not record:
        queue = comfy.request('/queue')
        for key, state in [('queue_running', 'running'), ('queue_pending', 'queued')]:
            if any(item[1] == prompt_id for item in queue.get(key, [])):
                phase = '正在停止当前任务…' if prompt_id in _cancelled else comfy.node_phase(prompt_id)
                return {'success': True, 'state': state, 'phase': phase}
        # The job can finish between the history and queue reads.
        record = comfy.request('/history/' + prompt_id).get(prompt_id)
        if not record:
            if prompt_id in _cancelled:
                return {'success': True, 'state': 'cancelled'}
            raise ValueError('放大任务已不在队列中，请重新提交')
    if record['prompt'][2].get('save', {}).get('inputs', {}).get('filename_prefix') != PREFIX:
        raise ValueError('找不到该放大任务')
    for kind, message in record.get('status', {}).get('messages', []):
        if kind == 'execution_error':
            raise RuntimeError(str(message.get('exception_message', '放大失败'))[:800])
        if kind == 'execution_interrupted':
            return {'success': True, 'state': 'cancelled'}
    images = record.get('outputs', {}).get('save', {}).get('images', [])
    if not images:
        raise RuntimeError('ComfyUI 没有返回放大图')
    item = images[0]
    params = urllib.parse.urlencode({k: item[k] for k in ('filename', 'subfolder', 'type')})
    return {'success': True, 'state': 'complete', 'url': comfy.COMFY_URL + '/view?' + params, 'filename': item['filename']}
