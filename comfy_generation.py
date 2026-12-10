"""Local ComfyUI adapter for the image-generation workspace."""
import json
import base64
import re
from functools import lru_cache
from random import SystemRandom
import ctypes
import os
import secrets
import shutil
import sys
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import CancelledError
from collections import OrderedDict
from importlib.util import module_from_spec, spec_from_file_location
from contextlib import ExitStack, contextmanager
from pathlib import Path
import glm_config
import local_prompt
import machine_paths
from lora_triggers import TOKEN as LORA_TOKEN, dataset_trigger, library_trigger, save_trigger, sidecar
from prompt_presets import settings_for_model

COMFY_ROOT = machine_paths.startup_comfy_root()
COMFY_URL = 'http://127.0.0.1:8188'
MODEL_DIR = COMFY_ROOT / 'models' / 'loras' if COMFY_ROOT else None
COVER_DIR = Path(__file__).resolve().parent / 'web' / 'lora-covers'
WORKFLOW_DIR = Path(__file__).resolve().parent / 'workflows'

CONTROLNET_PREPROCESSORS = {
    'depth': {
        'type': 'depth', 'label': '深度 Depth Anything V2',
        'class_type': 'DepthAnythingV2Preprocessor',
        'defaults': {'ckpt_name': 'depth_anything_v2_vitl.pth'},
    },
    'canny': {
        'type': 'canny', 'label': '硬边缘 Canny',
        'class_type': 'CannyEdgePreprocessor',
        'defaults': {'low_threshold': 100, 'high_threshold': 200},
    },
    'lineart_realistic': {
        'type': 'lineart', 'label': '写实线稿 Realistic',
        'class_type': 'LineArtPreprocessor',
        'defaults': {'coarse': 'disable'},
    },
    'lineart_standard': {
        'type': 'lineart', 'label': '标准线稿 Standard',
        'class_type': 'LineartStandardPreprocessor',
        'defaults': {'guassian_sigma': 6.0, 'intensity_threshold': 8},
    },
    'lineart_anyline': {
        'type': 'lineart', 'label': '万能线稿 AnyLine',
        'class_type': 'AnyLineArtPreprocessor_aux',
        'defaults': {
            'merge_with_lineart': 'lineart_standard',
            'lineart_lower_bound': 0.0,
            'lineart_upper_bound': 1.0,
            'object_min_size': 36,
            'object_connectivity': 1,
        },
    },
}
_mix_roles = {'功能': 'fixed', '卡池': 'pool'}
_mix_families = {
    'flux1': 'flux', 'flux1dev': 'flux', 'fluxdev': 'flux',
    'flux2': 'flux2_edit', 'flux2klein': 'flux2_edit', 'flux2klein9b': 'flux2_edit',
    'zimage': 'zimage', 'zimagebase': 'zimage',
}
_mix_random = SystemRandom()
_rewrite_levels = (
    (0.25, '尽量保留原文的主体、构图和所有已有细节，只做必要的澄清和组织。'),
    (0.40, '贴近原始描述，只补足原文已有内容隐含的视觉细节。'),
    (0.55, '保留主体和要求，对原文留白处适度补充视觉细节。'),
    (0.75, '可在原文留白处探索不同的镜头、光影和氛围，保留明确指定的内容。'),
    (0.90, '在原文允许的范围内大胆探索视觉表现，保留主体和所有明确约束。'),
)
_mix_metadata_families = {
    'flux1': 'flux', 'flux1dev': 'flux', 'fluxdev': 'flux',
    'flux2klein9b': 'flux2_edit', 'zimage': 'zimage', 'zimagebase': 'zimage',
}
POOL_SUBDIR_BY_MODEL = {
    'flux': 'Flux1',
    'zimage_base': 'Zimage',
    'flux2_klein_9b': 'Flux2',
    'qwen_image_2': 'qwen2.1',
}
_COVER_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
_start_lock = threading.RLock()
_comfy_lifetime_lock = threading.Lock()
_comfy_lifetime = ExitStack()
_comfy_stopping = False
_managed_comfy = None
_startup_state = {"state": "idle", "message": "未启动 ComfyUI（请在左下角「设置」选择并启动）"}
_cpu_last = None
_cpu_lock = threading.Lock()
_gpu_lock = threading.Lock()
training_active = lambda: False


@contextmanager
def gpu_access():
    if not _gpu_lock.acquire(blocking=False):
        raise RuntimeError('本地提示词正在优化或释放显存，请稍后重试')
    try:
        yield
    finally:
        _gpu_lock.release()

def request(path, payload=None, timeout=8):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(COMFY_URL + path, data=data, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read()
            return json.loads(body.decode('utf-8')) if body else {}
    except urllib.error.HTTPError as exc:
        message = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError('ComfyUI 返回错误: ' + message[:4000]) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        location = f'{COMFY_ROOT} 中的 ' if COMFY_ROOT else ''
        raise RuntimeError(f'无法连接 ComfyUI，请启动 {location}ComfyUI（8188 端口）') from exc

def _own_comfy_process(process):
    try:
        with _comfy_lifetime_lock:
            if _comfy_stopping:
                raise RuntimeError('工作台正在关闭')
            if os.name == 'nt':
                _comfy_lifetime.enter_context(local_prompt.windows_process_job(process))
            else:
                _comfy_lifetime.callback(process.terminate)
    except Exception:
        if process.poll() is None:
            process.kill()
        raise


def stop_owned_comfy():
    global _comfy_stopping
    with _comfy_lifetime_lock:
        _comfy_stopping = True
        _comfy_lifetime.close()


def _stop_managed_comfy():
    global _managed_comfy
    with _comfy_lifetime_lock:
        _comfy_lifetime.close()
    proc = _managed_comfy
    _managed_comfy = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _is_comfy_server(process):
    args = process.cmdline()
    if not args or not re.fullmatch(r'pythonw?(?:\d+(?:\.\d+)?)?(?:\.exe)?', Path(args[0]).name.casefold()):
        return False
    for arg in args[1:]:
        if arg in ('-m', '-c', '-'):
            return False
        if not arg.startswith('-'):
            break
    else:
        return False
    script = Path(arg)
    if script.name.casefold() != 'main.py':
        return False
    if not script.is_absolute():
        script = Path(process.cwd()) / script
    root = script.parent
    return script.is_file() and (root / 'comfy').is_dir() and all(
        (root / name).is_file() for name in ('server.py', 'folder_paths.py'))


def stop_other_comfy(keep_pid=None):
    import psutil

    targets = {}
    protected = {os.getpid(), keep_pid}
    if keep_pid is not None:
        try:
            protected.update(child.pid for child in psutil.Process(keep_pid).children(recursive=True))
        except psutil.NoSuchProcess as exc:
            raise RuntimeError('工作台的 ComfyUI 已退出') from exc
    for process in psutil.process_iter():
        if process.pid in protected:
            continue
        try:
            if _is_comfy_server(process):
                targets[process.pid] = process
                for child in process.children(recursive=True):
                    if child.pid not in protected:
                        targets[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    for process in targets.values():
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied as exc:
            raise RuntimeError(f'无法停止其他 ComfyUI 进程（PID {process.pid}），请检查启动权限') from exc
    _, alive = psutil.wait_procs(list(targets.values()), timeout=8)
    if alive:
        raise RuntimeError('其他 ComfyUI 进程尚未退出，无法接管')


def _owns_comfy_port(process):
    import psutil

    try:
        root = psutil.Process(process.pid)
        for child in [root, *root.children(recursive=True)]:
            try:
                if any(c.status == psutil.CONN_LISTEN and c.laddr.port == 8188 for c in child.net_connections(kind='tcp4')):
                    return True
            except psutil.NoSuchProcess:
                continue
    except psutil.NoSuchProcess:
        pass
    return False


def set_comfy_root(root):
    global COMFY_ROOT, MODEL_DIR
    COMFY_ROOT = root
    MODEL_DIR = root / 'models' / 'loras' if root else None


def ensure_comfy_running():
    global _managed_comfy
    with _start_lock:
        if _managed_comfy is not None and _managed_comfy.poll() is None and _owns_comfy_port(_managed_comfy):
            request('/system_stats', timeout=3)
            return
        if COMFY_ROOT is None or not (COMFY_ROOT / 'main.py').is_file():
            raise RuntimeError('未指定 ComfyUI，请在画造左下角「设置」填写目录')
        executable = machine_paths.comfy_python(COMFY_ROOT)
        if executable is None:
            raise RuntimeError(f'在 {COMFY_ROOT} 附近未找到用于启动 ComfyUI 的 Python')
        stop_other_comfy()
        env = os.environ.copy()
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            env.pop(key, None)
        env.update({'NO_PROXY':'localhost,127.0.0.1,::1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','CUDA_MODULE_LOADING':'LAZY'})
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        log_path = machine_paths.ROOT / 'runtime' / 'comfy_startup.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('wb') as log:
            args = [str(executable), '-s', 'main.py', '--disable-auto-launch', '--listen', '127.0.0.1', '--port', '8188', '--disable-api-nodes']
            if executable.parent.name.casefold() in ('python_embeded', 'python_embedded'):
                args.append('--windows-standalone-build')
            process = subprocess.Popen(args, cwd=str(COMFY_ROOT), env=env, creationflags=flags, stdout=log, stderr=subprocess.STDOUT)
        _own_comfy_process(process)
        _managed_comfy = process
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'ComfyUI 启动失败（退出码 {process.returncode}），日志：{log_path}')
            try:
                if _owns_comfy_port(process):
                    request('/system_stats', timeout=3)
                    return
            except RuntimeError:
                pass
            time.sleep(2)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        raise RuntimeError(f'ComfyUI 启动超时，日志：{log_path}')


def configure_comfy_path(value):
    root = machine_paths.comfy_root(value)
    if _startup_state['state'] == 'loading':
        raise RuntimeError('ComfyUI 正在启动，请稍后再试')
    with gpu_access(), _start_lock:
        if training_active():
            raise RuntimeError('请先结束或停止训练，再连接 ComfyUI')
        if root != COMFY_ROOT and _managed_comfy is not None and _managed_comfy.poll() is None:
            _stop_managed_comfy()
        previous = COMFY_ROOT
        set_comfy_root(root)
        _startup_state.update(state='loading', message='正在验证并启动 ComfyUI…')
        try:
            ensure_comfy_running()
            machine_paths.save_comfy_root(root)
        except Exception as exc:
            if _managed_comfy is None or _managed_comfy.poll() is not None:
                set_comfy_root(previous)
                _startup_state.update(state='error', message=str(exc))
            else:
                _startup_state.update(state='ready', message='ComfyUI 已就绪')
            raise
        _startup_state.update(state='ready', message='ComfyUI 已就绪')
        return str(root)


def stop_comfy():
    global _comfy_lifetime, _managed_comfy
    with gpu_access(), _start_lock:
        if training_active():
            raise RuntimeError('请先结束或停止训练，再退出 ComfyUI')
        with _batch_lock:
            if _active_batch:
                raise RuntimeError('生图任务正在运行，请等任务结束后再退出 ComfyUI')
        if _managed_comfy is None or _managed_comfy.poll() is not None:
            _startup_state.update(state='idle', message='ComfyUI 已退出（可在左下角「设置」重新启动）')
            return {'success': True, 'message': 'ComfyUI 已退出，可在左下角「设置」重新启动'}
        queue = request('/queue', timeout=5)
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError('ComfyUI 有运行中或排队中的任务，请等任务结束后再退出')
        process = _managed_comfy
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            with _comfy_lifetime_lock:
                _comfy_lifetime.close()
                _comfy_lifetime = ExitStack()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        else:
            with _comfy_lifetime_lock:
                _comfy_lifetime.close()
                _comfy_lifetime = ExitStack()
        _managed_comfy = None
        _startup_state.update(state='idle', message='ComfyUI 已退出（可在左下角「设置」重新启动）')
        return {'success': True, 'message': 'ComfyUI 已正常退出，可在左下角「设置」重新启动'}


def list_comfy_installations():
    seen = {}
    for candidate in (COMFY_ROOT, machine_paths.configured_comfy_root(), *machine_paths.discover_comfy_roots()):
        if candidate is None:
            continue
        try:
            resolved = Path(candidate).resolve()
        except OSError:
            continue
        if machine_paths.is_comfy_root(resolved):
            seen[str(resolved).casefold()] = str(resolved)
    items = sorted(seen.values(), key=str.casefold)
    running = bool(_managed_comfy is not None and _managed_comfy.poll() is None and _startup_state.get('state') == 'ready')
    return {
        'success': True,
        'installations': items,
        'current': str(COMFY_ROOT or ''),
        'running': running,
        'state': _startup_state.get('state', 'idle'),
    }


def _node_choices(nodes, node_name, field):
    fields = nodes.get(node_name, {}).get('input', {})
    spec = fields.get('required', {}).get(field) or fields.get('optional', {}).get(field, [])
    if not spec:
        return []
    return spec[0] if isinstance(spec[0], list) else spec[1].get('options', []) if len(spec) > 1 else []


_MODEL_FIELD_DIRS = {
    ('NunchakuFluxDiTLoader', 'model_path'): 'models/diffusion_models',
    ('UNETLoader', 'unet_name'): 'models/diffusion_models',
    ('DualCLIPLoader', 'clip_name1'): 'models/text_encoders',
    ('DualCLIPLoader', 'clip_name2'): 'models/text_encoders',
    ('CLIPLoader', 'clip_name'): 'models/text_encoders',
    ('VAELoader', 'vae_name'): 'models/vae',
    ('LoraLoaderModelOnly', 'lora_name'): 'models/loras',
    ('NunchakuFluxLoraLoader', 'lora_name'): 'models/loras',
    ('Florence2ModelLoader', 'model'): 'models/LLM',
    ('UpscaleModelLoader', 'model_name'): 'models/upscale_models',
}


def _inspect_workflow(name, nodes, *, check_upscale_any=False):
    graph = _load_workflow(name)
    missing_nodes = sorted({node['class_type'] for node in graph.values()} - nodes.keys())
    missing_models = []
    seen = set()
    for node in graph.values():
        cls = node['class_type']
        if cls not in nodes:
            continue
        for (target_cls, field), folder in _MODEL_FIELD_DIRS.items():
            if cls != target_cls or field not in node.get('inputs', {}):
                continue
            if check_upscale_any and cls == 'UpscaleModelLoader':
                if not _node_choices(nodes, cls, field) and ('upscale_any', folder) not in seen:
                    seen.add(('upscale_any', folder))
                    missing_models.append({'file': '任意超分放大模型（如 4x-UltraSharp.pth）', 'dir': folder})
                continue
            value = node['inputs'][field]
            if value not in _node_choices(nodes, cls, field) and (value, folder) not in seen:
                seen.add((value, folder))
                missing_models.append({'file': value, 'dir': folder})
    return missing_nodes, missing_models


_STATIC_MODEL_ALIASES = {
    'models/diffusion_models': ('models/diffusion_models', 'models/unet'),
    'models/text_encoders': ('models/text_encoders', 'models/clip'),
    'models/vae': ('models/vae',),
    'models/loras': ('models/loras',),
    'models/LLM': ('models/LLM',),
    'models/upscale_models': ('models/upscale_models',),
    'models/controlnet': ('models/controlnet',),
    'models/SEEDVR2': ('models/SEEDVR2', 'models/seedvr2'),
}
_MODEL_EXTS = {'.safetensors', '.pth', '.pt', '.ckpt', '.bin', '.gguf', '.onnx', '.sft'}


def _extra_model_dirs(root, rel_folder):
    cfg_file = root / 'extra_model_paths.yaml'
    if not cfg_file.is_file():
        return []
    try:
        import yaml
        data = yaml.safe_load(cfg_file.read_text(encoding='utf-8')) or {}
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    keys = {Path(p).name.casefold() for p in _STATIC_MODEL_ALIASES.get(rel_folder, (rel_folder,))}
    dirs = []
    for section in data.values():
        if not isinstance(section, dict):
            continue
        base = section.get('base_path')
        base_dir = Path(str(base)).expanduser() if base else root
        if not base_dir.is_absolute():
            base_dir = root / base_dir
        for key, raw in section.items():
            if str(key).casefold() not in keys or not raw:
                continue
            for line in (raw if isinstance(raw, list) else str(raw).splitlines()):
                text = str(line).strip()
                if not text:
                    continue
                candidate = Path(text).expanduser()
                dirs.append(candidate if candidate.is_absolute() else base_dir / candidate)
    return dirs


def _scan_model_entries(root, rel_folder):
    rel_paths, basenames, model_files = set(), set(), []
    candidates = [root / p for p in _STATIC_MODEL_ALIASES.get(rel_folder, (rel_folder,))]
    candidates.extend(_extra_model_dirs(root, rel_folder))
    seen_dirs = set()
    for base in candidates:
        try:
            resolved = base.resolve()
        except OSError:
            continue
        if resolved in seen_dirs or not resolved.is_dir():
            continue
        seen_dirs.add(resolved)
        for cur_root, dir_names, file_names in os.walk(resolved):
            cur_path = Path(cur_root)
            try:
                rel_dir = cur_path.relative_to(resolved)
            except ValueError:
                continue
            for dname in dir_names:
                d_rel = (rel_dir / dname).as_posix()
                rel_paths.add(d_rel.casefold())
                basenames.add(dname.casefold())
            for fname in file_names:
                f_rel = (rel_dir / fname).as_posix()
                rel_paths.add(f_rel.casefold())
                basenames.add(fname.casefold())
                if Path(fname).suffix.casefold() in _MODEL_EXTS:
                    model_files.append(f_rel)
    return rel_paths, basenames, model_files


def _inspect_workflow_static(name, root, cache, *, check_upscale_any=False):
    graph = _load_workflow(name)
    missing_models, seen = [], set()
    for node in graph.values():
        cls = node.get('class_type')
        inputs = node.get('inputs', {})
        for (target_cls, field), folder in _MODEL_FIELD_DIRS.items():
            if cls != target_cls or field not in inputs:
                continue
            if folder not in cache:
                cache[folder] = _scan_model_entries(root, folder)
            rel_paths, basenames, model_files = cache[folder]
            if check_upscale_any and cls == 'UpscaleModelLoader':
                if not model_files and ('upscale_any', folder) not in seen:
                    seen.add(('upscale_any', folder))
                    missing_models.append({'file': '任意超分放大模型（如 4x-UltraSharp.pth）', 'dir': folder})
                continue
            value = str(inputs[field]).strip()
            norm = value.replace('\\', '/').casefold()
            found = norm in rel_paths or (cls == 'Florence2ModelLoader' and Path(norm).name in basenames)
            if not found and (value, folder) not in seen:
                seen.add((value, folder))
                missing_models.append({'file': value, 'dir': folder})
    return missing_models


def _verify_comfy_static(target_root):
    features = []
    py = machine_paths.comfy_python(target_root)
    features.append({
        'id': 'env',
        'name': 'ComfyUI 目录与 Python 环境',
        'group': '环境',
        'status': 'ok' if py else 'error',
        'missing_nodes': [],
        'missing_models': [],
        'note': f'目录结构有效，已检测到 Python：{py}' if py else '目录结构有效，但未找到可用的 Python 解释器（python_embeded / .venv / 系统 Python）',
    })
    cache = {}

    def add_static_check(fid, title, group, workflow_file, *, check_upscale_any=False):
        missing_models = _inspect_workflow_static(workflow_file, target_root, cache, check_upscale_any=check_upscale_any)
        status = 'ok' if not missing_models else 'error'
        features.append({
            'id': fid, 'name': title, 'group': group, 'status': status,
            'missing_nodes': [], 'missing_models': missing_models,
            'note': '模型文件齐全（节点与运行环境需启动后进一步验证）' if status == 'ok' else '缺少必要模型文件，请先补齐后再使用该功能',
        })

    add_static_check('flux', 'FLUX.1 Dev 文生图 / 图生图', '生图', 'flux_txt2img.json')

    _, _, cn_files = cache.setdefault('models/controlnet', _scan_model_entries(target_root, 'models/controlnet'))
    cn_missing = [] if cn_files else [{'file': 'FLUX.1-dev-ControlNet-Union-Pro-2.0.safetensors（或任意 FLUX ControlNet 模型）', 'dir': 'models/controlnet'}]
    features.append({
        'id': 'controlnet', 'name': 'FLUX.1 ControlNet（深度 / 线稿 / 边缘）', 'group': '生图',
        'status': 'ok' if not cn_missing else 'error',
        'missing_nodes': [],
        'missing_models': cn_missing,
        'note': f'已检测到 {len(cn_files)} 个 ControlNet 模型（预处理器节点需启动后检验）' if not cn_missing else '缺少 ControlNet 模型文件',
    })

    add_static_check('zimage', 'Z-Image Base 文生图 / 图生图', '生图', 'zimage_txt2img.json')
    add_static_check('flux2_edit', 'FLUX.2 Klein 9B 修图', '修图', 'flux2_edit.json')
    add_static_check('qwen_edit', 'Qwen 2.1 修图', '修图', 'qwen_edit.json')
    add_static_check('upscale_model', '高清放大 · 模型放大', '放大', 'model.json', check_upscale_any=True)
    add_static_check('upscale_ttp', '高清放大 · TTP 高清放大', '放大', 'ttp.json', check_upscale_any=True)

    _, _, seed_files = cache.setdefault('models/SEEDVR2', _scan_model_entries(target_root, 'models/SEEDVR2'))
    seed_missing = []
    if not any('vae' not in Path(f).name.casefold() for f in seed_files):
        seed_missing.append({'file': 'SeedVR2 DiT 模型（如 seedvr2_ema_3b_fp8_e4m3fn.safetensors）', 'dir': 'models/SEEDVR2'})
    if not any('vae' in Path(f).name.casefold() for f in seed_files):
        seed_missing.append({'file': 'SeedVR2 VAE 模型（如 ema_vae_fp16.safetensors）', 'dir': 'models/SEEDVR2'})
    features.append({
        'id': 'upscale_seedvr2', 'name': '高清放大 · SEEDVR2.5 放大', 'group': '放大',
        'status': 'ok' if not seed_missing else 'error',
        'missing_nodes': [],
        'missing_models': seed_missing,
        'note': '模型文件齐全（节点与运行环境需启动后进一步验证）' if not seed_missing else '缺少 SeedVR2 权重文件',
    })

    add_static_check('upscale_qwen', '高清放大 · Qwen 2.1 放大', '放大', 'ttp_qwen.json')

    summary = {
        'total': len(features),
        'ok': sum(1 for f in features if f['status'] == 'ok'),
        'warn': sum(1 for f in features if f['status'] == 'warn'),
        'error': sum(1 for f in features if f['status'] == 'error'),
    }
    return {'success': True, 'mode': 'static', 'comfy_root': str(target_root), 'summary': summary, 'features': features}


def verify_comfy_features(path=None):
    raw_path = str(path or '').strip()
    if raw_path:
        target_root = machine_paths.comfy_root(raw_path)
    elif COMFY_ROOT:
        target_root = Path(COMFY_ROOT).resolve()
    else:
        raise ValueError('请先选择或填写 ComfyUI 目录路径')

    live_match = (
        _startup_state.get('state') == 'ready'
        and COMFY_ROOT is not None
        and target_root.resolve() == Path(COMFY_ROOT).resolve()
    )
    if not live_match:
        return _verify_comfy_static(target_root)

    nodes = request('/object_info', timeout=20)
    features = []

    def add_workflow_check(fid, title, group, workflow_file, *, check_upscale_any=False):
        missing_nodes, missing_models = _inspect_workflow(workflow_file, nodes, check_upscale_any=check_upscale_any)
        status = 'ok' if not missing_nodes and not missing_models else 'error'
        features.append({
            'id': fid, 'name': title, 'group': group, 'status': status,
            'missing_nodes': missing_nodes, 'missing_models': missing_models,
            'note': '' if status == 'ok' else '缺少必要节点或模型，该功能暂不可用',
        })

    add_workflow_check('flux', 'FLUX.1 Dev 文生图 / 图生图', '生图', 'flux_txt2img.json')

    # FLUX.1 ControlNet check
    cn_req_nodes = [n for n in ('ControlNetLoader', 'ControlNetApplyAdvanced') if n not in nodes]
    cn_models = _node_choices(nodes, 'ControlNetLoader', 'control_net_name') if 'ControlNetLoader' in nodes else []
    missing_pre = [
        f"{spec['label']}（{spec['class_type']}）"
        for spec in CONTROLNET_PREPROCESSORS.values()
        if spec['class_type'] not in nodes
    ]
    cn_missing_models = [] if cn_models else [{'file': 'FLUX.1-dev-ControlNet-Union-Pro-2.0.safetensors（或任意 FLUX ControlNet 模型）', 'dir': 'models/controlnet'}]
    if cn_req_nodes or cn_missing_models:
        cn_status = 'error'
        cn_note = '缺少 ControlNet 节点或权重模型（不影响预处理预览）' if not cn_req_nodes else '缺少核心 ControlNet 节点'
    elif missing_pre:
        cn_status = 'warn'
        cn_note = f'部分预处理器节点缺失（缺少 {len(missing_pre)} 个），其余预处理器仍可正常使用'
    else:
        cn_status = 'ok'
        cn_note = f'已检测到 {len(cn_models)} 个 ControlNet 模型，全部 {len(CONTROLNET_PREPROCESSORS)} 种预处理器就绪'
    features.append({
        'id': 'controlnet', 'name': 'FLUX.1 ControlNet（深度 / 线稿 / 边缘）', 'group': '生图',
        'status': cn_status, 'missing_nodes': cn_req_nodes + missing_pre,
        'missing_models': cn_missing_models, 'note': cn_note,
    })

    add_workflow_check('zimage', 'Z-Image Base 文生图 / 图生图', '生图', 'zimage_txt2img.json')
    add_workflow_check('flux2_edit', 'FLUX.2 Klein 9B 修图', '修图', 'flux2_edit.json')
    add_workflow_check('qwen_edit', 'Qwen 2.1 修图', '修图', 'qwen_edit.json')
    add_workflow_check('upscale_model', '高清放大 · 模型放大', '放大', 'model.json', check_upscale_any=True)
    add_workflow_check('upscale_ttp', '高清放大 · TTP 高清放大', '放大', 'ttp.json', check_upscale_any=True)

    # SeedVR2 upscale check
    seed_nodes, _ = _inspect_workflow('seedvr2.json', nodes)
    seed_missing_models = []
    if not seed_nodes:
        dits = _node_choices(nodes, 'SeedVR2LoadDiTModel', 'model')
        vaes = _node_choices(nodes, 'SeedVR2LoadVAEModel', 'model')
        try:
            installed = set(request('/models/seedvr2', timeout=10)) if dits and vaes else set()
        except RuntimeError:
            installed = set()
        if not any(m in installed for m in dits):
            seed_missing_models.append({'file': 'SeedVR2 DiT 模型（如 seedvr2_ema_3b_fp8_e4m3fn.safetensors）', 'dir': 'models/SEEDVR2'})
        if not any(v in installed for v in vaes):
            seed_missing_models.append({'file': 'SeedVR2 VAE 模型（如 ema_vae_fp16.safetensors）', 'dir': 'models/SEEDVR2'})
    seed_status = 'ok' if not seed_nodes and not seed_missing_models else 'error'
    features.append({
        'id': 'upscale_seedvr2', 'name': '高清放大 · SEEDVR2.5 放大', 'group': '放大',
        'status': seed_status, 'missing_nodes': seed_nodes, 'missing_models': seed_missing_models,
        'note': '' if seed_status == 'ok' else '缺少 SeedVR2 节点或权重文件',
    })

    add_workflow_check('upscale_qwen', '高清放大 · Qwen 2.1 放大', '放大', 'ttp_qwen.json')

    summary = {
        'total': len(features),
        'ok': sum(1 for f in features if f['status'] == 'ok'),
        'warn': sum(1 for f in features if f['status'] == 'warn'),
        'error': sum(1 for f in features if f['status'] == 'error'),
    }
    return {'success': True, 'mode': 'live', 'comfy_root': str(target_root), 'summary': summary, 'features': features}

def start_background(on_complete):
    _startup_state.update(state='loading', message='后端正在加载…')
    def worker():
        try:
            ensure_comfy_running()
            if COMFY_ROOT:
                machine_paths.save_comfy_root(COMFY_ROOT)
        except Exception as exc:
            _startup_state.update(state='error', message=str(exc))
            on_complete(str(exc))
        else:
            _startup_state.update(state='ready', message='ComfyUI 已就绪')
            on_complete(None)
    threading.Thread(target=worker, name='comfy-startup', daemon=True).start()

def computer_status():
    result = {'success': True, **dict(_startup_state), 'comfy_root': str(COMFY_ROOT or ''),
              'comfy_path_setup': True,
              'cpu': None, 'ram': None, 'gpu': None, 'vram': None, 'temperature': None}
    if result['state'] == 'ready':
        try:
            if _managed_comfy is None or _managed_comfy.poll() is not None:
                raise RuntimeError('工作台的 ComfyUI 已退出')
            result['comfy_pid'] = _managed_comfy.pid
            queue = request('/queue', timeout=2)
            if queue.get('queue_running'):
                prompt_id = queue['queue_running'][0][1]
                result['message'] = node_phase(prompt_id) or 'ComfyUI 正在执行'
        except RuntimeError:
            result.update(state='error', message='ComfyUI 已断开，请检查后端状态')
    if os.name == 'nt':
        class FILETIME(ctypes.Structure):
            _fields_ = [('low', ctypes.c_uint32), ('high', ctypes.c_uint32)]
            def integer(self): return (self.high << 32) | self.low
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong), ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong), ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong), ('avail_extended_virtual', ctypes.c_ulonglong)]
        memory = MEMORYSTATUSEX(); memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)): result['ram'] = int(memory.load)
        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
            global _cpu_last
            current = (idle.integer(), kernel.integer() + user.integer())
            with _cpu_lock:
                if _cpu_last:
                    idle_diff=current[0]-_cpu_last[0]; total_diff=current[1]-_cpu_last[1]
                    if total_diff>0: result['cpu']=round(max(0,min(100,100*(1-idle_diff/total_diff))))
                _cpu_last=current
    try:
        output = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
        gpu, used, total, temp = [float(x.strip()) for x in output.stdout.splitlines()[0].split(',')]
        result.update(gpu=round(gpu), vram=round(used/total*100) if total else None, temperature=round(temp))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return result

def sampler_options():
    info = request('/object_info/KSampler', timeout=20)
    try:
        required = info['KSampler']['input']['required']
        return {'success':True, 'samplers':required['sampler_name'][0], 'schedulers':required['scheduler'][0]}
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError('无法读取 ComfyUI KSampler 参数') from exc

def _rewrite_settings(settings, level):
    if level is None:
        return settings
    if type(level) is not int or not 1 <= level <= len(_rewrite_levels):
        raise ValueError('请选择 1 到 5 档提示词发散程度')
    temperature, guidance = _rewrite_levels[level - 1]
    return dict(settings, temperature=temperature, rewrite_guidance=guidance)


def glm_request(text='', test=False, settings=None, variation=None, model=None):
    import prompt_api
    text = (text or ('一辆汽车' if test else '')).strip()
    if not text: raise ValueError('请输入提示词')
    settings = _rewrite_settings(settings_for_model(settings or glm_config.internal(), model), variation)
    if settings.get('provider') != 'local':
        return prompt_api.optimize(text, settings)
    with gpu_access():
        with _batch_lock:
            if _active_batch:
                raise RuntimeError('已有批量生图任务，请等任务结束后再优化提示词')
        _prepare_local_gpu()
        with local_prompt.session() as base:
            return local_prompt.optimize(base, text, settings)


def _free_vram_mib():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=5, check=True,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return int(result.stdout.splitlines()[0])


def _prepare_local_gpu(cancelled=lambda: False):
    if cancelled():
        raise CancelledError()
    if training_active():
        raise RuntimeError('本应用正在训练 LoRA，请等训练结束后再使用本地优化')
    try:
        queue = request('/queue', timeout=3)
    except RuntimeError as exc:
        reason = getattr(exc.__cause__, 'reason', None)
        if not isinstance(reason, ConnectionRefusedError):
            raise
        queue = None
    if queue and (queue.get('queue_running') or queue.get('queue_pending')):
        raise RuntimeError('ComfyUI 有运行中或排队中的任务，请等任务结束后再使用本地优化')

    minimum = 10 * 1024
    if _free_vram_mib() >= minimum:
        return
    if queue is not None:
        unload_vram()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if cancelled():
                raise CancelledError()
            if _free_vram_mib() >= minimum:
                return
            time.sleep(0.4)
    raise RuntimeError('本地 Bonsai 需要约 10 GiB 可用显存，请释放显存后重试')

def unload_vram():
    queue = request('/queue', timeout=5)
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI 有运行中或排队中的任务，请等任务结束后再卸载显存')
    request('/free', {'unload_models': True, 'free_memory': True}, timeout=10)
    return {'success': True, 'message': '已请求卸载 ComfyUI 模型并释放显存'}

@lru_cache(maxsize=512)
def _flat_lora_family(path, version):
    try:
        with path.open('rb') as file:
            prefix = file.read(8)
            length = int.from_bytes(prefix, 'little')
            if len(prefix) != 8 or not 0 < length <= min(8_000_000, version.st_size - 8):
                return None
            header = json.loads(file.read(length))
    except (OSError, ValueError, RecursionError):
        return None
    metadata = header.get('__metadata__') if isinstance(header, dict) else None
    if isinstance(metadata, dict):
        base = metadata.get('ss_base_model_version')
        if isinstance(base, str):
            return _mix_metadata_families.get(re.sub(r'[\s._-]+', '', base.casefold()))
    return None

def _find_local_cover(p: Path):
    for x in (
        *(p.with_suffix(ext) for ext in _COVER_SUFFIXES),
        p.with_name(p.stem + '.preview.png'),
        p.with_name(p.stem + '.preview.jpg'),
    ):
        if x.is_file():
            return x
    return None


def _resolve_lora_path(model_id):
    if MODEL_DIR is None or not isinstance(model_id, str):
        raise ValueError('未找到该 LoRA')
    root = MODEL_DIR.resolve()
    path = root.joinpath(*model_id.split('\\')).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != '.safetensors' or not path.is_file():
        raise ValueError('未找到该 LoRA')
    return path


def list_loras():
    if MODEL_DIR is None or not MODEL_DIR.exists(): return []
    try:
        covers = json.loads((COVER_DIR / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        covers = {}
    if not isinstance(covers, dict):
        covers = {}
    entries = []
    for p in MODEL_DIR.rglob('*.safetensors'):
        relative = p.relative_to(MODEL_DIR)
        rel = '\\'.join(relative.parts)
        folders = relative.parts[:-1]
        role = _mix_roles.get(folders[0]) if folders else None
        family = _mix_families.get(re.sub(r'[\s._-]+', '', folders[1].casefold())) if role and len(folders) > 1 else None
        if role and len(folders) == 1:
            try:
                family = _flat_lora_family(p, p.stat())
            except OSError:
                pass
        photo = _find_local_cover(p)
        if photo:
            image_url = '/api/thumbnail?path=' + urllib.parse.quote(str(photo))
        else:
            filename = covers.get(rel)
            if (isinstance(filename, str) and re.fullmatch(r'[a-zA-Z0-9_-]+\.jpg', filename)
                    and (COVER_DIR / filename).is_file()):
                image_url = '/lora-covers/' + filename
            else:
                image_url = ''
        entries.append({'id':rel,'name':p.stem,'cat':p.parent.name if folders else '未分类','trigger':library_trigger(p),'img':image_url, 'mix_role':role, 'mix_model':family})
    return sorted(entries,key=lambda x:x['name'].casefold())


def update_lora_trigger(model_id, trigger):
    path = _resolve_lora_path(model_id)
    return save_trigger(path, trigger)


def update_lora_cover(model_id, encoded):
    path = _resolve_lora_path(model_id)
    if not isinstance(encoded, str) or len(encoded) > 28_000_000:
        raise ValueError('图片过大，请选择不超过 20 MB 的图片')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError('图片数据无效') from exc
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):
        suffix = '.png'
    elif raw.startswith(b'\xff\xd8\xff'):
        suffix = '.jpg'
    elif raw.startswith(b'RIFF') and raw[8:12] == b'WEBP':
        suffix = '.webp'
    else:
        raise ValueError('请选择 PNG、JPEG 或 WebP 图片')
    target = path.with_suffix(suffix)
    part = path.with_suffix(suffix + '.part')
    try:
        part.write_bytes(raw)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    for ext in (*_COVER_SUFFIXES, '.preview.png', '.preview.jpg'):
        old = path.with_suffix(ext) if ext.count('.') == 1 else path.with_name(path.stem + ext)
        if old != target and old.is_file():
            old.unlink(missing_ok=True)
    return '/api/thumbnail?path=' + urllib.parse.quote(str(target)) + '&v=' + str(int(time.time() * 1000))


def lora_folder_path(root_folder='', subfolder=''):
    if MODEL_DIR is None:
        raise ValueError('尚未配置 ComfyUI 目录，请先在左下角「设置」选择 ComfyUI')
    base = MODEL_DIR.resolve()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    segs = []
    for raw in (root_folder, subfolder):
        seg = str(raw or '').strip()
        if not seg:
            continue
        if any(ch in seg for ch in ('/', '\\', ':', '\x00')) or seg in ('.', '..'):
            raise ValueError('非法的目录名称')
        segs.append(seg)
    target = base.joinpath(*segs).resolve() if segs else base
    if not target.is_relative_to(base):
        raise ValueError('非法的目录名称')
    if target.is_dir():
        return str(target)
    if len(segs) > 1 and (base / segs[0]).is_dir():
        return str((base / segs[0]).resolve())
    return str(base)


def _tag_frequency_trigger(path: Path):
    try:
        stat = path.stat()
        with path.open('rb') as file:
            length = int.from_bytes(file.read(8), 'little')
            if not 0 < length <= min(8_000_000, stat.st_size - 8):
                return ''
            metadata = json.loads(file.read(length)).get('__metadata__', {})
        tags = json.loads(metadata.get('ss_tag_frequency', '{}'))
        if not isinstance(tags, dict):
            return ''
        counts = {}
        for words in tags.values():
            if not isinstance(words, dict):
                continue
            for word, cnt in words.items():
                token = str(word or '').strip()
                if LORA_TOKEN.fullmatch(token):
                    counts[token] = counts.get(token, 0) + (int(cnt) if isinstance(cnt, (int, float)) else 1)
        if counts:
            return max(counts.items(), key=lambda kv: kv[1])[0]
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        pass
    return ''


def _stem_lookup_keys(stem: str):
    clean = re.sub(r'-(?:zimage-base|flux2-klein-9b|qwen-image-2\.1)$', '', stem, flags=re.IGNORECASE)
    keys = []
    for cand in (stem, clean):
        if cand and cand.casefold() not in keys:
            keys.append(cand.casefold())
    parts = re.split(r'[-_\s]', clean, maxsplit=1)
    if len(parts) == 2:
        prefix, rest = parts[0].strip(), parts[1].strip()
        if prefix and LORA_TOKEN.fullmatch(prefix) and prefix.casefold() not in keys:
            keys.append(prefix.casefold())
        if rest and rest.casefold() not in keys:
            keys.append(rest.casefold())
    return keys


def _build_local_asset_index(project_root: Path):
    out_covers = {}
    out_triggers = {}
    out_dir = project_root / 'output'
    if out_dir.is_dir():
        for f in out_dir.rglob('*'):
            if not f.is_file():
                continue
            suf = f.suffix.casefold()
            if suf not in _COVER_SUFFIXES and not f.name.endswith('.lora.json'):
                continue
            stem_key = (f.name[:-len('.lora.json')] if f.name.endswith('.lora.json') else f.stem).casefold()
            try:
                mtime = f.stat().st_mtime
            except OSError:
                mtime = 0
            if f.name.endswith('.lora.json'):
                try:
                    trig = str(json.loads(f.read_text(encoding='utf-8')).get('trigger') or '').strip()
                except (OSError, ValueError, TypeError):
                    trig = ''
                if trig and (stem_key not in out_triggers or mtime > out_triggers[stem_key][0]):
                    out_triggers[stem_key] = (mtime, trig)
            elif suf in _COVER_SUFFIXES:
                if stem_key not in out_covers or mtime > out_covers[stem_key][0]:
                    out_covers[stem_key] = (mtime, f)

    ds_covers = {}
    ds_triggers = {}
    for folder_name in ('history', 'input'):
        base_dir = project_root / folder_name
        if not base_dir.is_dir():
            continue
        candidates = [d for d in sorted(base_dir.iterdir(), key=lambda x: x.name.casefold()) if d.is_dir() and not d.name.startswith('.')]
        dirs_to_scan = []
        for d in candidates:
            dirs_to_scan.append(d)
            for sub in sorted(d.iterdir(), key=lambda x: x.name.casefold()):
                if sub.is_dir() and not sub.name.startswith('.'):
                    dirs_to_scan.append(sub)
        for d in dirs_to_scan:
            imgs = sorted(
                (p for p in d.iterdir() if p.is_file() and p.suffix.casefold() in _COVER_SUFFIXES),
                key=lambda x: x.name.casefold(),
            )
            if not imgs:
                continue
            caps = []
            for img in imgs:
                txt = img.with_suffix('.txt')
                if txt.is_file():
                    line = txt.read_text(encoding='utf-8-sig', errors='replace').splitlines()[0:1]
                    caps.append({'caption': line[0] if line else ''})
            trig = dataset_trigger(caps) if len(caps) == len(imgs) and caps else ''
            cover = imgs[0]
            try:
                mtime = cover.stat().st_mtime
            except OSError:
                mtime = 0
            name_key = d.name.casefold()
            if name_key not in ds_covers or mtime > ds_covers[name_key][0]:
                ds_covers[name_key] = (mtime, cover)
            if trig:
                if name_key not in ds_triggers or mtime > ds_triggers[name_key][0]:
                    ds_triggers[name_key] = (mtime, trig)
                tkey = trig.casefold()
                if tkey not in ds_covers or mtime > ds_covers[tkey][0]:
                    ds_covers[tkey] = (mtime, cover)
    return out_covers, out_triggers, ds_covers, ds_triggers


def complete_lora_assets(project_root=None, scope='pool'):
    if MODEL_DIR is None or not MODEL_DIR.exists():
        raise ValueError('当前 ComfyUI 的 LoRA 目录不存在，请先在左下角「设置」确认 ComfyUI 路径')
    root = Path(project_root or Path(__file__).resolve().parent).resolve()
    try:
        covers_manifest = json.loads((COVER_DIR / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        covers_manifest = {}
    if not isinstance(covers_manifest, dict):
        covers_manifest = {}

    out_covers, out_triggers, ds_covers, ds_triggers = _build_local_asset_index(root)
    checked = triggers_added = covers_added = missing_trig = missing_cov = 0
    for p in sorted(MODEL_DIR.rglob('*'), key=lambda x: x.name.casefold()):
        if not p.is_file() or p.suffix.lower() != '.safetensors':
            continue
        relative = p.relative_to(MODEL_DIR)
        rel = '\\'.join(relative.parts)
        folders = relative.parts[:-1]
        role = _mix_roles.get(folders[0]) if folders else None
        if scope == 'pool' and role == 'fixed':
            continue
        checked += 1
        keys = _stem_lookup_keys(p.stem)
        cur_trig = library_trigger(p)
        if not sidecar(p).is_file() or not cur_trig:
            found_trig = (
                cur_trig
                or _tag_frequency_trigger(p)
                or next((out_triggers[k][1] for k in keys if k in out_triggers), '')
                or next((ds_triggers[k][1] for k in keys if k in ds_triggers), '')
            )
            if found_trig:
                save_trigger(p, found_trig)
                cur_trig = found_trig
                triggers_added += 1
        if not cur_trig:
            missing_trig += 1

        manifest_name = covers_manifest.get(rel)
        has_manifest_cover = (
            isinstance(manifest_name, str)
            and re.fullmatch(r'[a-zA-Z0-9_-]+\.jpg', manifest_name)
            and (COVER_DIR / manifest_name).is_file()
        )
        if not _find_local_cover(p) and not has_manifest_cover:
            search_keys = list(keys)
            if cur_trig and cur_trig.casefold() not in search_keys:
                search_keys.append(cur_trig.casefold())
            src_cover = (
                next((out_covers[k][1] for k in search_keys if k in out_covers), None)
                or next((ds_covers[k][1] for k in search_keys if k in ds_covers), None)
            )
            if src_cover:
                shutil.copy2(src_cover, p.with_suffix(src_cover.suffix.lower()))
                covers_added += 1
            else:
                missing_cov += 1

    return {
        'success': True,
        'checked': checked,
        'triggers_added': triggers_added,
        'covers_added': covers_added,
        'still_missing_trigger': missing_trig,
        'still_missing_cover': missing_cov,
        'loras': list_loras(),
    }


def copy_trained_loras_to_comfy(items):
    st = computer_status()
    if st.get('state') != 'ready' or MODEL_DIR is None:
        raise RuntimeError('当前 ComfyUI 未启动，未执行复制。请先在左下角「设置」中启动并连接 ComfyUI。')
    if not isinstance(items, list) or not items:
        raise ValueError('当前没有可复制的训练成果')

    unique_items = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = str(item.get('file_path') or '').strip()
        if not raw:
            continue
        src = Path(raw).resolve()
        if src in seen:
            continue
        seen.add(src)
        unique_items.append((src, str(item.get('model_type') or 'flux')))
    if not unique_items:
        raise ValueError('当前没有可复制的训练成果')

    copied = []
    target_dirs = set()
    for src, model_type in unique_items:
        if not src.is_file() or src.suffix.lower() != '.safetensors':
            raise ValueError(f'训练权重文件不存在：{src.name}')
        subdir = POOL_SUBDIR_BY_MODEL.get(model_type, 'Flux1')
        dest_dir = (MODEL_DIR / '卡池' / subdir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        target_dirs.add(str(dest_dir))

        sc = sidecar(src)
        if sc.is_file():
            shutil.copy2(sc, dest_dir / sc.name)
        cov = _find_local_cover(src)
        if cov:
            shutil.copy2(cov, dest_dir / cov.name)

        dest_lora = dest_dir / src.name
        part = dest_lora.with_suffix('.safetensors.part')
        try:
            shutil.copy2(src, part)
            part.replace(dest_lora)
        finally:
            part.unlink(missing_ok=True)
        copied.append(str(dest_lora))

    return {
        'success': True,
        'copied': len(copied),
        'target_dirs': sorted(target_dirs),
        'files': copied,
    }

def upload_edit_image(encoded):
    if not isinstance(encoded, str) or len(encoded) > 28_000_000:
        raise ValueError('图片过大，请选择不超过 20 MB 的图片')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError('图片数据无效') from exc
    if raw.startswith(b'\x89PNG\r\n\x1a\n'): suffix = '.png'
    elif raw.startswith(b'\xff\xd8\xff'): suffix = '.jpg'
    elif raw.startswith(b'RIFF') and raw[8:12] == b'WEBP': suffix = '.webp'
    else: raise ValueError('请选择 PNG、JPEG 或 WebP 图片')
    boundary = 'huazao' + secrets.token_hex(12)
    name = 'huazao_edit_' + secrets.token_hex(16) + suffix
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + raw + f'\r\n--{boundary}--\r\n'.encode())
    req = urllib.request.Request(COMFY_URL + '/upload/image', data=body, headers={'Content-Type': 'multipart/form-data; boundary=' + boundary})
    with urllib.request.urlopen(req, timeout=60) as res: result = json.loads(res.read().decode('utf-8'))
    if result.get('name') != name or result.get('subfolder'): raise ValueError('ComfyUI 返回的图片路径无效')
    return {'success': True, 'name': name}

def _lora_weight(value):
    if type(value) not in (float, int, str):
        raise ValueError('LoRA 强度必须在 -2 到 2 之间')
    weight = float(value)
    if not -2 <= weight <= 2:
        raise ValueError('LoRA 强度必须在 -2 到 2 之间')
    return weight

def _prepare_mix(data):
    mix = data.get('mix')
    if mix is None or mix is False:
        return None
    if not isinstance(mix, dict):
        raise ValueError('混抽配置无效，请刷新页面')
    if type(mix.get('use_triggers', False)) is not bool:
        raise ValueError('混抽触发词设置无效')
    fixed, pool = mix.get('fixed', []), mix.get('pool', [])
    count, mode = mix.get('count', 0), mix.get('mode', 'manual')
    if not isinstance(fixed, list) or len(fixed) > 100 or not isinstance(pool, list):
        raise ValueError('混抽 LoRA 列表无效')
    catalog = {
        item['id']: item['mix_role'] for item in list_loras()
        if item['mix_model'] == data.get('model')
    }
    fixed_weights = {}
    for item in fixed:
        name = item.get('id') if isinstance(item, dict) else None
        if not isinstance(name, str) or catalog.get(name) != 'fixed':
            raise ValueError('功能 LoRA 必须来自当前基础模型的功能目录')
        fixed_weights[name] = _lora_weight(item.get('weight', 0.8))
    if any(not isinstance(name, str) or catalog.get(name) != 'pool' for name in pool):
        raise ValueError('随机候选必须来自当前基础模型的卡池目录')
    loras = data.get('loras', [])
    if not isinstance(loras, list) or len(loras) > 100 or any(
        not isinstance(item, dict) or not isinstance(item.get('id'), str) for item in loras
    ):
        raise ValueError('LoRA 列表无效')
    always_loaded = {item['id']: item for item in loras}
    always_loaded.update({name: {'id': name, 'weight': weight} for name, weight in fixed_weights.items()})
    pool = list(dict.fromkeys(pool))
    if always_loaded.keys() & set(pool):
        raise ValueError('卡池候选已固定加载，请取消该 LoRA 的随机勾选')
    if type(count) is not int or not 0 <= count <= len(pool) or (pool and count == 0) or len(always_loaded) + count > 100:
        raise ValueError('每张抽取数量超出可用范围')
    slots = mix.get('slots', [None] * count)
    if not isinstance(slots, list) or len(slots) != count or any(
        name is not None and (not isinstance(name, str) or name not in pool) for name in slots
    ):
        raise ValueError('固定位置的 LoRA 必须来自已选卡池')
    pinned = [name for name in slots if name is not None]
    if len(set(pinned)) != len(pinned):
        raise ValueError('同一 LoRA 不能固定到多个位置')
    if mode == 'auto':
        ranges = [(0.5, 1.0)] * count
    elif mode == 'manual':
        bounds = mix.get('ranges', [])
        if not isinstance(bounds, list) or len(bounds) != count:
            raise ValueError('请为每个抽取位置设置强度范围')
        ranges = []
        for pair in bounds:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('混抽强度范围无效')
            low, high = map(_lora_weight, pair)
            if low > high:
                raise ValueError('混抽最小强度不能大于最大强度')
            ranges.append((low, high))
    else:
        raise ValueError('混抽强度模式无效')
    return list(always_loaded.values()), pool, ranges, slots

def _mix_image(data, plan, *, draw=True):
    if plan is None:
        return data
    fixed, pool, ranges, slots = plan
    loras = list(fixed)
    if draw:
        pinned = set(slots) - {None}
        names = iter(_mix_random.sample([name for name in pool if name not in pinned], slots.count(None)))
        loras.extend({'id': name if name is not None else next(names), 'weight': _mix_random.uniform(*bounds)}
                     for name, bounds in zip(slots, ranges))
    else:
        loras.extend({'id': name, 'weight': bounds[0]} for name, bounds in zip(slots, ranges) if name is not None)
    result = dict(data, mix=None, loras=loras)
    if draw and data.get('mix', {}).get('use_triggers', False):
        mix_ids = {item['id'] for item in data['mix'].get('fixed', [])} | set(pool)
        triggers = [library_trigger(_resolve_lora_path(item['id'])) for item in loras if item['id'] in mix_ids]
        result['prompt'] = _merge_triggers(result.get('prompt', ''), triggers)
    return result

def _load_workflow(name):
    return json.loads((WORKFLOW_DIR / name).read_text(encoding='utf-8'))


def _controlnet_preprocessor_key(cn):
    key = cn.get('preprocessor')
    if key:
        if key not in CONTROLNET_PREPROCESSORS:
            raise ValueError('不支持的 ControlNet 预处理器')
        return key
    kind = cn.get('type', 'depth')
    fallback = {'depth': 'depth', 'canny': 'canny', 'lineart': 'lineart_realistic'}
    if kind not in fallback:
        raise ValueError('不支持的 ControlNet 控制类型')
    return fallback[kind]


def _sanitize_preprocessor_params(key, params):
    if not isinstance(params, dict) or not params:
        return {}
    clean = {}
    try:
        if key == 'canny':
            if 'low_threshold' in params:
                clean['low_threshold'] = max(0, min(255, int(params['low_threshold'])))
            if 'high_threshold' in params:
                clean['high_threshold'] = max(0, min(255, int(params['high_threshold'])))
        elif key == 'lineart_realistic':
            if 'coarse' in params and params['coarse'] in ('disable', 'enable'):
                clean['coarse'] = params['coarse']
        elif key == 'lineart_standard':
            if 'guassian_sigma' in params:
                clean['guassian_sigma'] = round(max(0.0, min(100.0, float(params['guassian_sigma']))), 2)
            if 'intensity_threshold' in params:
                clean['intensity_threshold'] = max(0, min(16, int(params['intensity_threshold'])))
        elif key == 'lineart_anyline':
            if 'merge_with_lineart' in params and params['merge_with_lineart'] in ('lineart_standard', 'lineart_realisitic'):
                clean['merge_with_lineart'] = params['merge_with_lineart']
            if 'lineart_lower_bound' in params:
                clean['lineart_lower_bound'] = round(max(0.0, min(1.0, float(params['lineart_lower_bound']))), 2)
            if 'lineart_upper_bound' in params:
                clean['lineart_upper_bound'] = round(max(0.0, min(1.0, float(params['lineart_upper_bound']))), 2)
            if 'object_min_size' in params:
                clean['object_min_size'] = max(1, min(16384, int(params['object_min_size'])))
            if 'object_connectivity' in params:
                clean['object_connectivity'] = max(1, min(16, int(params['object_connectivity'])))
    except (ValueError, TypeError) as exc:
        raise ValueError('预处理器参数格式无效') from exc
    return clean


def _build_preprocessor_node(key, image_ref, resolution, params=None):
    spec = CONTROLNET_PREPROCESSORS[key]
    merged = {**spec['defaults'], **_sanitize_preprocessor_params(key, params)}
    return {
        'class_type': spec['class_type'],
        'inputs': {'image': image_ref, **merged, 'resolution': resolution},
    }


def _controlnet_models():
    info = request('/object_info/ControlNetLoader', timeout=15)
    try:
        spec = info['ControlNetLoader']['input']['required']['control_net_name']
        return spec[0] if isinstance(spec[0], list) else spec[1].get('options', []) if len(spec) > 1 else []
    except (KeyError, TypeError, IndexError):
        return []


def controlnet_options():
    nodes = request('/object_info', timeout=20)
    loader = nodes.get('ControlNetLoader', {}).get('input', {}).get('required', {}).get('control_net_name', [])
    models = loader[0] if loader and isinstance(loader[0], list) else loader[1].get('options', []) if len(loader) > 1 else []
    preprocessors = {
        key: {
            'type': spec['type'],
            'label': spec['label'],
            'class_type': spec['class_type'],
            'available': spec['class_type'] in nodes,
        }
        for key, spec in CONTROLNET_PREPROCESSORS.items()
    }
    return {'success': True, 'models': models, 'preprocessors': preprocessors}


def _comfy_error_detail(report):
    for kind, payload in report.get('status', {}).get('messages', []):
        if kind != 'execution_error' or not isinstance(payload, dict):
            continue
        node = str(payload.get('node_type') or '').strip()
        msg = str(payload.get('exception_message') or '').strip().splitlines()
        summary = (msg[0].strip() if msg else '')[:200]
        if node and summary:
            return f'{node}: {summary}'
        if summary or node:
            return summary or node
    return ''


def controlnet_preprocess(data):
    if not isinstance(data, dict):
        raise ValueError('预处理参数无效')
    image_name = data.get('image', '')
    if not isinstance(image_name, str) or not re.fullmatch(r'huazao_edit_[0-9a-f]{32}\.(?:png|jpg|webp)', image_name):
        raise ValueError('请先上传 ControlNet 参考图')
    key = _controlnet_preprocessor_key(data)
    resolution = int(data.get('resolution', 1024))
    resolution = max(256, min(2048, (resolution // 8) * 8 or 512))
    graph = _load_workflow('controlnet_preprocess.json')
    graph['load']['inputs']['image'] = image_name
    graph['preprocess'] = _build_preprocessor_node(key, ['load', 0], resolution, data.get('params'))
    with gpu_access():
        if training_active():
            raise RuntimeError('本应用正在训练 LoRA，请等训练结束后再进行预处理')
        ensure_comfy_running()
        prompt_id = submit_graph(graph)['prompt_id']
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        report = history(prompt_id)
        if report['state'] == 'complete':
            images = report.get('images') or []
            if not images:
                raise RuntimeError('预处理完成但没有返回图片')
            return {'success': True, 'image': images[-1], 'preprocessor': key, 'prompt_id': prompt_id}
        if report['state'] == 'error':
            detail = _comfy_error_detail(report)
            if detail:
                raise RuntimeError(f'ComfyUI 预处理失败（{detail}），请检查预处理器节点或权重是否完整')
            raise RuntimeError('ComfyUI 预处理失败，请检查预处理器节点或权重是否完整')
        if report['state'] == 'cancelled':
            raise RuntimeError('预处理已取消')
        time.sleep(0.4)
    raise RuntimeError('预处理超时，请检查 ComfyUI 日志')


def _apply_controlnet(graph, cn, kind, width, height):
    if not cn:
        return
    if cn is True or not isinstance(cn, dict):
        raise ValueError('请先上传 ControlNet 参考图并选择模型')
    if not cn.get('enabled', True):
        return
    if kind != 'flux':
        raise ValueError('ControlNet 目前仅支持 FLUX.1 Dev 文生图')
    image_name = cn.get('image', '')
    if not isinstance(image_name, str) or not re.fullmatch(r'huazao_edit_[0-9a-f]{32}\.(?:png|jpg|webp)', image_name):
        raise ValueError('请先上传 ControlNet 参考图')
    model_name = str(cn.get('model', '')).strip()
    available_models = _controlnet_models()
    if not available_models:
        raise ValueError('当前 ComfyUI 未检测到 ControlNet 模型，请将模型放入 ComfyUI/models/controlnet 目录')
    if not model_name or model_name not in available_models:
        raise ValueError('请选择有效的 ControlNet 模型')
    weight = float(cn.get('weight', 0.8))
    start = float(cn.get('start', 0.0))
    end = float(cn.get('end', 1.0))
    if not (0 <= weight <= 2 and 0 <= start <= 1 and 0 <= end <= 1 and start <= end):
        raise ValueError('ControlNet 强度或起止比例超出范围')
    graph['cn_image'] = {'class_type': 'LoadImage', 'inputs': {'image': image_name}}
    if cn.get('skip_preprocess'):
        cond_image = ['cn_image', 0]
    else:
        key = _controlnet_preprocessor_key(cn)
        raw_res = cn.get('resolution')
        base_res = int(raw_res) if raw_res is not None else min(width, height)
        resolution = max(256, min(2048, (base_res // 8) * 8 or 512))
        graph['cn_preprocess'] = _build_preprocessor_node(key, ['cn_image', 0], resolution, cn.get('params'))
        cond_image = ['cn_preprocess', 0]
    graph['cn_loader'] = {'class_type': 'ControlNetLoader', 'inputs': {'control_net_name': model_name}}
    graph['cn_apply'] = {
        'class_type': 'ControlNetApplyAdvanced',
        'inputs': {
            'positive': ['positive', 0],
            'negative': ['negative', 0],
            'control_net': ['cn_loader', 0],
            'image': cond_image,
            'strength': weight,
            'start_percent': start,
            'end_percent': end,
            'vae': ['vae', 0],
        },
    }
    graph['sample']['inputs']['positive'] = ['cn_apply', 0]
    graph['sample']['inputs']['negative'] = ['cn_apply', 1]


def build_graph(data):
    kind = data.get('model')
    if kind not in ('flux','zimage','flux2_edit','qwen_edit'): raise ValueError('请选择支持的大模型')
    img2img = data.get('mode') == 'img2img'
    if img2img and data.get('controlnet'): raise ValueError('ControlNet 仅支持文生图模式')
    if img2img:
        if kind in ('flux2_edit', 'qwen_edit'):
            raise ValueError('图生图请选择 FLUX.1 Dev 或 Z-Image Base')
        image_name = data.get('source_image')
        if not isinstance(image_name, str) or not re.fullmatch(r'huazao_edit_[0-9a-f]{32}\.(?:png|jpg|webp)', image_name):
            raise ValueError('请先上传图生图原图')
        denoise = data.get('denoise', 0.55)
        if type(denoise) not in (int, float) or not 0 <= denoise <= 1:
            raise ValueError('重绘强度必须在 0 到 1 之间')
    data = _mix_image(data, _prepare_mix(data))
    prompt = str(data.get('prompt','')).strip()
    if not prompt: raise ValueError('请输入提示词')
    width,height=int(data.get('width',1024)),int(data.get('height',1024))
    if not (64<=width<=8000 and 64<=height<=8000): raise ValueError('宽高必须为 64 到 8000')
    steps=int(data.get('steps',30)); cfg=float(data.get('cfg',1));count=int(data.get('count',1));seed=int(data.get('seed',-1))
    if not 1<=steps<=100 or not 1<=count<=5000 or not 0<=cfg<=20: raise ValueError('生图参数超出范围')
    if seed == -1: seed=secrets.randbelow(2**63)
    if not 0<=seed<2**64: raise ValueError('种子无效')
    sampler=str(data.get('sampler','euler')); scheduler=str(data.get('scheduler','normal'))
    available=sampler_options()
    if sampler not in available['samplers'] or scheduler not in available['schedulers']: raise ValueError('采样器或调度器不在当前 ComfyUI KSampler 列表中')
    if kind == 'qwen_edit':
        image_name = str(data.get('edit_image', ''))
        if not re.fullmatch(r'huazao_edit_[0-9a-f]{32}\.(?:png|jpg|webp)', image_name): raise ValueError('????????')
        graph = _load_workflow('qwen_edit.json')
        graph['load']['inputs']['image'] = image_name
        for node in ('canvas', 'final_size'):
            graph[node]['inputs'].update(width=width, height=height)
        graph['condition']['inputs']['prompt'] = prompt
        graph['sample']['inputs'].update(seed=seed, steps=steps, cfg=cfg, sampler_name=sampler, scheduler=scheduler)
    elif kind == 'flux2_edit':
        image_name = str(data.get('edit_image', ''))
        if not re.fullmatch(r'huazao_edit_[0-9a-f]{32}\.(?:png|jpg|webp)', image_name): raise ValueError('????????')
        graph = _load_workflow('flux2_edit.json')
        graph['positive']['inputs']['text'] = prompt
        graph['reference']['inputs']['image'] = image_name
        for node in ('ref_scale', 'output_size'):
            graph[node]['inputs'].update(width=width, height=height)
        graph['latent']['inputs'].update(width=(width+15)//16*16, height=(height+15)//16*16)
        graph['noise']['inputs']['noise_seed'] = seed
        graph['guider']['inputs']['cfg'] = cfg
        graph['sampler_select']['inputs']['sampler_name'] = sampler
        graph['sigmas']['inputs'].update(scheduler=scheduler, steps=steps)
    else:
        template = f"{kind}_{'img2img' if img2img else 'txt2img'}.json"
        graph = _load_workflow(template)
        graph['positive']['inputs']['text'] = prompt
        graph['sample']['inputs'].update(seed=seed, steps=steps, cfg=cfg, sampler_name=sampler, scheduler=scheduler)
        if img2img:
            graph['source']['inputs']['image'] = image_name
            graph['source_size']['inputs'].update(width=(width + 7) // 8 * 8, height=(height + 7) // 8 * 8)
            graph['sample']['inputs']['denoise'] = denoise
        else:
            graph['latent']['inputs'].update(width=(width + 7) // 8 * 8, height=(height + 7) // 8 * 8)
        if width % 8 or height % 8:
            graph['final_size'] = {'class_type': 'ImageScale', 'inputs': {
                'image': graph['save']['inputs']['images'], 'width': width, 'height': height,
                'upscale_method': 'lanczos', 'crop': 'disabled'}}
            graph['save']['inputs']['images'] = ['final_size', 0]
    prev='turbo' if kind == 'qwen_edit' else 'model'
    if kind not in ('flux2_edit', 'qwen_edit') and data.get('accelerate'):
        info = request('/object_info/LoraLoaderModelOnly')['LoraLoaderModelOnly']['input']['required']['lora_name'][0]
        marker = 'flux dev极速模型4步出图lora' if kind == 'flux' else 'z-image-fun-lora-distill-8-steps'
        speed = next((name for name in info if marker in name.lower()), None)
        if not speed: raise ValueError('当前 ComfyUI 未找到对应的加速 LoRA')
        cls = 'NunchakuFluxLoraLoader' if kind == 'flux' else 'LoraLoaderModelOnly'
        inputs = {'model':[prev,0], 'lora_name':speed}
        inputs['lora_strength' if kind == 'flux' else 'strength_model'] = 1.0
        graph['acceleration'] = {'class_type':cls, 'inputs':inputs}
        prev = 'acceleration'
    loras=data.get('loras',[])
    if not isinstance(loras,list) or len(loras)>100: raise ValueError('LoRA 列表无效')
    valid={x['id'] for x in list_loras()}
    for i,lora in enumerate(loras):
        name=lora.get('id','');strength=float(lora.get('weight',0.8))
        if kind not in ('flux2_edit', 'qwen_edit') and data.get('accelerate') and name.lower() == speed.lower(): continue
        if name not in valid or not -2<=strength<=2: raise ValueError('LoRA 文件或强度无效')
        node='lora'+str(i)
        if kind=='flux': graph[node]={'class_type':'NunchakuFluxLoraLoader','inputs':{'model':[prev,0],'lora_name':name,'lora_strength':strength}}
        else: graph[node]={'class_type':'LoraLoaderModelOnly','inputs':{'model':[prev,0],'lora_name':name,'strength_model':strength}}
        prev=node
    if kind == 'flux2_edit':
        graph['guider']['inputs']['model'] = [prev,0]
        graph['sigmas']['inputs']['model'] = [prev,0]
    elif kind == 'qwen_edit': graph['cache']['inputs']['model']=[prev,0]
    else:
        graph['sample']['inputs']['model']=[prev,0]
        _apply_controlnet(graph, data.get('controlnet'), kind, width, height)
    return graph,count,seed

_node_lock = threading.Lock()
_socket_lock = threading.Lock()
_node_jobs = OrderedDict()
_node_socket = None
_node_client = 'huazao-' + secrets.token_hex(16)


def _websocket_client():
    try:
        import websocket
        return websocket
    except ImportError:
        executable = machine_paths.comfy_python(COMFY_ROOT) if COMFY_ROOT else None
        if executable is None:
            raise
        package = executable.parent
        if package.name.casefold() == 'scripts':
            package = package.parent
        init = package / 'Lib' / 'site-packages' / 'websocket' / '__init__.py'
        if not init.is_file():
            raise
        name = '_huazao_websocket'
        if name not in sys.modules:
            spec = spec_from_file_location(name, init)
            module = module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name, None)
                raise
        return sys.modules[name]


def _apply_node_event(event):
    kind, data = event.get('type'), event.get('data', {})
    with _node_lock:
        job = _node_jobs.get(data.get('prompt_id'))
        if job is None:
            return
        if kind == 'executing':
            node = data.get('display_node') or data.get('node')
            job['node'], job['progress'] = node, ''
            details = job['graph'].get(str(node), {})
            job['label'] = (details.get('_meta', {}).get('title') or details.get('class_type') or str(node)) if node is not None else ''
        elif kind == 'progress' and job.get('node') is not None:
            value, maximum = data.get('value'), data.get('max')
            if isinstance(value, (int, float)) and isinstance(maximum, (int, float)) and maximum > 0:
                job['progress'] = f' {value:g}/{maximum:g}'
        elif kind in ('execution_success', 'execution_interrupted', 'execution_error'):
            job.update(node=None, label='', progress='')


def _read_nodes(ws):
    global _node_socket
    try:
        while True:
            frame = ws.recv()
            if frame == '':
                break
            if isinstance(frame, str):
                _apply_node_event(json.loads(frame))
    except Exception:
        pass
    finally:
        with _socket_lock, _node_lock:
            if _node_socket is ws:
                _node_socket = None
                for job in _node_jobs.values():
                    job.update(node=None, label='', progress='')
        ws.close()


def submit_graph(graph):
    global _node_socket
    prompt_id = str(uuid.uuid4())
    with _socket_lock:
        if _node_socket is None:
            try:
                url = COMFY_URL.replace('http://', 'ws://', 1) + '/ws?clientId=' + _node_client
                ws = _websocket_client().create_connection(url, timeout=2, suppress_origin=True,
                                                           http_no_proxy=['127.0.0.1'])
                ws.settimeout(None)
                _node_socket = ws
                threading.Thread(target=_read_nodes, args=(ws,), name='comfy-node-monitor', daemon=True).start()
            except Exception:
                pass  # History and queue status remain available without live events.
    with _node_lock:
        _node_jobs[prompt_id] = {'graph': graph}
        if len(_node_jobs) > 16:
            _node_jobs.popitem(last=False)
    result = request('/prompt', {'prompt': graph, 'client_id': _node_client, 'prompt_id': prompt_id}, timeout=20)
    return result


def node_phase(prompt_id):
    with _node_lock:
        job = _node_jobs.get(prompt_id, {})
        return '执行节点 · ' + job['label'] + job.get('progress', '') if job.get('label') else ''


def stop_comfy_prompt(prompt_id):
    if not prompt_id:
        raise ValueError('任务编号无效')
    # Delete only this queued job. If it moved to running, the targeted interrupt handles it.
    request('/queue', {'delete': [prompt_id]})
    request('/interrupt', {'prompt_id': prompt_id})


def prompt_queue_state(prompt_id):
    queue = request('/queue')
    for key, state in [('queue_running', 'running'), ('queue_pending', 'queued')]:
        if any(item[1] == prompt_id for item in queue.get(key, [])):
            return state
    return None


def submit(data):
    with gpu_access():
        return _submit(data)


def _submit(data):
    graph,count,seed=build_graph(data)
    if count != 1: raise ValueError('多张生成队列尚未接入，请先选择 1 张')
    ensure_comfy_running()
    result=submit_graph(graph)
    return {'success':True,'prompt_id':result['prompt_id'],'seed':str(seed)}

def history(prompt_id):
    if not prompt_id or len(prompt_id)>100: raise ValueError('任务编号无效')
    d=request('/history/'+urllib.parse.quote(prompt_id,safe=''), timeout=60)
    record=d.get(prompt_id)
    if not record: return {'success':True,'state':'running'}
    status=record.get('status',{})
    if any(kind == 'execution_interrupted' for kind, _ in status.get('messages', [])):
        return {'success': True, 'state': 'cancelled'}
    images=[]
    for node in record.get('outputs',{}).values():
        for image in node.get('images',[]):
            images.append(COMFY_URL+'/view?'+urllib.parse.urlencode({k:image[k] for k in ('filename','subfolder','type') if k in image}))
    return {'success':True,'state':'error' if status.get('status_str')=='error' else 'complete','images':images,'status':status}


def gallery():
    try:
        records = request('/history', timeout=8)
    except (OSError, RuntimeError, ValueError):
        records = {}
    results = []
    for prompt_id, record in reversed(list(records.items())):
        info = record.get('prompt', [])
        graph = info[2] if len(info) > 2 and isinstance(info[2], dict) else {}
        if graph.get('save', {}).get('inputs', {}).get('filename_prefix') != '画造/生成':
            continue
        parameters = graph.get('sample', {}).get('inputs', {})
        editing = 'positive_ref' in graph
        qwen_edit = graph.get('condition', {}).get('class_type') == 'TextEncodeQwenImage21'
        if editing:
            parameters = dict(parameters, **{'seed':graph.get('noise',{}).get('inputs',{}).get('noise_seed',-1),'steps':graph.get('sigmas',{}).get('inputs',{}).get('steps',12),'cfg':graph.get('guider',{}).get('inputs',{}).get('cfg',1),'sampler_name':graph.get('sampler_select',{}).get('inputs',{}).get('sampler_name','euler'),'scheduler':graph.get('sigmas',{}).get('inputs',{}).get('scheduler','normal')})
        dimensions = graph.get('source_size', graph.get('latent', {})).get('inputs', {})
        loras = []
        for node in graph.values():
            inputs = node.get('inputs', {})
            if node.get('class_type') in ('NunchakuFluxLoraLoader', 'LoraLoaderModelOnly') and node is not graph.get('consistency') and node is not graph.get('turbo'):
                loras.append({'id': inputs.get('lora_name',''), 'weight': inputs.get('lora_strength',inputs.get('strength_model',0.8))})
        for node in record.get('outputs', {}).values():
            for image in node.get('images', []):
                if COMFY_ROOT and image.get('type', 'output') == 'output':
                    root = (COMFY_ROOT / 'output').resolve()
                    candidate = (root / image.get('subfolder', '') / image.get('filename', '')).resolve()
                    if not candidate.is_relative_to(root) or not candidate.is_file():
                        continue
                url = COMFY_URL+'/view?'+urllib.parse.urlencode({k:image[k] for k in ('filename','subfolder','type') if k in image})
                output_size = graph.get('final_size' if qwen_edit else 'output_size', {}).get('inputs', {})
                results.append({'id':prompt_id,'url':url,'name':image.get('filename','生成图片'),'prompt':graph.get('condition',{}).get('inputs',{}).get('prompt','') if qwen_edit else graph.get('positive',{}).get('inputs',{}).get('text',''),'model':'qwen_edit' if qwen_edit else 'flux2_edit' if editing else 'flux' if graph.get('model',{}).get('class_type')=='NunchakuFluxDiTLoader' else 'zimage','width':output_size.get('width',dimensions.get('width',1024)),'height':output_size.get('height',dimensions.get('height',1024)),'sampler':parameters.get('sampler_name','euler'),'scheduler':parameters.get('scheduler','normal'),'steps':parameters.get('steps',30),'cfg':parameters.get('cfg',1),'seed':str(parameters.get('seed',-1)),'loras':loras,'has_parameters':True})
    if COMFY_ROOT:
        root = (COMFY_ROOT / 'output').resolve()
        known = set()
        for item in results:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(item['url']).query)
            known.add((root / query.get('subfolder', [''])[0] / query.get('filename', [''])[0]).resolve())
        if root.is_dir():
            for path in root.rglob('*'):
                if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file() or resolved in known:
                    continue
                subfolder = path.parent.relative_to(root).as_posix()
                url = COMFY_URL + '/view?' + urllib.parse.urlencode({'filename': path.name, 'subfolder': '' if subfolder == '.' else subfolder, 'type': 'output'})
                results.append({'id': '', 'url': url, 'name': path.name, 'prompt': '', 'model': '', 'width': '', 'height': '', 'sampler': '', 'scheduler': '', 'steps': '', 'cfg': '', 'seed': '', 'loras': [], 'has_parameters': False})
    return {'success':True,'images':results}


def delete_gallery_image(url):
    if not COMFY_ROOT:
        raise ValueError('未配置 ComfyUI')
    item = next((image for image in gallery()['images'] if image['url'] == url), None)
    if not item:
        raise ValueError('图片不在当前图库中')
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    if query.get('type', ['output'])[0] != 'output':
        raise ValueError('只能删除输出图片')
    root = (COMFY_ROOT / 'output').resolve()
    target = (root / query.get('subfolder', [''])[0] / query.get('filename', [''])[0]).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError('图片文件不存在')
    target.unlink()
    return {'success': True}

# In-memory batch coordinator; submits one ComfyUI job at a time.
_batch_lock = threading.Lock()
_batches = {}
_active_batch = None

def _merge_triggers(base, triggers):
    prefix = dict.fromkeys(tag.strip() for item in triggers for tag in re.split(r'[,，\n]', item) if tag.strip())
    base = base.strip()
    if not prefix:
        return base
    # Move already typed standalone tags to the front without duplicating them.
    parts = re.split(r'([,，\n])', base)
    body = ''
    for i in range(0, len(parts), 2):
        if parts[i].strip() not in prefix and parts[i].strip():
            body += (parts[i - 1] if body else '') + parts[i]
    return ', '.join([*prefix, *([body.strip()] if body.strip() else [])])

def _batch_optimization(data, mix_plan):
    if data.get('manual_prompt') is not None:
        return None, 'manual'
    enabled = bool(data.get('optimization'))
    mode = data.get('optimization_mode', 'once')
    rewrite = data['mix'].get('prompt') if mix_plan is not None else None
    if rewrite is not None:
        if not isinstance(rewrite, dict) or rewrite.get('mode') not in ('off', 'once', 'per_image'):
            raise ValueError('混抽提示词模式无效')
        level = rewrite.get('variation')
        if type(level) is not int or not 1 <= level <= len(_rewrite_levels):
            raise ValueError('请选择 1 到 5 档提示词发散程度')
        mode = rewrite['mode']
        if mode == 'off':
            return None, mode
        enabled = True
    else:
        if mode not in ('once', 'per_image'):
            raise ValueError('提示词优化模式无效')
        level = data.get('optimization_variation')
    return (_rewrite_settings(settings_for_model(glm_config.internal(), data.get('model')), level) if enabled else None), mode

def batch_start(data):
    global _active_batch
    count = int(data.get('count', 1))
    if not 1 <= count <= 5000: raise ValueError('图片数量必须在 1 到 5000 之间')
    mix_plan = _prepare_mix(data)
    glm_settings, mode = _batch_optimization(data, mix_plan)
    raw = str(data.get('raw_prompt', '')).strip()
    triggers = data.get('triggers', [])
    if not isinstance(triggers, list) or len(triggers) > 100 or any(not isinstance(t, str) or len(t) > 1000 for t in triggers): raise ValueError('触发词无效')
    if len(raw) > 20000: raise ValueError('提示词过长')
    if not raw and not any(t.strip() for t in triggers): raise ValueError('请输入提示词或填写 LoRA 触发词')
    manual = data.get('manual_prompt') if mode == 'manual' else None
    if mode == 'manual' and (not isinstance(manual, str) or not manual.strip() or len(manual) > 20000):
        raise ValueError('最终提示词不能为空，也不能超过 20000 字')
    initial_prompt = manual.strip() if manual is not None else _merge_triggers(raw, triggers)
    validation = dict(data, count=1, prompt=initial_prompt, optimization=False)
    build_graph(_mix_image(validation, mix_plan, draw=False))
    use_local = bool(raw and glm_settings and glm_settings.get('provider') == 'local')
    with gpu_access(), _batch_lock:
        if _active_batch and _batches.get(_active_batch, {}).get('state') == 'running':
            raise RuntimeError('已有生图任务正在运行，请先等待或停止当前任务')
        job_id = secrets.token_hex(16)
        _batches[job_id] = {'state':'running','total':count,'completed':0,'phase':'准备中','cancel_requested':False,'stop_after_current':False,'started':0,'prompt_id':None,'last_image':'','last_optimized':'','error':'', 'optimizing_local':use_local}
        _active_batch = job_id

    def cancelled():
        with _batch_lock:
            return _batches[job_id]['cancel_requested']

    def worker():
        global _active_batch
        try:
            ensure_comfy_running()
            shared_optimized = None
            local_results = []
            if use_local:
                total_prompts = count if mode == 'per_image' else 1
                with gpu_access():
                    _prepare_local_gpu(cancelled)
                    with _batch_lock:
                        _batches[job_id]['phase'] = '正在加载本地 Bonsai'
                    with local_prompt.session(cancelled) as base:
                        try:
                            for index in range(total_prompts):
                                with _batch_lock:
                                    if index and _batches[job_id]['stop_after_current']:
                                        break
                                    _batches[job_id]['phase'] = f'正在优化提示词 {index + 1}/{total_prompts}'
                                result = local_prompt.optimize(base, raw, glm_settings, cancelled)
                                local_results.append(result['text'])
                        finally:
                            with _batch_lock:
                                _batches[job_id]['phase'] = '正在释放本地模型显存'
                    with _batch_lock:
                        _batches[job_id]['optimizing_local'] = False
            for index in range(count):
                with _batch_lock:
                    if _batches[job_id]['cancel_requested'] or (index and _batches[job_id]['stop_after_current']):
                        _batches[job_id].update(state='cancelled',phase='已停止')
                        return
                    _batches[job_id]['started'] = index + 1
                    _batches[job_id]['phase'] = '正在优化提示词' if not use_local and glm_settings is not None and raw else '正在提交生图'
                effective = raw
                if use_local:
                    effective = local_results[index if mode == 'per_image' else 0]
                elif glm_settings is not None and raw:
                    if mode == 'per_image' or shared_optimized is None:
                        effective = glm_request(raw, settings=glm_settings)['text'].strip()
                        if mode == 'once': shared_optimized = effective
                    else: effective = shared_optimized
                with _batch_lock:
                    if _batches[job_id]['cancel_requested']:
                        _batches[job_id].update(state='cancelled',phase='已停止')
                        return
                    if glm_settings is not None and raw:
                        _batches[job_id]['last_optimized'] = effective
                    _batches[job_id]['phase'] = '正在提交生图'
                item = dict(data, count=1, prompt=initial_prompt if manual is not None else _merge_triggers(effective, triggers), optimization=False)
                result = submit(_mix_image(item, mix_plan))
                prompt_id = result['prompt_id']
                with _batch_lock:
                    _batches[job_id].update(phase='等待 ComfyUI 执行', prompt_id=prompt_id)
                stop_sent = False
                while True:
                    report = history(prompt_id)
                    if report['state'] == 'running' and cancelled():
                        if not stop_sent:
                            stop_comfy_prompt(prompt_id)
                            stop_sent = True
                        if not prompt_queue_state(prompt_id):
                            report = history(prompt_id)
                            if report['state'] == 'running':
                                raise CancelledError()
                    if report['state'] == 'cancelled': raise CancelledError()
                    if report['state'] == 'error': raise RuntimeError('ComfyUI 生图失败，请查看 ComfyUI 日志')
                    if report['state'] == 'complete':
                        if not report.get('images'): raise RuntimeError('任务完成但没有返回图片')
                        with _batch_lock:
                            _batches[job_id]['completed'] = index + 1
                            _batches[job_id]['last_image'] = report['images'][-1]
                            _batches[job_id]['prompt_id'] = None
                        break
                    phase = '等待排队' if prompt_queue_state(prompt_id) == 'queued' else 'ComfyUI 正在执行'
                    with _batch_lock:
                        _batches[job_id]['phase'] = phase
                    time.sleep(.5)
            with _batch_lock: _batches[job_id].update(state='complete',phase='已完成',prompt_id=None)
        except CancelledError:
            with _batch_lock: _batches[job_id].update(state='cancelled', phase='已停止', prompt_id=None)
        except Exception as exc:
            with _batch_lock: _batches[job_id].update(state='error',phase='任务失败',error=str(exc)[:1000])
        finally:
            with _batch_lock:
                if _active_batch == job_id: _active_batch = None
    threading.Thread(target=worker,name='generation-batch',daemon=True).start()
    return {'success':True,'job_id':job_id}

def batch_status(job_id):
    with _batch_lock:
        job = _batches.get(job_id)
        if not job: raise ValueError('任务不存在或应用已重启')
        snapshot = dict(job)
    if snapshot['state'] == 'running':
        if snapshot['cancel_requested']:
            snapshot['phase'] = '正在停止当前任务…'
        elif snapshot['prompt_id']:
            snapshot['phase'] = node_phase(snapshot['prompt_id']) or snapshot['phase']
    return {'success': True, **snapshot}

def batch_cancel(job_id, mode='current'):
    if mode not in ('current', 'remaining'):
        raise ValueError('停止模式无效')
    with _batch_lock:
        job = _batches.get(job_id)
        if not job: raise ValueError('任务不存在或应用已重启')
        if job['state'] != 'running':
            return {'success': True, 'message': '任务已结束'}
        if mode == 'remaining' and not job['cancel_requested']:
            if job['total'] <= max(1, job['started']):
                return {'success': True, 'message': '没有后续任务'}
            job['stop_after_current'] = True
            return {'success': True, 'message': '正在处理的图片会继续，后续图片已取消'}
        job['cancel_requested'] = True
        return {'success': True, 'message': '正在停止当前任务…'}
