"""Machine-specific ComfyUI and FLUX.1 training paths."""
import argparse
import json
import os
import shutil
from collections import deque
from functools import lru_cache
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / 'runtime' / 'machine_paths.json'
COMFY_SEARCH_DRIVES = 'DEFC'


@lru_cache(maxsize=1)
def settings():
    return json.loads(SETTINGS.read_text(encoding='utf-8')) if SETTINGS.is_file() else {}


def local_path(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('请填写完整的本机目录路径')
    path = Path(os.path.expandvars(value.strip().strip('"'))).expanduser()
    if not path.is_absolute():
        raise ValueError('请填写完整的本机目录路径')
    return path.resolve()


def is_comfy_root(folder):
    return (folder / 'comfy').is_dir() and all(
        (folder / name).is_file() for name in ('main.py', 'server.py', 'folder_paths.py'))


def comfy_root(value):
    folder = local_path(value)
    for candidate in (folder, folder / 'ComfyUI'):
        if is_comfy_root(candidate):
            return candidate.resolve()
    raise ValueError('未找到完整的 ComfyUI，请填写整合包目录或 main.py 所在目录')


def comfy_search_paths():
    for drive in COMFY_SEARCH_DRIVES:
        base = Path(f'{drive}:/')
        yield base / 'AI' / 'ComfyUI_windows_offline' / 'ComfyUI'
        yield base / 'ComfyUI_windows_offline' / 'ComfyUI'


def comfy_discovery_locations():
    yield ROOT.parent, 3
    for folder in ('Desktop', 'Documents', 'Downloads'):
        yield Path.home() / folder, 3
    if os.name == 'nt':
        import ctypes
        kernel32 = ctypes.windll.kernel32
        drives = kernel32.GetLogicalDrives()
        for drive in dict.fromkeys(COMFY_SEARCH_DRIVES + 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
            base = f'{drive}:\\'
            if drives & (1 << (ord(drive) - ord('A'))) and kernel32.GetDriveTypeW(ctypes.c_wchar_p(base)) == 3:
                yield Path(base), 3


def configured_comfy_root():
    configured = settings().get('comfy_root')
    if configured:
        try:
            return comfy_root(configured)
        except (OSError, ValueError):
            pass
    return None


def discover_comfy_roots():
    pending = deque(comfy_discovery_locations())
    found, visited = {}, {}
    skip = {'windows', 'programdata', 'appdata', 'system volume information', 'models',
            'custom_nodes', 'node_modules', 'ai-toolkit', 'runtime', 'cache', 'venv', 'site-packages'}
    limit = 5000
    while pending and limit:
        candidate, depth = pending.popleft()
        try:
            candidate = candidate.resolve()
            if visited.get(candidate, -1) >= depth:
                continue
            visited[candidate] = depth
            limit -= 1
            if is_comfy_root(candidate):
                found[candidate] = None
                continue
            if depth and candidate.is_dir():
                with os.scandir(candidate) as entries:
                    for entry in entries:
                        if entry.name.startswith(('.', '$')) or entry.name.casefold() in skip:
                            continue
                        if entry.is_dir(follow_symlinks=False) and not (
                            os.name == 'nt' and entry.stat(follow_symlinks=False).st_file_attributes & 0x400
                        ):
                            pending.append((Path(entry.path), depth - 1))
        except OSError:
            continue
    return sorted(found, key=lambda path: str(path).casefold())


def resolve_comfy_root(interactive=False):
    saved = configured_comfy_root()
    if saved:
        return saved
    roots = discover_comfy_roots()
    if len(roots) <= 1:
        return roots[0] if roots else None
    if not interactive:
        return None
    print('找到多个 ComfyUI 安装：')
    for index, root in enumerate(roots, 1):
        print(f'  {index}. {root}')
    while True:
        try:
            choice = input('请输入编号，或按回车跳过并在画造设置中填写：').strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not choice:
            return None
        if choice in {str(index) for index in range(1, len(roots) + 1)}:
            return roots[int(choice) - 1]
        print('请输入列表中的编号。')


@lru_cache(maxsize=1)
def startup_comfy_root():
    return configured_comfy_root()


def comfy_python(folder):
    candidates = (
        folder.parent / 'python_embeded' / 'python.exe',
        folder.parent / 'python_embedded' / 'python.exe',
        folder / '.venv' / 'Scripts' / 'python.exe',
        folder / 'venv' / 'Scripts' / 'python.exe',
        folder.parent / '.venv' / 'Scripts' / 'python.exe',
        folder.parent / 'venv' / 'Scripts' / 'python.exe',
    )
    system = shutil.which('python')
    return next((path for path in candidates if path.is_file()),
                Path(system) if system and 'windowsapps' not in system.casefold() else None)


def save_comfy_root(root):
    config = {**settings(), 'comfy_root': str(root)}
    if config == settings():
        return
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS.with_suffix('.tmp')
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(SETTINGS)
    settings.cache_clear()
    startup_comfy_root.cache_clear()


def flux_candidates(folder):
    models = folder / 'models'
    diffusers = models / 'diffusers'
    yield diffusers / 'FLUX.1-dev'
    yield models / 'FLUX.1-dev'
    yield models / 'checkpoints' / 'FLUX.1-dev'
    yield from sorted((diffusers / 'models--black-forest-labs--FLUX.1-dev' / 'snapshots').glob('*'))
    for subfolder in ('diffusion_models', 'checkpoints', 'unet'):
        for path in sorted((models / subfolder).glob('*.safetensors')):
            name = path.stem.lower().replace('.', '').replace('-', '').replace('_', '')
            if 'flux1dev' in name:
                yield path


def find_flux(folder, configured=''):
    from model_profiles import validate_model

    if configured:
        try:
            path = local_path(configured)
            if not validate_model('flux', path):
                return path
        except (OSError, ValueError):
            pass
    candidates = flux_candidates(folder) if folder else ()
    return next((p for p in candidates if not validate_model('flux', p)), None)


def workbench_running():
    opener = build_opener(ProxyHandler({}))
    for port in (9099, 9101):
        try:
            with opener.open(f'http://127.0.0.1:{port}/api/prompt/capabilities', timeout=1) as response:
                if json.load(response).get('mix_prompt_controls'):
                    return True
        except (URLError, OSError, ValueError, AttributeError):
            pass
    return False


def configure(comfy=None, flux=None, check=False):
    from model_profiles import validate_model

    previous = settings()
    if comfy is None:
        existing = str(resolve_comfy_root() or '')
        suggestion = f'（回车沿用 {existing}）' if existing else ''
        comfy = input(f'ComfyUI 包目录或 ComfyUI 目录{suggestion}\n> ').strip() or existing
    root = comfy_root(comfy)
    found = find_flux(root, previous.get('flux_model', ''))
    if flux is None and not check:
        if found:
            flux = input(f'已找到 FLUX.1-dev 训练目录，回车使用，也可输入其他目录\n{found}\n> ').strip() or str(found)
        else:
            flux = input('未找到完整的 FLUX.1-dev 训练目录。请输入目录，或回车先跳过。\n> ').strip()
    model = local_path(flux) if flux else found
    if model:
        errors = validate_model('flux', model)
        if errors:
            raise ValueError('FLUX.1-dev 目录不完整：' + '；'.join(errors[:4]))
    selected = {'comfy_root': str(root), 'flux_model': str(model) if model else ''}
    if not check and selected != previous:
        if workbench_running():
            raise RuntimeError('工作台仍在运行。关闭旧启动窗口后再运行本脚本，才能切换路径。')
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        temp = SETTINGS.with_suffix('.tmp')
        temp.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(SETTINGS)
        settings.cache_clear()
        startup_comfy_root.cache_clear()
    print(f'ComfyUI：{root}')
    print(f'FLUX.1-dev：{model}' if model else 'FLUX.1-dev 训练目录尚未配置，可稍后在训练页选择。')
    if not comfy_python(root):
        print('未发现内置 Python。请先使用 ComfyUI 自己的启动器启动，工作台会连接 127.0.0.1:8188。')
    return selected


def main():
    parser = argparse.ArgumentParser(description='配置换机后的 ComfyUI 和 FLUX.1 训练目录')
    parser.add_argument('--comfy', help='ComfyUI 包目录或 main.py 所在目录')
    parser.add_argument('--flux', help='完整 FLUX.1-dev Diffusers 模型目录')
    parser.add_argument('--check', action='store_true', help='仅验证路径')
    args = parser.parse_args()
    try:
        configure(comfy=args.comfy, flux=args.flux, check=args.check)
    except (OSError, ValueError, RuntimeError, EOFError, KeyboardInterrupt) as exc:
        print(f'路径配置未完成：{exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
