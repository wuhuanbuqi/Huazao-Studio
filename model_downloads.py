"""Install training model components from preset ModelScope repositories."""
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from functools import lru_cache
from urllib.parse import quote
from urllib.request import urlopen
from uuid import uuid4

from model_profiles import MODELSCOPE, QWEN_21, training_models_dir, validate_model
import machine_paths


REPOSITORIES = {
    'flux': 'AI-ModelScope/FLUX.1-dev',
    'zimage_base': 'Tongyi-MAI/Z-Image',
    'sd15': 'AI-ModelScope/stable-diffusion-v1-5',
    'sdxl': 'AI-ModelScope/stable-diffusion-xl-base-1.0',
    'qwen_image': 'Qwen/Qwen-Image',
    'qwen_image:2512': 'Qwen/Qwen-Image-2512',
    QWEN_21: MODELSCOPE[QWEN_21],
    **{f'flux2_klein_{size}': f'black-forest-labs/FLUX.2-klein-base-{size.upper()}' for size in ('4b', '9b')},
}
_components = {'scheduler', 'feature_extractor', 'safety_checker', 'text_encoder', 'text_encoder_2',
               'tokenizer', 'tokenizer_2', 'transformer', 'unet', 'vae'}
_lock = threading.Lock()
_jobs = {}
_plans = {}
_cancel = {}
MAX_SCAN_FOLDERS = 12

# Verified single-file alternatives with native Diffusers/Transformers keys.
_ZIMAGE_PACKED = {
    'transformer': ('diffusion_pytorch_model.safetensors', 'z_image_base_bf16.safetensors',
                    12309874328, 'cda13163a635947fd363ddb73ac4dda89e8c7a40f52bf19d1729f85b88419a44',
                    {'ecd5df7768856215812af84d5cc785ba9d84c6d8c84e6939c7ccf30a2e0d2425',
                     'e2d5fb75ca504b2d669a33af9380b68e0c1632ecddbfca85f82631958a4b81b1'}),
    'text_encoder': ('model.safetensors', 'qwen_3_4b.safetensors',
                     8044982048, '6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a',
                     {'328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223',
                      '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5',
                      '7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52'}),
}


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=256)
def _digest(path, stamp):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path, size, digest):
    try:
        stamp = _stamp(path)
        return path.is_file() and stamp[2] == size and _digest(path, stamp) == digest and _stamp(path) == stamp
    except OSError:
        return False


def _scan_candidates(folders, names):
    if not isinstance(folders, list) or len(folders) > MAX_SCAN_FOLDERS:
        raise ValueError(f'最多可指定 {MAX_SCAN_FOLDERS} 个模型文件夹')
    candidates = {}
    warnings = []
    visited = set()
    for value in folders:
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError('指定的模型文件夹必须是本机绝对路径')
        try:
            root = Path(value).resolve(strict=True)
            if not root.is_dir() or root == root.parent:
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            warnings.append(f'指定的文件夹不可用或是磁盘根目录：{value}')
            continue
        unreadable = []
        for folder, subdirs, files in os.walk(root, onerror=unreadable.append):
            base = Path(folder)
            if base in visited:
                subdirs.clear()
                continue
            visited.add(base)
            # Skip junctions and symbolic links so a scan stays inside the chosen roots.
            for name in subdirs[:]:
                try:
                    info = (base / name).lstat()
                    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        subdirs.remove(name)
                except OSError as exc:
                    subdirs.remove(name)
                    unreadable.append(exc)
            for name in files:
                if name.casefold() in names:
                    path = base / name
                    if not path.is_symlink():
                        candidates.setdefault(name.casefold(), []).append(path)
        if unreadable:
            warnings.append(f'部分子目录无法读取：{value}')
    return candidates, warnings


def _zimage_sources(toolkit, selected):
    toolkit = Path(toolkit)
    models_dir = training_models_dir(toolkit)
    if isinstance(selected, str) and selected and Path(selected).is_absolute():
        yield Path(selected)
    yield models_dir / 'Z-Image-Base'
    yield models_dir / 'downloads' / 'zimage_base'
    yield toolkit / 'models' / 'Z-Image-Base'
    yield toolkit / 'models' / 'downloads' / 'zimage_base'
    yield from (toolkit.parent / 'cache' / 'flux-single-file').glob('*')
    hf_home = Path(os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface')
    hub = Path(os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE') or hf_home / 'hub')
    ms = Path(os.environ.get('MODELSCOPE_CACHE') or Path.home() / '.cache' / 'modelscope' / 'hub')
    comfy = machine_paths.startup_comfy_root()
    for base in dict.fromkeys(p for p in (comfy, *machine_paths.comfy_search_paths()) if p is not None):
        for instance in (base, base.parent.parent / 'ComfyUI'):
            models = instance / 'models'
            if models.is_dir():
                yield models
                yield from models.glob('*')
                yield from (models / 'diffusers' / 'models--Tongyi-MAI--Z-Image' / 'snapshots').glob('*')
            config = instance / 'extra_model_paths.yaml'
            if config.is_file():
                try:
                    import yaml
                except ImportError:
                    continue
                try:
                    groups = yaml.safe_load(config.read_text(encoding='utf-8')) or {}
                    for settings in groups.values():
                        if not isinstance(settings, dict):
                            continue
                        prefix = instance / os.path.expandvars(str(settings.get('base_path', '')))
                        for key in ('diffusion_models', 'unet', 'checkpoints', 'text_encoders', 'clip', 'vae', 'diffusers'):
                            for value in str(settings.get(key) or '').splitlines():
                                if value.strip():
                                    yield prefix / os.path.expandvars(value.strip())
                except (OSError, ValueError, AttributeError, yaml.YAMLError):
                    continue
    for cache in (hub, toolkit.parent / 'cache' / 'huggingface' / 'hub'):
        yield from (cache / 'models--Tongyi-MAI--Z-Image' / 'snapshots').glob('*')
    for parent in (ms, ms / 'models'):
        yield parent / 'Tongyi-MAI' / 'Z-Image'


def _local_plan(model, root, entries, sources, scanned):
    sources = list(dict.fromkeys(sources))
    skipped = set()
    reused = []

    def add(target, candidates, size, digest, record_present=False):
        for source in candidates:
            if _verified(source, size, digest):
                if record_present or source != target:
                    reused.append((source.resolve(), target, size, digest))
                return True
        return False

    packed = _ZIMAGE_PACKED.items() if model == 'zimage_base' else ()
    for component, (filename, alias, size, digest, official) in packed:
        folder = root / component
        # An existing index may take precedence over a single-file checkpoint.
        if any(folder.glob('*.safetensors.index.json')):
            continue
        shards = [(path, sha) for _, path, _, sha in entries
                  if path.parent == folder and path.suffix == '.safetensors']
        if {sha for _, sha in shards} != official:
            continue
        target = folder / filename
        names = [base / suffix for base in sources for suffix in (alias, f'{component}/{filename}',
                 f'diffusion_models/{alias}', f'unet/{alias}', f'text_encoders/{alias}', f'clip/{alias}', f'checkpoints/{alias}')]
        names.extend(scanned.get(alias.casefold(), ()))
        names.extend(scanned.get(filename.casefold(), ()))
        if (not target.exists() or _verified(target, size, digest)) and add(target, [target, *names], size, digest, True):
            skipped.update(path for path, _ in shards)
            skipped.add(folder / f'{filename}.index.json')

    files = []
    existing = 0
    for url, path, size, digest in entries:
        if path in skipped:
            continue
        if (model != 'zimage_base' and size >= 8 * 1024**2 and path.is_file() and path.stat().st_size == size
                or _verified(path, size, digest)):
            existing += 1
            continue
        relative = path.relative_to(root)
        candidates = [base / relative for base in sources] + scanned.get(path.name.casefold(), [])
        if not path.exists() and add(path, candidates, size, digest):
            continue
        files.append((url, path, size, digest))
    return files, reused, existing


class DownloadCancelled(Exception):
    pass


def _catalog(repo):
    with urlopen(f'https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true', timeout=30) as response:
        return json.load(response)['Data']['Files']


def _files(model, root):
    repo = REPOSITORIES[model]
    if model.startswith('flux2_klein_'):
        size = model[-2:]
        sources = [(repo, '', lambda name: name == f'flux-2-klein-base-{size}.safetensors'),
                   ('black-forest-labs/FLUX.2-dev', '', lambda name: name == 'ae.safetensors'),
                   (f'Qwen/Qwen3-{"4B" if size == "4b" else "8B"}', 'qwen3/',
                    lambda name: '/' not in name and name.endswith(('.json', '.safetensors', '.txt', '.jinja')))]
    else:
        components = _components | {'processor'} if model == QWEN_21 else _components
        sources = [(repo, '', lambda name: name == 'model_index.json' or (
            name.split('/')[0] in components and name.endswith(('.json', '.safetensors', '.txt', '.model', '.jinja'))
            and '.fp16.' not in name))]
    for repo, prefix, include in sources:
        found = False
        for item in _catalog(repo):
            name = item['Path']
            if item['Type'] != 'blob' or not include(name):
                continue
            if not all(re.fullmatch(r'[\w.-]+', part, re.ASCII) and part not in ('.', '..') for part in name.split('/')):
                raise ValueError('下载源返回了无效的文件名')
            digest, size = item['Sha256'], item['Size']
            if not re.fullmatch(r'[a-f0-9]{64}', digest) or type(size) is not int or size <= 0:
                raise ValueError('下载源缺少文件校验信息')
            target = root.joinpath(*PurePosixPath(prefix + name).parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError('下载目录包含指向外部的链接')
            found = True
            yield f'https://modelscope.cn/models/{repo}/resolve/master/{quote(name)}', target, size, digest
        if not found:
            raise ValueError(f'预设源缺少训练组件：{repo}')


def _download(url, target, size, digest, progress, cancelled=lambda: False):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as output:
            tmp = Path(output.name)
            checked = hashlib.sha256()
            received = 0
            with urlopen(url, timeout=15) as response:
                read = getattr(response, 'read1', response.read)
                while not cancelled():
                    chunk = read(1024 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > size:
                        raise ValueError(f'下载文件大小不符：{target.name}')
                    checked.update(chunk)
                    output.write(chunk)
                    progress(len(chunk))
        if cancelled():
            raise DownloadCancelled
        if received != size or checked.hexdigest() != digest:
            raise ValueError(f'下载文件校验失败：{target.name}')
        tmp.replace(target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def status(model):
    with _lock:
        return dict(_jobs.get(model, {}))


def _root(model, toolkit, directory=None):
    if not isinstance(model, str) or model not in REPOSITORIES:
        raise ValueError('该模型暂无预设下载源')
    if directory is not None:
        if not isinstance(directory, str) or not Path(directory).is_absolute():
            raise ValueError('请选择本机绝对路径')
        root = Path(directory)
        if not root.is_dir() or root.resolve() == Path(root.anchor):
            raise ValueError('请选择已存在的模型目录，不能使用磁盘根目录')
        return root.resolve()
    parent = (training_models_dir(toolkit) / 'downloads').resolve()
    root = parent / model.replace(':', '-')
    if root.resolve() != root:
        raise ValueError('模型下载目录不能是链接')
    return root


def preview(model, toolkit, directory=None, selected=None, scan_folders=None):
    root = _root(model, toolkit, directory)
    with _lock:
        if model in _cancel:
            raise ValueError('该底模已有下载任务')
    entries = list(_files(model, root))
    names = {path.name.casefold() for _, path, _, _ in entries}
    if model == 'zimage_base':
        names.update(name.casefold() for file, alias, *_ in _ZIMAGE_PACKED.values() for name in (file, alias))
    scanned, warnings = _scan_candidates([] if scan_folders is None else scan_folders, names)
    sources = _zimage_sources(toolkit, selected) if model == 'zimage_base' else ()
    files, reused, existing = _local_plan(model, root, entries, sources, scanned)
    token = uuid4().hex
    with _lock:
        _plans[model] = (token, time.monotonic() + 600, root, files, reused)
    return {'token': token, 'path': str(root), 'total': sum(entry[2] for entry in files),
            'existing': existing, 'scan_warnings': warnings,
            'reused': [{'name': target.relative_to(root).as_posix(), 'path': str(source), 'size': size}
                       for source, target, size, _ in reused],
            'files': [{'name': path.relative_to(root).as_posix(), 'size': size, 'replace': path.is_file()}
                      for _, path, size, _ in files]}


def cancel(model):
    if not isinstance(model, str) or model not in REPOSITORIES:
        raise ValueError('该模型暂无预设下载源')
    with _lock:
        job = _jobs.get(model, {})
        if job.get('state') == 'cancelling':
            return dict(job)
        if job.get('state') != 'running':
            raise ValueError('没有可终止的下载')
        _cancel[model].set()
        job['state'] = 'cancelling'
        return dict(job)


def start(model, toolkit, token=None, filename=None):
    if not isinstance(model, str) or model not in REPOSITORIES:
        raise ValueError('该模型暂无预设下载源')
    with _lock:
        if model in _cancel:
            raise ValueError('该底模已有下载任务')
        plan = _plans.get(model)
        if not plan or plan[0] != token or plan[1] < time.monotonic():
            raise ValueError('下载清单已失效，请重新查看')
        root, files, reused = plan[2:]
        if filename is not None:
            files = [entry for entry in files if entry[1].relative_to(root).as_posix() == filename]
            if not files:
                raise ValueError('该文件不在本次下载清单中')
        for active in _cancel:
            other = Path(_jobs[active]['path'])
            if other.is_relative_to(root) or root.is_relative_to(other):
                raise ValueError('该目录与正在下载的底模目录重叠')
        del _plans[model]
        stop = _cancel[model] = threading.Event()
        total = sum(entry[2] for entry in files)
        job = _jobs[model] = {'state': 'running', 'path': str(root), 'bytes': 0, 'total': total}
        initial = dict(job)

    def worker():
        def progress(count):
            with _lock:
                job['bytes'] += count
        try:
            if root.resolve() != root:
                raise ValueError('模型下载目录不能是链接')
            scratch_parent = root if root.is_dir() else root.parent
            scratch_parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix='.model-download-', dir=scratch_parent) as scratch:
                staged = Path(scratch)
                local_files = []
                for source, target, size, digest in reused:
                    if stop.is_set():
                        raise DownloadCancelled
                    if not target.resolve().is_relative_to(root) or not _verified(source, size, digest):
                        raise ValueError('本地复用文件已变更，请重新检查：' + source.name)
                    if target.exists():
                        if not _verified(target, size, digest):
                            raise ValueError('目标文件已变更，请重新检查：' + target.name)
                        continue
                    local = staged / target.relative_to(root)
                    local.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(source, local)
                    except OSError:
                        if size + total > shutil.disk_usage(staged).free:
                            raise ValueError(f'磁盘空间不足，无法复制本地权重：{source.name}')
                        with source.open('rb') as inp, local.open('xb') as out:
                            while chunk := inp.read(4 * 1024**2):
                                if stop.is_set():
                                    raise DownloadCancelled
                                out.write(chunk)
                    local_files.append((local, target))
                if total > shutil.disk_usage(staged).free:
                    raise ValueError(f'磁盘空间不足，需要 {total / 1024**3:.1f} GiB 可用空间')
                for url, path, size, digest in files:
                    if stop.is_set():
                        raise DownloadCancelled
                    _download(url, staged / path.relative_to(root), size, digest, progress, stop.is_set)
                with _lock:
                    if stop.is_set():
                        raise DownloadCancelled
                    job['state'] = 'finalizing'
                for local, target in local_files:
                    if root.resolve() != root or not target.resolve().is_relative_to(root):
                        raise ValueError('下载目录包含指向外部的链接')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Do not overwrite anything that appeared after the preview.
                    if os.name == 'nt':
                        local.rename(target)
                    else:
                        os.link(local, target)
                for _, path, _, _ in files:
                    if root.resolve() != root or not path.resolve().is_relative_to(root):
                        raise ValueError('下载目录包含指向外部的链接')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    (staged / path.relative_to(root)).replace(path)
            errors = validate_model(model, root)
            if errors:
                result = {'state': 'partial' if filename is not None else 'error', 'message': '；'.join(errors[:4])}
            else:
                result = {'state': 'ready'}
        except DownloadCancelled:
            result = {'state': 'cancelled'}
        except TimeoutError as exc:
            result = {'state': 'cancelled'} if stop.is_set() else {'state': 'error', 'message': str(exc)}
        except Exception as exc:
            result = {'state': 'error', 'message': str(exc)}
        with _lock:
            job.update(result)
            _cancel.pop(model)
    threading.Thread(target=worker, name=f'model-download-{model}', daemon=True).start()
    return initial
