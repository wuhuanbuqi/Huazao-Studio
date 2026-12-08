# -*- coding: utf-8 -*-
"""Standalone Florence-2 vision captioner worker (runs in ComfyUI Python)."""
import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path


def _load_florence_class(comfy_root: Path):
    pkg_dir = comfy_root / 'custom_nodes' / 'ComfyUI-Florence2'
    if not (pkg_dir / 'modeling_florence2.py').is_file():
        raise FileNotFoundError(f'Missing ComfyUI-Florence2 in {pkg_dir}')
    pkg_name = '_huazao_florence2'
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_dir)]
    sys.modules[pkg_name] = pkg
    for mod_name in ('configuration_florence2', 'modeling_florence2'):
        spec = importlib.util.spec_from_file_location(f'{pkg_name}.{mod_name}', pkg_dir / f'{mod_name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[f'{pkg_name}.{mod_name}'] = module
        spec.loader.exec_module(module)
    return sys.modules[f'{pkg_name}.modeling_florence2'].Florence2ForConditionalGeneration


def main():
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

    parser = argparse.ArgumentParser(description='Offline Florence-2 vision caption worker')
    parser.add_argument('--comfy-root', required=True)
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()

    comfy_root = Path(args.comfy_root).resolve()
    model_dir = comfy_root / 'models' / 'LLM' / 'Florence-2-Flux-Large'
    if not model_dir.is_dir():
        raise FileNotFoundError(f'Missing Florence-2-Flux-Large in {model_dir}')
    images = json.loads(Path(args.manifest).read_text(encoding='utf-8'))

    import torch
    from PIL import Image, ImageOps
    from transformers import AutoProcessor

    florence_cls = _load_florence_class(comfy_root)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = florence_cls.from_pretrained(
        str(model_dir), attn_implementation='sdpa', torch_dtype=dtype, local_files_only=True
    ).to(device).eval()

    task_prompt = '<MORE_DETAILED_CAPTION>'
    for index, raw_path in enumerate(images):
        path = Path(raw_path)
        with Image.open(path) as img:
            image_pil = ImageOps.exif_transpose(img).convert('RGB')
        inputs = processor(text=task_prompt, images=image_pil, return_tensors='pt').to(device, dtype)
        with torch.no_grad():
            ids = model.generate(
                input_ids=inputs['input_ids'],
                pixel_values=inputs['pixel_values'],
                max_new_tokens=256,
                num_beams=3,
                do_sample=False,
                use_cache=False,
            )
        raw_text = processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(raw_text, task=task_prompt, image_size=image_pil.size)
        caption = parsed.get(task_prompt, raw_text)
        if not isinstance(caption, str):
            caption = str(caption)
        caption = ' '.join(caption.split()).strip()
        print('@@FLORENCE_JSON@@' + json.dumps({'index': index, 'path': str(path), 'caption': caption}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
