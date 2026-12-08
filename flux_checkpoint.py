"""Convert a ComfyUI FLUX.1-dev all-in-one checkpoint for offline training."""
import gc
import hashlib
import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

from model_profiles import _safetensors_header, training_models_dir, validate_flux_checkpoint, validate_model

_ALLOWED_DTYPES = {'F8_E4M3', 'F8_E5M2', 'BF16', 'F16', 'F32'}
_SCALED_SUFFIXES = ('.scaled_fp8', '.scale_weight', '.weight_scale', '.scale_input', '.input_scale')
_NON_DEV_FLUX_VARIANTS = ('kontext', 'fill', 'depth', 'canny', 'redux', 'schnell', 'flux2', 'flux.2', 'klein')


def _is_non_dev_variant(file):
    name = file.stem.lower()
    return any(tag in name for tag in _NON_DEV_FLUX_VARIANTS)


def _has_unscaled_weights(header):
    return all(
        tensor.get('dtype') in _ALLOWED_DTYPES and not key.endswith(_SCALED_SUFFIXES)
        for key, tensor in header.items() if key != '__metadata__'
    )


def identify_flux_asset(path):
    """Identify a standalone FLUX.1-dev checkpoint or reusable component safetensors file."""
    file = Path(path)
    if file.suffix.lower() != '.safetensors' or not file.is_file():
        return None
    if not _is_non_dev_variant(file) and not validate_flux_checkpoint(file):
        return 'flux_checkpoint'
    try:
        header = _safetensors_header(file)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    shape = lambda key: header.get(key, {}).get('shape')
    if (shape('decoder.conv_in.weight') == [512, 16, 3, 3]
            and shape('encoder.conv_in.weight') == [128, 3, 3, 3]
            and shape('decoder.conv_out.weight') == [3, 128, 3, 3]
            and shape('encoder.conv_out.weight') == [32, 512, 3, 3]
            and 'bn.running_mean' not in header):
        return 'flux_vae'
    if (shape('text_model.embeddings.token_embedding.weight') == [49408, 768]
            and shape('text_model.final_layer_norm.weight') == [768]
            and 'model.diffusion_model.img_in.weight' not in header):
        return 'clip_l'
    if (shape('shared.weight') == [32128, 4096]
            and shape('encoder.block.0.layer.0.SelfAttention.q.weight') == [4096, 4096]
            and shape('encoder.final_layer_norm.weight') == [4096]
            and 'model.diffusion_model.img_in.weight' not in header
            and _has_unscaled_weights(header)):
        return 't5xxl'
    if not _is_non_dev_variant(file):
        for prefix in ('model.diffusion_model.', ''):
            if (shape(prefix + 'img_in.weight') == [3072, 64]
                    and shape(prefix + 'txt_in.weight') == [3072, 4096]
                    and shape(prefix + 'guidance_in.in_layer.weight') == [3072, 256]
                    and shape(prefix + 'final_layer.linear.weight') == [64, 3072]
                    and 'vae.decoder.conv_in.weight' not in header
                    and 'decoder.conv_in.weight' not in header
                    and _has_unscaled_weights(header)):
                return 'flux_transformer'
    return None


def _meta_component_model(component):
    import torch
    from diffusers import AutoencoderKL, FluxTransformer2DModel
    from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

    with torch.device('meta'):
        if component == 'transformer':
            return FluxTransformer2DModel(guidance_embeds=True)
        if component == 'vae':
            return AutoencoderKL(
                down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
                block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=16,
                sample_size=1024, scaling_factor=0.3611, shift_factor=0.115,
                use_quant_conv=False, use_post_quant_conv=False,
            )
        if component == 'text_encoder':
            return CLIPTextModel(CLIPTextConfig(
                hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                num_attention_heads=12, hidden_act='quick_gelu',
            ))
        if component == 'text_encoder_2':
            return T5EncoderModel(T5Config(
                d_model=4096, d_ff=10240, num_layers=24, num_heads=64,
                vocab_size=32128, feed_forward_proj='gated-gelu', is_encoder_decoder=False,
            ))
    raise ValueError(f'不支持的 FLUX 组件：{component}')


def _save_component(target, name, model, state, omitted_tied_keys=(), *, write_config=True):
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import save_file

    expected = model.state_dict()
    for key in omitted_tied_keys:
        state.pop(key, None)
    missing = set(expected) - state.keys() - set(omitted_tied_keys)
    extra = state.keys() - expected.keys()
    wrong = [key for key in state.keys() & expected.keys() if state[key].shape != expected[key].shape]
    if missing or extra or wrong:
        raise ValueError(f'{name} checkpoint mismatch: missing={sorted(missing)[:5]}, '
                         f'unexpected={sorted(extra)[:5]}, shape={wrong[:5]}')
    directory = Path(target) / name
    directory.mkdir(parents=True, exist_ok=True)
    if hasattr(model, 'save_config'):
        if write_config:
            model.save_config(directory)
        pattern = 'diffusion_pytorch_model{suffix}.safetensors'
    else:
        if write_config:
            model.config.save_pretrained(directory)
        pattern = 'model{suffix}.safetensors'
    split = split_torch_state_dict_into_shards(state, filename_pattern=pattern, max_shard_size='2GB')
    for file, keys in split.filename_to_tensors.items():
        save_file({key: state.pop(key).contiguous() for key in keys}, directory / file, metadata={'format': 'pt'})
    if split.is_sharded:
        index = {'metadata': split.metadata, 'weight_map': split.tensor_to_filename}
        (directory / (pattern.format(suffix='') + '.index.json')).write_text(json.dumps(index), encoding='utf-8')


def _extract_component_state(component, checkpoint, asset_kind, model):
    import torch
    from diffusers.loaders.single_file_utils import (
        convert_flux_transformer_checkpoint_to_diffusers, convert_ldm_vae_checkpoint,
    )

    def read(prefix='', strip=True):
        return {
            (key[len(prefix):] if strip else key): checkpoint.get_tensor(key).to(torch.bfloat16)
            for key in checkpoint.keys() if key.startswith(prefix)
        }

    is_ckpt = asset_kind == 'flux_checkpoint'
    if component == 'transformer':
        if asset_kind not in ('flux_checkpoint', 'flux_transformer'):
            raise ValueError(f'文件不是 FLUX Transformer 权重：{asset_kind}')
        prefix = 'model.diffusion_model.' if is_ckpt or any(
            k.startswith('model.diffusion_model.') for k in checkpoint.keys()
        ) else ''
        return convert_flux_transformer_checkpoint_to_diffusers(read(prefix)), ()
    if component == 'vae':
        if asset_kind not in ('flux_checkpoint', 'flux_vae'):
            raise ValueError(f'文件不是 FLUX VAE 权重：{asset_kind}')
        raw = read('vae.', strip=False) if is_ckpt else read()
        return convert_ldm_vae_checkpoint(raw, model.config), ()
    if component == 'text_encoder':
        if asset_kind not in ('flux_checkpoint', 'clip_l'):
            raise ValueError(f'文件不是 CLIP-L 权重：{asset_kind}')
        clip_state = read('text_encoders.clip_l.transformer.' if is_ckpt else '')
        clip_state.pop('text_model.embeddings.position_ids', None)
        clip_state.pop('text_projection.weight', None)
        clip_state.pop('logit_scale', None)
        if 'embeddings.token_embedding.weight' in model.state_dict():
            clip_state = {key.removeprefix('text_model.'): value for key, value in clip_state.items()}
        return clip_state, ()
    if component == 'text_encoder_2':
        if asset_kind not in ('flux_checkpoint', 't5xxl'):
            raise ValueError(f'文件不是 T5-XXL 权重：{asset_kind}')
        t5_state = read('text_encoders.t5xxl.transformer.' if is_ckpt else '')
        t5_state.pop('logit_scale', None)
        return t5_state, ('encoder.embed_tokens.weight',)
    raise ValueError(f'不支持的 FLUX 组件：{component}')


def export_flux_component(component, source, target_dir, *, write_config=True):
    """Convert one standalone or bundled FLUX component into Diffusers directory format."""
    from safetensors import safe_open

    asset_kind = identify_flux_asset(source)
    if not asset_kind:
        raise ValueError(f'无法识别的 FLUX 模型组件文件：{source}')
    model = _meta_component_model(component)
    with safe_open(source, framework='pt', device='cpu') as checkpoint:
        state, omitted = _extract_component_state(component, checkpoint, asset_kind, model)
        _save_component(target_dir, component, model, state, omitted, write_config=write_config)
    gc.collect()


def convert_components(source, target):
    from safetensors import safe_open

    models = {name: _meta_component_model(name) for name in ('transformer', 'vae', 'text_encoder', 'text_encoder_2')}
    with safe_open(source, framework='pt', device='cpu') as checkpoint:
        for name, label in (('transformer', 'Transformer'), ('vae', 'VAE and text encoders')):
            if name in ('transformer', 'vae'):
                print(f'Converting FLUX.1-dev {label}...', flush=True)
            state, omitted = _extract_component_state(name, checkpoint, 'flux_checkpoint', models[name])
            _save_component(target, name, models[name], state, omitted)
            if name == 'transformer':
                gc.collect()
        for name in ('text_encoder', 'text_encoder_2'):
            state, omitted = _extract_component_state(name, checkpoint, 'flux_checkpoint', models[name])
            _save_component(target, name, models[name], state, omitted)


def prepare_checkpoint(source, assets, cache):
    source = Path(source).resolve()
    assets, cache = Path(assets), Path(cache)
    errors = validate_flux_checkpoint(source)
    if errors:
        raise ValueError(errors[0])
    stat = source.stat()
    key = hashlib.sha256(f'v1:{source}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()[:24]
    target = cache / key
    if not validate_model('flux', target):
        return target
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 34 * 1024**3:
        raise OSError('FLUX.1-dev conversion requires at least 34 GiB of free disk space for its BF16 cache')
    with tempfile.TemporaryDirectory(prefix='converting-', dir=cache) as temp:
        staging = Path(temp) / 'model'
        staging.mkdir()
        for name in ('tokenizer', 'tokenizer_2', 'scheduler'):
            shutil.copytree(assets / name, staging / name)
        shutil.copyfile(assets / 'model_index.json', staging / 'model_index.json')
        convert_components(source, staging)
        errors = validate_model('flux', staging)
        if errors:
            raise ValueError('; '.join(errors))
        try:
            staging.rename(target)
        except OSError:
            if validate_model('flux', target):
                raise
    return target


def main(config_file):
    config_file = Path(config_file).resolve()
    config = json.loads(config_file.read_text(encoding='utf-8'))
    model = config['config']['process'][0]['model']
    toolkit = Path.cwd()
    cache = Path(__file__).resolve().parent / 'cache' / 'flux-single-file'
    try:
        import torchao.quantization
        if not hasattr(torchao.quantization, 'FqnToConfig'):
            torchao.quantization.FqnToConfig = type('FqnToConfig', (), {})
    except ImportError:
        pass
    assets = training_models_dir(toolkit) / 'FLUX.1-dev'
    if not (assets / 'tokenizer').is_dir() and (toolkit / 'models' / 'FLUX.1-dev' / 'tokenizer').is_dir():
        assets = toolkit / 'models' / 'FLUX.1-dev'
    prepared = prepare_checkpoint(model['name_or_path'], assets, cache)
    print(f'FLUX.1-dev training cache: {prepared}', flush=True)
    model['name_or_path'] = str(prepared)
    model['vae_path'] = str(prepared / 'vae')
    resolved_config = config_file.with_name('toolkit-config.json')
    resolved_config.write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')
    sys.argv = [str(toolkit / 'run.py'), str(resolved_config)]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main(sys.argv[1])
