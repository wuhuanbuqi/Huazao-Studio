"""Convert a ComfyUI FLUX.1-dev all-in-one checkpoint for offline training."""
import gc
import hashlib
import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

from model_profiles import training_models_dir, validate_flux_checkpoint, validate_model


def convert_components(source, target):
    import torch
    from diffusers import AutoencoderKL, FluxTransformer2DModel
    from diffusers.loaders.single_file_utils import (
        convert_flux_transformer_checkpoint_to_diffusers, convert_ldm_vae_checkpoint,
    )
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

    def save_component(name, model, state, omitted_tied_keys=()):
        expected = model.state_dict()
        for key in omitted_tied_keys:
            state.pop(key, None)
        missing = set(expected) - state.keys() - set(omitted_tied_keys)
        extra = state.keys() - expected.keys()
        wrong = [key for key in state.keys() & expected.keys() if state[key].shape != expected[key].shape]
        if missing or extra or wrong:
            raise ValueError(f'{name} checkpoint mismatch: missing={sorted(missing)[:5]}, '
                             f'unexpected={sorted(extra)[:5]}, shape={wrong[:5]}')
        directory = target / name
        directory.mkdir()
        if hasattr(model, 'save_config'):
            model.save_config(directory)
            pattern = 'diffusion_pytorch_model{suffix}.safetensors'
        else:
            model.config.save_pretrained(directory)
            pattern = 'model{suffix}.safetensors'
        split = split_torch_state_dict_into_shards(state, filename_pattern=pattern, max_shard_size='2GB')
        for file, keys in split.filename_to_tensors.items():
            save_file({key: state.pop(key).contiguous() for key in keys}, directory / file, metadata={'format': 'pt'})
        if split.is_sharded:
            index = {'metadata': split.metadata, 'weight_map': split.tensor_to_filename}
            (directory / (pattern.format(suffix='') + '.index.json')).write_text(json.dumps(index), encoding='utf-8')

    with safe_open(source, framework='pt', device='cpu') as checkpoint:
        def read(prefix, strip=True):
            return {(key[len(prefix):] if strip else key): checkpoint.get_tensor(key).to(torch.bfloat16)
                    for key in checkpoint.keys() if key.startswith(prefix)}

        with torch.device('meta'):
            transformer = FluxTransformer2DModel(guidance_embeds=True)
            vae = AutoencoderKL(
                down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
                block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=16,
                sample_size=1024, scaling_factor=0.3611, shift_factor=0.115,
                use_quant_conv=False, use_post_quant_conv=False,
            )
            clip = CLIPTextModel(CLIPTextConfig(hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                                               num_attention_heads=12, hidden_act='quick_gelu'))
            t5 = T5EncoderModel(T5Config(d_model=4096, d_ff=10240, num_layers=24, num_heads=64,
                                         vocab_size=32128, feed_forward_proj='gated-gelu', is_encoder_decoder=False))
        print('Converting FLUX.1-dev Transformer...', flush=True)
        save_component('transformer', transformer, convert_flux_transformer_checkpoint_to_diffusers(read('model.diffusion_model.')))
        gc.collect()
        print('Converting FLUX.1-dev VAE and text encoders...', flush=True)
        save_component('vae', vae, convert_ldm_vae_checkpoint(read('vae.', strip=False), vae.config))
        clip_state = read('text_encoders.clip_l.transformer.')
        clip_state.pop('text_model.embeddings.position_ids', None)
        clip_state.pop('text_projection.weight', None)
        if 'embeddings.token_embedding.weight' in clip.state_dict():
            clip_state = {key.removeprefix('text_model.'): value for key, value in clip_state.items()}
        save_component('text_encoder', clip, clip_state)
        save_component('text_encoder_2', t5, read('text_encoders.t5xxl.transformer.'), ('encoder.embed_tokens.weight',))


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
