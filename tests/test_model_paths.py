import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_web_server as server
import comfy_generation
import machine_paths
import model_profiles


def write_flux_fixture(root):
    root.mkdir(parents=True)
    (root / 'model_index.json').write_text('{"_class_name":"FluxPipeline"}', encoding='utf-8')
    for component in ('transformer', 'vae', 'text_encoder', 'text_encoder_2'):
        directory = root / component
        directory.mkdir()
        (directory / 'config.json').touch()
        (directory / 'model.safetensors').write_bytes(bytes(32))
    for component in ('tokenizer', 'tokenizer_2', 'scheduler'):
        directory = root / component
        directory.mkdir()
        name = 'scheduler' if component == 'scheduler' else 'tokenizer'
        (directory / f'{name}_config.json').touch()


def write_flux_checkpoint_header(path, *, include_t5=True, scaled=False):
    # Discovery reads the header only; real tensor loading is covered by the GPU smoke test.
    shapes = {
        'model.diffusion_model.img_in.weight': [3072, 64],
        'model.diffusion_model.txt_in.weight': [3072, 4096],
        'model.diffusion_model.guidance_in.in_layer.weight': [3072, 256],
        'model.diffusion_model.final_layer.linear.weight': [64, 3072],
        'vae.decoder.conv_in.weight': [512, 16, 3, 3],
        'text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight': [49408, 768],
    }
    if include_t5:
        shapes['text_encoders.t5xxl.transformer.shared.weight'] = [32128, 4096]
    if scaled:
        shapes['model.diffusion_model.img_in.scale_weight'] = [1]
    header = json.dumps({key: {'shape': shape, 'dtype': 'F8_E4M3', 'data_offsets': [i, i + 1]}
                         for i, (key, shape) in enumerate(shapes.items())}).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(len(shapes)))


class TrainingPathTests(unittest.TestCase):
    def test_generation_uses_shared_startup_root(self):
        self.assertEqual(comfy_generation.COMFY_ROOT, machine_paths.startup_comfy_root())

    def test_status_and_training_select_complete_model_under_startup_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            comfy = base / 'ComfyUI'
            flux = comfy / 'models' / 'FLUX.1-dev'
            write_flux_fixture(flux)
            write_flux_fixture(base / 'toolkit' / 'models' / 'FLUX.1-dev')
            with patch.object(machine_paths, 'startup_comfy_root', return_value=comfy), \
                    patch.object(machine_paths, 'settings', return_value={'flux_model': str(base / 'stale')}), \
                    patch.object(server.subprocess, 'run', side_effect=FileNotFoundError):
                status = server.check_system_environment()
                _, path, _ = model_profiles.resolve_model({}, base / 'toolkit')
                config = model_profiles.build_config('test', str(base / 'output'), str(base / 'images'), {}, base / 'toolkit')
            self.assertEqual(status['model_path'], str(flux))
            self.assertFalse(status['model_errors'])
            self.assertEqual(path, str(flux))
            model = config['config']['process'][0]['model']
            self.assertEqual(model['name_or_path'], str(flux))
            self.assertEqual(model['vae_path'], str(flux / 'vae'))

    def test_missing_flux_reports_the_selected_comfy_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            comfy = Path(directory) / 'ComfyUI'
            expected = comfy / 'models' / 'diffusers' / 'FLUX.1-dev'
            (comfy / 'models' / 'diffusion_models').mkdir(parents=True)
            (comfy / 'models' / 'diffusion_models' / 'flux.1-dev.safetensors').touch()
            with patch.object(machine_paths, 'startup_comfy_root', return_value=comfy), \
                    patch.object(machine_paths, 'settings', return_value={}), \
                    patch.object(server.subprocess, 'run', side_effect=FileNotFoundError):
                status = server.check_system_environment()
                self.assertFalse(status['ready'])
                self.assertEqual(status['model_path'], str(expected))
                self.assertIn(str(expected), status['model_errors'][0])

    def test_flux_checkpoint_is_default_for_status_and_training(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            comfy = base / 'ComfyUI'
            weights = comfy / 'models' / 'diffusion_models'
            checkpoint = weights / 'flux1-dev-fp8.safetensors'
            write_flux_checkpoint_header(checkpoint)
            write_flux_checkpoint_header(weights / 'flux1-dev-aaa.safetensors', include_t5=False)
            with patch.object(machine_paths, 'startup_comfy_root', return_value=comfy), \
                    patch.object(machine_paths, 'settings', return_value={}), \
                    patch.object(server.subprocess, 'run', side_effect=FileNotFoundError):
                status = server.check_system_environment()
                config = model_profiles.build_config('test', str(base / 'output'), str(base / 'images'), {}, base / 'toolkit')
            self.assertEqual(status['model_path'], str(checkpoint))
            self.assertFalse(status['model_errors'])
            model = config['config']['process'][0]['model']
            self.assertEqual(model['name_or_path'], str(checkpoint))
            self.assertNotIn('vae_path', model)

    def test_rejects_incomplete_and_scaled_flux_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'flux1-dev.safetensors'
            write_flux_checkpoint_header(checkpoint, include_t5=False)
            self.assertIn('T5-XXL', model_profiles.validate_model('flux', checkpoint)[0])
            write_flux_checkpoint_header(checkpoint, scaled=True)
            self.assertIn('FP8', model_profiles.validate_model('flux', checkpoint)[0])

    def test_explicit_training_model_overrides_comfy_default(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            comfy = base / 'ComfyUI'
            manual = base / 'manual'
            write_flux_fixture(comfy / 'models' / 'FLUX.1-dev')
            write_flux_fixture(manual)
            with patch.object(machine_paths, 'startup_comfy_root', return_value=comfy), \
                    patch.object(machine_paths, 'settings', return_value={'flux_model': str(manual)}):
                _, path, _ = model_profiles.resolve_model({}, base / 'toolkit')
                self.assertEqual(path, str(manual))
