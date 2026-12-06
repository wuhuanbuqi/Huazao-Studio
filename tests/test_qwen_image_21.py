import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_downloads
import model_profiles as models


class QwenImage21Tests(unittest.TestCase):
    def test_training_catalog_replaces_old_options(self):
        toolkit = Path(models.__file__).parent / 'ai-toolkit'
        catalog = models.profiles(toolkit)
        profile = catalog[models.QWEN_21]
        self.assertEqual(profile['label'], 'Qwen-Image-2.1')
        self.assertTrue(profile['supported'])
        self.assertFalse(profile['hidden'])
        self.assertTrue(profile['download_direct'])
        self.assertTrue(catalog['zimage_base']['supported'])
        self.assertFalse(catalog['zimage_base']['hidden'])
        self.assertEqual(catalog['zimage_base']['label'], 'Z-Image Base')
        for name in ('qwen_image', 'qwen_image:2512'):
            self.assertTrue(catalog[name]['hidden'])

    def test_local_weights_and_paired_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def write(name, obj):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(obj), encoding='utf-8')

            write('model_index.json', {'_class_name': 'QwenImage21Pipeline'})
            write('transformer/config.json', {'_class_name': 'QwenImage21Transformer2DModel'})
            write('text_encoder/config.json', {'model_type': 'qwen3_vl'})
            write('vae/config.json', {'_class_name': 'AutoencoderKLQwenImage21'})
            write('scheduler/scheduler_config.json', {})
            header = json.dumps({'test.weight': {'dtype': 'U8', 'shape': [1], 'data_offsets': [0, 1]}}).encode()
            for component in ('transformer', 'text_encoder', 'vae'):
                (root / component / 'model.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header + b'\0')
            write('transformer/model.safetensors.index.json', {'weight_map': {'test.weight': 'second.safetensors'}})
            errors = models.validate_model(models.QWEN_21, root)
            self.assertTrue(any('processor/' in error for error in errors))
            self.assertTrue(any('second.safetensors' in error for error in errors))
            (root / 'transformer/model.safetensors').rename(root / 'transformer/second.safetensors')
            for name in models.QWEN_21_PROCESSOR:
                write(f'processor/{name}', {})
            self.assertEqual(models.validate_model(models.QWEN_21, root), [])

            toolkit = Path(models.__file__).parent / 'ai-toolkit'
            params = dict(model_type=models.QWEN_21, model_path=str(root), training_mode='standard', timestep_type='shift')
            image = root / 'image.png'
            image.touch()
            models.validate_training(params, [{'task_type': 'image_edit', 'images': [
                {'path': str(image), 'control_paths': [str(image)], 'caption': 'Edit the image'}]}])
            process = models.build_config('edit', folder, folder, params, toolkit, ['a', 'b'])['config']['process'][0]
            self.assertEqual(process['model']['arch'], models.QWEN_21)
            self.assertEqual(process['model']['qtype'], 'convrot8')
            self.assertEqual(process['train']['timestep_type'], 'shift')
            self.assertFalse(process['train']['unload_text_encoder'])
            self.assertEqual(process['datasets'][0]['control_path'], ['a', 'b'])

    def test_download_list_includes_processor(self):
        names = ['model_index.json', 'processor/chat_template.jinja', 'transformer/model.safetensors', 'README.md']
        records = [dict(Path=name, Type='blob', Sha256=hashlib.sha256(b'x').hexdigest(), Size=1) for name in names]
        with tempfile.TemporaryDirectory() as folder, patch.object(model_downloads, '_catalog', return_value=records) as catalog:
            plan = model_downloads.preview(models.QWEN_21, folder)
            self.assertEqual({item['name'] for item in plan['files']}, set(names[:-1]))
            catalog.assert_called_once_with('Qwen/Qwen-Image-2.1')
