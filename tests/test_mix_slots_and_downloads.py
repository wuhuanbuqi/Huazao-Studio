import hashlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import comfy_generation as comfy
import flux_checkpoint
import mix_history
import model_downloads


class MixSlotTests(unittest.TestCase):
    def setUp(self):
        self.pool = ['A', 'B', 'C', 'D']
        self.mix = dict(pool=self.pool, count=3, mode='auto', prompt={'mode': 'off', 'variation': 3})
        self.data = dict(model='flux', mix=self.mix)
        catalog = patch.object(comfy, 'list_loras', return_value=[
            dict(id=name, mix_model='flux', mix_role='pool') for name in self.pool])
        catalog.start()
        self.addCleanup(catalog.stop)

    def test_pin_any_position_without_duplicate_draws(self):
        for index in range(3):
            slots = [None] * 3
            slots[index] = 'B'
            self.mix['slots'] = slots
            plan = comfy._prepare_mix(self.data)
            for _ in range(8):
                names = [item['id'] for item in comfy._mix_image(self.data, plan)['loras']]
                self.assertEqual(names[index], 'B')
                self.assertEqual(len(set(names)), 3)

    def test_history_and_legacy_defaults(self):
        self.assertEqual(comfy._prepare_mix(self.data)[-1], [None] * 3)
        self.mix['slots'] = [None, 'D', None]
        with tempfile.TemporaryDirectory() as folder, patch.object(mix_history, 'HISTORY', Path(folder) / 'mix.json'):
            mix_history.save(dict(self.data, enabled=True))
            self.assertEqual(mix_history.records()[0]['mix']['slots'], self.mix['slots'])
        for invalid in (['B', 'B', None], ['not-in-pool', None, None], [None]):
            self.mix['slots'] = invalid
            with self.assertRaises(ValueError):
                comfy._prepare_mix(self.data)

    def test_triggers_follow_the_draw_and_can_be_disabled(self):
        self.mix.update(count=1, slots=['B'], use_triggers=True)
        self.data['prompt'] = 'Bword, landscape'
        plan = comfy._prepare_mix(self.data)
        with patch.object(comfy, '_resolve_lora_path', side_effect=lambda name: name), \
             patch.object(comfy, 'library_trigger', side_effect=lambda name: name + 'word'):
            self.assertEqual(comfy._mix_image(self.data, plan)['prompt'], 'Bword, landscape')
            self.mix['slots'] = ['C']
            plan = comfy._prepare_mix(self.data)
            self.assertEqual(comfy._mix_image(self.data, plan)['prompt'], 'Cword, Bword, landscape')
            self.mix['use_triggers'] = False
            self.assertEqual(comfy._mix_image(self.data, plan)['prompt'], 'Bword, landscape')
        self.mix['use_triggers'] = True
        with tempfile.TemporaryDirectory() as folder, patch.object(mix_history, 'HISTORY', Path(folder) / 'mix.json'):
            self.assertTrue(mix_history.save(dict(self.data, enabled=True))['mix']['use_triggers'])


class ModelDownloadTests(unittest.TestCase):
    def test_configured_scan_finds_verified_file_in_nested_directory(self):
        contents = b'expected'
        checksum = hashlib.sha256(contents).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            root = base / 'save'
            root.mkdir()
            scan = base / 'model library'
            wrong = scan / 'config.json'
            correct = scan / 'archive' / 'model' / 'config.json'
            correct.parent.mkdir(parents=True)
            wrong.write_bytes(b'incorrec')
            correct.write_bytes(contents)
            catalog = [('https://example.invalid', root / 'vae' / 'config.json', len(contents), checksum)]
            with patch.object(model_downloads, '_files', return_value=catalog):
                initial = model_downloads.preview('flux', base, str(root))
                self.assertEqual(len(initial['files']), 1)
                plan = model_downloads.preview('flux', base, str(root), scan_folders=[str(scan), str(base / 'offline')])
                self.assertFalse(plan['files'])
                self.assertEqual(plan['reused'][0]['path'], str(correct))
                self.assertIn('offline', plan['scan_warnings'][0])
                self.assertEqual(list(root.iterdir()), [])
                with self.assertRaises(ValueError):
                    model_downloads.preview('flux', base, str(root), scan_folders=['relative'])

    def test_zimage_reuses_verified_single_file_not_same_size_impostor(self):
        def sha(value):
            return hashlib.sha256(value).hexdigest()

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            source = base / 'comfy'
            source.mkdir()
            local = source / 'z_image_base_bf16.safetensors'
            local.write_bytes(b'turbo')
            root = base / 'target'
            root.mkdir()
            records = [dict(Path='transformer/' + name, Type='blob', Sha256=sha(data), Size=len(data))
                       for name, data in [('diffusion_pytorch_model-1.safetensors', b'part1'),
                                          ('diffusion_pytorch_model.safetensors.index.json', b'index'),
                                          ('config.json', b'config')]]
            packed = ('diffusion_pytorch_model.safetensors', local.name, 5, sha(b'base!'), {sha(b'part1')})
            with patch.object(model_downloads, '_catalog', return_value=records), \
                    patch.object(model_downloads, '_ZIMAGE_PACKED', {'transformer': packed}), \
                    patch.object(model_downloads, '_zimage_sources', return_value=[source]), \
                    patch.object(model_downloads, 'urlopen', return_value=io.BytesIO(b'config')), \
                    patch.object(model_downloads, 'validate_model', return_value=[]):
                rejected = model_downloads.preview('zimage_base', base, str(root))
                self.assertEqual(len(rejected['files']), 3)
                self.assertFalse(rejected['reused'])
                local.write_bytes(b'base!')
                plan = model_downloads.preview('zimage_base', base, str(root))
                self.assertEqual([item['name'] for item in plan['files']], ['transformer/config.json'])
                self.assertEqual(plan['reused'][0]['path'], str(local))
                self.assertEqual(list(root.iterdir()), [])
                model_downloads.start('zimage_base', base, plan['token'])
                end = time.monotonic() + 3
                while model_downloads.status('zimage_base')['state'] in ('running', 'finalizing') and time.monotonic() < end:
                    time.sleep(.01)
                self.assertEqual(model_downloads.status('zimage_base')['state'], 'ready')
                self.assertEqual((root / 'transformer' / packed[0]).read_bytes(), local.read_bytes())

    def test_custom_destination_and_individual_download(self):
        data = b'fixture'
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / 'chosen model folder'
            root.mkdir()
            records = [dict(Path=name, Type='blob', Sha256=digest, Size=len(data))
                       for name in ('model_index.json', 'vae/config.json')]
            with patch.object(model_downloads, '_catalog', return_value=records), \
                    patch.object(model_downloads, 'urlopen', side_effect=lambda *a, **kw: io.BytesIO(data)), \
                    patch.object(model_downloads, 'validate_model', return_value=['missing VAE']):
                plan = model_downloads.preview('zimage_base', folder, str(root))
                self.assertEqual(plan['path'], str(root))
                with self.assertRaises(ValueError):
                    model_downloads.start('zimage_base', folder, plan['token'], '../unlisted.json')
                job = model_downloads.start('zimage_base', folder, plan['token'], 'model_index.json')
                self.assertEqual(job['total'], len(data))
                end = time.monotonic() + 3
                while model_downloads.status('zimage_base')['state'] in ('running', 'finalizing') and time.monotonic() < end:
                    time.sleep(.01)
                self.assertEqual(model_downloads.status('zimage_base')['state'], 'partial')
                self.assertEqual((root / 'model_index.json').read_bytes(), data)
                self.assertFalse((root / 'vae').exists())
                self.assertEqual([item['name'] for item in model_downloads.preview('zimage_base', folder, str(root))['files']],
                                 ['vae/config.json'])

    def test_preview_and_cancel_preserve_existing_files(self):
        data = b'fixture'
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / 'models' / 'downloads' / 'flux'
            root.mkdir(parents=True)
            existing = root / 'existing.json'
            existing.write_bytes(data)
            waiting = threading.Event()

            def fake_download(url, target, size, checksum, progress, cancelled):
                if target.name == 'second.json':
                    waiting.set()
                    end = time.monotonic() + 3
                    while not cancelled() and time.monotonic() < end:
                        time.sleep(.01)
                    if cancelled():
                        raise model_downloads.DownloadCancelled
                    raise RuntimeError('test timed out')
                target.write_bytes(data)
                progress(size)

            catalog = [('https://example.invalid', root / name, len(data), digest)
                       for name in ('existing.json', 'first.json', 'second.json')]
            with patch.object(model_downloads, '_files', return_value=catalog), patch.object(model_downloads, '_download', side_effect=fake_download):
                with self.assertRaises(ValueError):
                    model_downloads.start('flux', folder)
                plan = model_downloads.preview('flux', folder)
                self.assertEqual([file['name'] for file in plan['files']], ['first.json', 'second.json'])
                self.assertEqual(plan['total'], 2 * len(data))
                self.assertEqual(list(root.iterdir()), [existing])
                model_downloads.start('flux', folder, plan['token'])
                self.assertTrue(waiting.wait(3))
                model_downloads.cancel('flux')
                end = time.monotonic() + 3
                while model_downloads.status('flux')['state'] == 'cancelling' and time.monotonic() < end:
                    time.sleep(.01)
                self.assertEqual(model_downloads.status('flux')['state'], 'cancelled')
                self.assertEqual(list(root.iterdir()), [existing])
                self.assertEqual(existing.read_bytes(), data)
                self.assertEqual(list(root.parent.iterdir()), [root])

    def test_preset_rejects_arbitrary_repo_or_target_path(self):
        with self.assertRaises(ValueError):
            model_downloads.start('../other', '.')
        record = dict(Path='transformer/../../file.json', Type='blob', Sha256='0'*64, Size=1)
        with patch.object(model_downloads, '_catalog', return_value=[record]):
            with self.assertRaises(ValueError):
                list(model_downloads._files('flux', Path.cwd()))

    def test_download_checks_hash_before_publishing(self):
        data = b'fixture'
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'model.json'
            target.write_bytes(b'old')
            with patch.object(model_downloads, 'urlopen', return_value=io.BytesIO(data)):
                with self.assertRaises(ValueError):
                    model_downloads._download('https://example.invalid', target, len(data), '0'*64, lambda _: None)
            self.assertEqual(target.read_bytes(), b'old')
            self.assertEqual(list(root.iterdir()), [target])
            with patch.object(model_downloads, 'urlopen', return_value=io.BytesIO(data)):
                model_downloads._download('https://example.invalid', target, len(data), digest, lambda _: None)
            self.assertEqual(target.read_bytes(), data)


def _write_safetensors_header(path, tensors):
    header = json.dumps({
        key: {'shape': shape, 'dtype': dtype, 'data_offsets': [i, i + 1]}
        for i, (key, (shape, dtype)) in enumerate(tensors.items())
    }).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(len(tensors)))


class FluxAssetReuseTests(unittest.TestCase):
    def test_identify_flux_asset_distinguishes_components_and_rejects_incompatible(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vae = root / 'ae.safetensors'
            _write_safetensors_header(vae, {
                'decoder.conv_in.weight': ([512, 16, 3, 3], 'F32'),
                'encoder.conv_in.weight': ([128, 3, 3, 3], 'F32'),
                'decoder.conv_out.weight': ([3, 128, 3, 3], 'F32'),
                'encoder.conv_out.weight': ([32, 512, 3, 3], 'F32'),
            })
            self.assertEqual(flux_checkpoint.identify_flux_asset(vae), 'flux_vae')

            flux2_vae = root / 'flux2-vae.safetensors'
            _write_safetensors_header(flux2_vae, {
                'decoder.conv_in.weight': ([512, 16, 3, 3], 'F32'),
                'encoder.conv_in.weight': ([128, 3, 3, 3], 'F32'),
                'decoder.conv_out.weight': ([3, 128, 3, 3], 'F32'),
                'encoder.conv_out.weight': ([32, 512, 3, 3], 'F32'),
                'bn.running_mean': ([128], 'F32'),
            })
            self.assertIsNone(flux_checkpoint.identify_flux_asset(flux2_vae))

            clip_l = root / 'clip_l.safetensors'
            _write_safetensors_header(clip_l, {
                'text_model.embeddings.token_embedding.weight': ([49408, 768], 'F16'),
                'text_model.final_layer_norm.weight': ([768], 'F16'),
            })
            self.assertEqual(flux_checkpoint.identify_flux_asset(clip_l), 'clip_l')

            t5 = root / 't5xxl_fp16.safetensors'
            _write_safetensors_header(t5, {
                'shared.weight': ([32128, 4096], 'F16'),
                'encoder.block.0.layer.0.SelfAttention.q.weight': ([4096, 4096], 'F16'),
                'encoder.final_layer_norm.weight': ([4096], 'F16'),
            })
            self.assertEqual(flux_checkpoint.identify_flux_asset(t5), 't5xxl')

            dit = root / 'flux1-dev.safetensors'
            _write_safetensors_header(dit, {
                'img_in.weight': ([3072, 64], 'BF16'),
                'txt_in.weight': ([3072, 4096], 'BF16'),
                'guidance_in.in_layer.weight': ([3072, 256], 'BF16'),
                'final_layer.linear.weight': ([64, 3072], 'BF16'),
            })
            self.assertEqual(flux_checkpoint.identify_flux_asset(dit), 'flux_transformer')

            kontext = root / 'flux1-kontext-dev.safetensors'
            _write_safetensors_header(kontext, {
                'img_in.weight': ([3072, 64], 'BF16'),
                'txt_in.weight': ([3072, 4096], 'BF16'),
                'guidance_in.in_layer.weight': ([3072, 256], 'BF16'),
                'final_layer.linear.weight': ([64, 3072], 'BF16'),
            })
            self.assertIsNone(flux_checkpoint.identify_flux_asset(kontext))

            nunchaku = root / 'svdq-int4_r32-flux.1-dev.safetensors'
            _write_safetensors_header(nunchaku, {
                'img_in.weight': ([3072, 64], 'BF16'),
                'txt_in.weight': ([3072, 4096], 'BF16'),
                'guidance_in.in_layer.weight': ([3072, 256], 'BF16'),
                'final_layer.linear.weight': ([64, 3072], 'BF16'),
                'transformer_blocks.0.attn.qweight': ([3072, 3072], 'I8'),
            })
            self.assertIsNone(flux_checkpoint.identify_flux_asset(nunchaku))

            ckpt = root / 'flux1-dev-fp8.safetensors'
            _write_safetensors_header(ckpt, {
                'model.diffusion_model.img_in.weight': ([3072, 64], 'F8_E4M3'),
                'model.diffusion_model.txt_in.weight': ([3072, 4096], 'F8_E4M3'),
                'model.diffusion_model.guidance_in.in_layer.weight': ([3072, 256], 'F8_E4M3'),
                'model.diffusion_model.final_layer.linear.weight': ([64, 3072], 'F8_E4M3'),
                'vae.decoder.conv_in.weight': ([512, 16, 3, 3], 'F16'),
                'text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight': ([49408, 768], 'F16'),
                'text_encoders.t5xxl.transformer.shared.weight': ([32128, 4096], 'F16'),
            })
            self.assertEqual(flux_checkpoint.identify_flux_asset(ckpt), 'flux_checkpoint')

    def test_preview_reuses_flux_components_and_detects_direct_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            save_root = base / 'save'
            save_root.mkdir()
            scan_dir = base / 'comfy_models'
            _write_safetensors_header(scan_dir / 'vae' / 'ae.safetensors', {
                'decoder.conv_in.weight': ([512, 16, 3, 3], 'F32'),
                'encoder.conv_in.weight': ([128, 3, 3, 3], 'F32'),
                'decoder.conv_out.weight': ([3, 128, 3, 3], 'F32'),
                'encoder.conv_out.weight': ([32, 512, 3, 3], 'F32'),
            })
            _write_safetensors_header(scan_dir / 'clip' / 'clip_l.safetensors', {
                'text_model.embeddings.token_embedding.weight': ([49408, 768], 'F16'),
                'text_model.final_layer_norm.weight': ([768], 'F16'),
            })
            _write_safetensors_header(scan_dir / 'clip' / 't5xxl_fp16.safetensors', {
                'shared.weight': ([32128, 4096], 'F16'),
                'encoder.block.0.layer.0.SelfAttention.q.weight': ([4096, 4096], 'F16'),
                'encoder.final_layer_norm.weight': ([4096], 'F16'),
            })

            entries = [
                ('https://example.invalid/m', save_root / 'model_index.json', 10, '0' * 64),
                ('https://example.invalid/vc', save_root / 'vae' / 'config.json', 10, '1' * 64),
                ('https://example.invalid/vw', save_root / 'vae' / 'diffusion_pytorch_model.safetensors', 100, '2' * 64),
                ('https://example.invalid/cc', save_root / 'text_encoder' / 'config.json', 10, '3' * 64),
                ('https://example.invalid/cw', save_root / 'text_encoder' / 'model.safetensors', 100, '4' * 64),
                ('https://example.invalid/tc', save_root / 'text_encoder_2' / 'config.json', 10, '5' * 64),
                ('https://example.invalid/tw', save_root / 'text_encoder_2' / 'model-00001-of-00002.safetensors', 100, '6' * 64),
                ('https://example.invalid/fc', save_root / 'transformer' / 'config.json', 10, '7' * 64),
                ('https://example.invalid/fw', save_root / 'transformer' / 'diffusion_pytorch_model-00001-of-00003.safetensors', 100, '8' * 64),
            ]
            with patch.object(model_downloads, '_files', return_value=entries), \
                    patch.object(model_downloads, '_model_sources', return_value=[]):
                plan = model_downloads.preview('flux', base, str(save_root), scan_folders=[str(scan_dir)])
            self.assertIsNone(plan['direct_model'])
            self.assertEqual([item['name'] for item in plan['files']],
                             ['model_index.json', 'transformer/config.json', 'transformer/diffusion_pytorch_model-00001-of-00003.safetensors'])
            self.assertEqual(len(plan['reused']), 3)
            self.assertTrue(all(item.get('mode') == 'convert' for item in plan['reused']))

            ckpt = scan_dir / 'diffusion_models' / 'flux1-dev-fp8.safetensors'
            _write_safetensors_header(ckpt, {
                'model.diffusion_model.img_in.weight': ([3072, 64], 'F8_E4M3'),
                'model.diffusion_model.txt_in.weight': ([3072, 4096], 'F8_E4M3'),
                'model.diffusion_model.guidance_in.in_layer.weight': ([3072, 256], 'F8_E4M3'),
                'model.diffusion_model.final_layer.linear.weight': ([64, 3072], 'F8_E4M3'),
                'vae.decoder.conv_in.weight': ([512, 16, 3, 3], 'F16'),
                'text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight': ([49408, 768], 'F16'),
                'text_encoders.t5xxl.transformer.shared.weight': ([32128, 4096], 'F16'),
            })
            with patch.object(model_downloads, '_files', return_value=entries), \
                    patch.object(model_downloads, '_model_sources', return_value=[]):
                plan2 = model_downloads.preview('flux', base, str(save_root), scan_folders=[str(scan_dir)])
            self.assertEqual(plan2['direct_model']['path'], str(ckpt))
            self.assertEqual([item['name'] for item in plan2['files']], ['model_index.json'])
            self.assertEqual(len(plan2['reused']), 4)

    @unittest.skipUnless(
        Path(r'D:\AI\ComfyUI_Huazao_Lite\ComfyUI\models\vae\ae.safetensors').is_file()
        and Path(r'D:\AI\ComfyUI_Huazao_Lite\ComfyUI\models\clip\clip_l.safetensors').is_file(),
        'Requires local Lite ComfyUI ae.safetensors and clip_l.safetensors',
    )
    def test_export_flux_component_real_vae_and_clip_l(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            flux_checkpoint.export_flux_component(
                'vae', Path(r'D:\AI\ComfyUI_Huazao_Lite\ComfyUI\models\vae\ae.safetensors'), target,
            )
            flux_checkpoint.export_flux_component(
                'text_encoder', Path(r'D:\AI\ComfyUI_Huazao_Lite\ComfyUI\models\clip\clip_l.safetensors'), target,
            )
            self.assertTrue(model_downloads._component_ready(target / 'vae'))
            self.assertTrue(model_downloads._component_ready(target / 'text_encoder'))

    def test_download_status_reports_speed_and_phase_without_private_keys(self):
        payload = b'abcd' * 256
        digest = hashlib.sha256(payload).hexdigest()

        class SlowStream:
            def __init__(self, data):
                self._chunks = [data[:512], data[512:], b'']
                self._idx = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read1(self, _size):
                chunk = self._chunks[self._idx]
                self._idx += 1
                if chunk:
                    time.sleep(0.06)
                return chunk

            read = read1

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / 'save'
            root.mkdir()
            catalog = [('https://example.invalid/a.bin', root / 'vae' / 'a.bin', len(payload), digest)]
            observed = []
            with patch.object(model_downloads, '_files', return_value=catalog), \
                    patch.object(model_downloads, '_model_sources', return_value=[]), \
                    patch.object(model_downloads, 'urlopen', side_effect=lambda *a, **kw: SlowStream(payload)), \
                    patch.object(model_downloads, 'validate_model', return_value=[]):
                plan = model_downloads.preview('flux', folder, str(root))
                initial = model_downloads.start('flux', folder, plan['token'])
                self.assertEqual(initial['total_files'], 1)
                self.assertFalse(any(k.startswith('_') for k in initial))
                end = time.monotonic() + 3
                while time.monotonic() < end:
                    st = model_downloads.status('flux')
                    observed.append(st)
                    self.assertFalse(any(k.startswith('_') for k in st))
                    if st.get('state') not in ('running', 'finalizing'):
                        break
                    time.sleep(0.01)
                final = model_downloads.status('flux')
                self.assertEqual(final['state'], 'ready')
                self.assertEqual(final['phase'], 'ready')
                self.assertEqual(final['bytes'], len(payload))
                self.assertEqual(final['total'], len(payload))
                self.assertEqual(final['completed_files'], 1)
                self.assertEqual(final['total_files'], 1)
                self.assertEqual(final['speed_bps'], 0)
                self.assertEqual(final['current_file'], '')
                self.assertTrue(any(st.get('phase') == 'downloading' and st.get('current_file') == 'vae/a.bin' for st in observed))
                self.assertTrue(any(st.get('speed_bps', 0) > 0 for st in observed))
