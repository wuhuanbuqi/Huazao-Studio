import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import captioner


SAMPLE_REGISTRY = """# LoRA Trigger Registry

最后更新：2026-10-26

| 品牌 | 拼音 | 已用编号 | 下一个编号 | 已分配车型 / 备注 |
|---|---|---|---|---|
| 法拉利 | FLL | 01, 02, 03 | 04 | 01 Roma、02 Purosangue、03 HC25 |
| 奥迪 | AD | 01 | 02 | 01 奥迪concept c |
"""


class CaptionerTests(unittest.TestCase):
    def test_parent_scan_and_per_folder_triggers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            a, b = root / 'one', root / 'two'
            a.mkdir(); b.mkdir()
            first, second = a / 'car.png', b / 'car.png'
            Image.new('RGB', (16, 16)).save(first)
            Image.new('RGB', (16, 16)).save(second)
            images = captioner.scan_folder(str(root))['images']
            self.assertEqual({item['group'] for item in images}, {str(a), str(b)})
            payload = {'folder': str(root), 'images': [str(first), str(second)],
                       'group_triggers': {str(a): 'ONE', str(b): 'TWO'}, 'engine': 'api'}
            with patch.object(captioner.glm_config, 'internal', return_value={'_key': 'key'}), \
                    patch.object(captioner, '_caption_with_api_vision', side_effect=lambda path, trigger, cfg: trigger + ', car'):
                job = captioner.start_job(payload)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    state = captioner.job_status(job['job_id'])
                    if state['state'] != 'running':
                        break
                    time.sleep(.02)
                self.assertEqual(state['state'], 'complete')
                self.assertEqual(state['results'][str(first)], 'ONE, car')
                self.assertEqual(state['results'][str(second)], 'TWO, car')
            payload['group_triggers'].pop(str(b))
            with self.assertRaises(ValueError):
                captioner.start_job(payload)

    def test_new_brand_initials_and_manual_override(self):
        with patch.object(captioner, 'load_registry', return_value={'rows': []}), \
                patch.object(captioner, 'unidecode', side_effect=lambda char: {'兔': 'Tu ', '子': 'Zi '}.get(char, char)):
            self.assertEqual(captioner.suggest_trigger('D', '兔子')['trigger'], 'DTZ01')
            self.assertEqual(captioner.suggest_trigger('D', '兔子', 'ABC')['trigger'], 'DABC01')

    def test_registry_parse_suggest_conflict_and_update(self):
        with tempfile.TemporaryDirectory() as folder:
            reg_file = Path(folder) / 'lora-registry.md'
            reg_file.write_text(SAMPLE_REGISTRY, encoding='utf-8')
            with patch.object(captioner, 'REGISTRY_PATH', reg_file):
                reg = captioner.load_registry()
                self.assertEqual(len(reg['rows']), 2)
                self.assertEqual(reg['brand_count'], 2)
                self.assertEqual(reg['total_cars'], 4)
                self.assertEqual(reg['rows'][0]['count'], 3)
                self.assertEqual(reg['rows'][0]['next_num'], 4)

                sug = captioner.suggest_trigger('S', '法拉利')
                self.assertEqual(sug['trigger'], 'SFLL04')
                self.assertFalse(sug['is_new_brand'])

                new_sug = captioner.suggest_trigger('J', '小米', 'XM')
                self.assertEqual(new_sug['trigger'], 'JXM01')
                self.assertTrue(new_sug['is_new_brand'])

                conflict = captioner.check_trigger('JFLL02')
                self.assertTrue(conflict['conflict'])
                ok = captioner.check_trigger('JFLL04')
                self.assertFalse(ok['conflict'])

                captioner.update_registry('法拉利', 'FLL', 4, 'F80', 'J')
                captioner.update_registry('小米', 'XM', 1, 'SU7 Ultra', 'J')
                text = reg_file.read_text(encoding='utf-8')
                self.assertIn('| 法拉利 | FLL | 01, 02, 03, 04 | 05 |', text)
                self.assertIn('| 小米 | XM | 01 | 02 | 01 SU7 Ultra（轿车/跑车） |', text)

    def test_clean_caption_strips_think_markdown_and_dedupes_trigger(self):
        raw = "<think>analyze angle</think>\n```text\n\"JFLL04, front three-quarter view of a red sports car\"\n```"
        self.assertEqual(captioner.clean_caption(raw, 'JFLL04'), 'JFLL04, front three-quarter view of a red sports car')
        self.assertEqual(
            captioner.clean_caption('side profile view on white studio floor', 'JXM01'),
            'JXM01, side profile view on white studio floor',
        )

    def test_scan_and_save_captions_with_path_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            ds = base / 'dataset'
            ds.mkdir()
            outside = base / 'outside.png'
            img1 = ds / 'car1.png'
            img2 = ds / 'car2.jpg'
            Image.new('RGB', (64, 48), (10, 20, 30)).save(img1)
            Image.new('RGB', (80, 60), (40, 50, 60)).save(img2)
            Image.new('RGB', (32, 32), (0, 0, 0)).save(outside)
            (ds / 'car1.txt').write_text('JXM01, existing caption\n', encoding='utf-8')

            scanned = captioner.scan_folder(str(ds))
            self.assertEqual(len(scanned['images']), 2)
            self.assertTrue(scanned['images'][0]['has_txt'])
            self.assertEqual(scanned['images'][0]['width'], 64)
            self.assertFalse(scanned['images'][1]['has_txt'])

            with self.assertRaises(ValueError):
                captioner.save_captions(str(ds), [{'path': str(outside), 'caption': 'bad'}])

            saved = captioner.save_captions(str(ds), [{'path': str(img2), 'caption': 'JXM01, rear view\nline2'}])
            self.assertEqual(saved['saved_count'], 1)
            self.assertEqual((ds / 'car2.txt').read_text(encoding='utf-8'), 'JXM01, rear view line2\n')

    def test_api_vision_job_sends_image_url_and_writes_results(self):
        with tempfile.TemporaryDirectory() as folder:
            ds = Path(folder).resolve()
            img1 = ds / '1.png'
            img2 = ds / '2.png'
            Image.new('RGB', (100, 80), (200, 10, 10)).save(img1)
            Image.new('RGB', (100, 80), (10, 200, 10)).save(img2)
            (ds / '1.txt').write_text('JXM01, keep existing\n', encoding='utf-8')

            seen_payloads = []

            def fake_call(base, key, path, payload=None, **kw):
                seen_payloads.append(payload)
                return {'choices': [{'message': {'content': 'JXM01, side view of a green sedan on white floor'}}]}

            with patch.object(captioner.glm_config, 'internal', return_value={
                'api_url': 'https://example.invalid/v1', 'model': 'glm-4v-flash', '_key': 'secret-key',
            }), patch.object(captioner.prompt_api, 'call', side_effect=fake_call):
                res = captioner.start_job({
                    'folder': str(ds),
                    'trigger': 'JXM01',
                    'engine': 'api',
                    'use_vision': True,
                    'skip_existing': True,
                    'auto_save': False,
                    'images': [str(img1), str(img2)],
                })
                self.assertEqual(res['total'], 1)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    st = captioner.job_status(res['job_id'])
                    if st['state'] != 'running':
                        break
                    time.sleep(0.02)
                self.assertEqual(st['state'], 'complete')
                self.assertEqual(st['results'][str(img2)], 'JXM01, side view of a green sedan on white floor')
                self.assertFalse((ds / '2.txt').exists())
                user_content = seen_payloads[0]['messages'][1]['content']
                self.assertEqual(user_content[0]['type'], 'image_url')
                self.assertTrue(user_content[0]['image_url']['url'].startswith('data:image/jpeg;base64,'))

    def test_local_dual_engine_orchestration(self):
        with tempfile.TemporaryDirectory() as folder:
            ds = Path(folder).resolve()
            img1 = ds / '1.png'
            Image.new('RGB', (64, 64), (10, 10, 200)).save(img1)

            class FakeSession:
                def __enter__(self):
                    return 'http://127.0.0.1:9999/v1'

                def __exit__(self, *args):
                    return False

            def fake_florence(fl_env, targets, on_item, cancelled):
                item = {'index': 0, 'path': str(img1), 'caption': 'Front view of a blue car with sharp LED headlights on white floor'}
                on_item(item)
                return {str(img1): item['caption']}

            def fake_qwen(base, key, path, payload=None, **kw):
                self.assertTrue(kw.get('local'))
                return {'choices': [{'message': {'content': 'front view of a blue car on a white studio floor'}}]}

            reg_file = ds / 'lora-registry.md'
            reg_file.write_text(SAMPLE_REGISTRY, encoding='utf-8')
            with patch.object(captioner, 'REGISTRY_PATH', reg_file), \
                    patch.object(captioner, '_find_florence_env', return_value={'comfy_root': ds, 'python': ds / 'py.exe'}), \
                    patch.object(captioner.local_prompt, 'MODEL', img1), \
                    patch.object(captioner.local_prompt, 'ENGINE', img1), \
                    patch.object(captioner, '_run_florence_batch', side_effect=fake_florence), \
                    patch.object(captioner.comfy_generation, '_prepare_local_gpu'), \
                    patch.object(captioner.local_prompt, 'session', return_value=FakeSession()), \
                    patch.object(captioner.prompt_api, 'call', side_effect=fake_qwen):
                res = captioner.start_job({
                    'folder': str(ds),
                    'trigger': 'JXM01',
                    'engine': 'local',
                    'skip_existing': False,
                    'auto_save': True,
                    'registry_update': {
                        'enabled': True,
                        'brand': '小米',
                        'pinyin': 'XM',
                        'number': 1,
                        'vehicle_type': 'J',
                        'dataset_name': 'SU7 Ultra',
                    },
                    'images': [str(img1)],
                })
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    st = captioner.job_status(res['job_id'])
                    if st['state'] != 'running':
                        break
                    time.sleep(0.02)
                self.assertEqual(st['state'], 'complete')
                self.assertEqual(st['results'][str(img1)], 'JXM01, front view of a blue car on a white studio floor')
                self.assertEqual((ds / '1.txt').read_text(encoding='utf-8'), 'JXM01, front view of a blue car on a white studio floor\n')
                self.assertIsNotNone(st['registry'])
                self.assertEqual(st['registry']['brand_count'], 3)
                self.assertEqual(st['registry']['total_cars'], 5)
                self.assertIn('| 小米 | XM | 01 | 02 | 01 SU7 Ultra（轿车/跑车） |', reg_file.read_text(encoding='utf-8'))

    def test_personal_registry_bootstrap_and_custom_prefix_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            reg_file = Path(folder) / 'runtime' / 'lora_registry.md'
            with patch.object(captioner, 'REGISTRY_PATH', reg_file):
                empty_reg = captioner.load_registry()
                self.assertEqual(empty_reg['rows'], [])
                self.assertEqual(empty_reg['brand_count'], 0)
                self.assertEqual(empty_reg['total_cars'], 0)

                empty_prefix = captioner.suggest_trigger('', '极氪', 'JK')
                self.assertEqual(empty_prefix['trigger'], '')
                self.assertIn('自定义车型前缀', empty_prefix['message'])

                sug1 = captioner.suggest_trigger('ev', '极氪', 'JK')
                self.assertEqual(sug1['trigger'], 'EVJK01')
                self.assertEqual(sug1['vehicle_type'], 'EV')

                reg1 = captioner.update_registry('极氪', 'JK', 1, '001 FR', 'EV', '纯电超跑')
                self.assertTrue(reg_file.is_file())
                self.assertEqual(reg1['brand_count'], 1)
                self.assertEqual(reg1['total_cars'], 1)

                conflict = captioner.check_trigger('EVJK01')
                self.assertTrue(conflict['conflict'])
                self.assertIn('EVJK02', conflict['message'])

                sug2 = captioner.suggest_trigger('P', '极氪')
                self.assertEqual(sug2['trigger'], 'PJK02')
                captioner.update_registry('极氪', 'JK', 2, '概念车', 'P')
                text = reg_file.read_text(encoding='utf-8')
                self.assertIn('| 极氪 | JK | 01, 02 | 03 | 01 001 FR（纯电超跑/EV）、02 概念车（前缀 P） |', text)

    def test_import_to_input_copies_sanitizes_and_syncs_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            src = base / 'external_cars'
            src.mkdir()
            img1 = src / 'a.png'
            img2 = src / 'b.jpg'
            Image.new('RGB', (40, 30), (10, 20, 30)).save(img1)
            Image.new('RGB', (50, 40), (40, 50, 60)).save(img2)
            (src / 'a.txt').write_text('JAD01, old caption\n', encoding='utf-8')

            input_root = base / 'input'
            with patch.object(captioner, 'INPUT_DIR', input_root):
                res = captioner.import_to_input(
                    str(src),
                    target_name='test:brand/01*',
                    items=[{'path': str(img2), 'caption': 'JAD01, fresh draft'}],
                )
                self.assertFalse(res['already_in_input'])
                self.assertEqual(res['target_name'], 'test_brand_01_')
                self.assertEqual(res['image_count'], 2)
                self.assertEqual(res['caption_count'], 2)
                dest = Path(res['target_dir'])
                self.assertEqual(dest.parent, input_root)
                self.assertEqual((dest / 'a.txt').read_text(encoding='utf-8'), 'JAD01, old caption\n')
                self.assertEqual((dest / 'b.txt').read_text(encoding='utf-8'), 'JAD01, fresh draft\n')

                sync_res = captioner.import_to_input(
                    str(dest),
                    items=[{'path': str(dest / 'a.png'), 'caption': 'JAD01, updated in place'}],
                )
                self.assertTrue(sync_res['already_in_input'])
                self.assertEqual((dest / 'a.txt').read_text(encoding='utf-8'), 'JAD01, updated in place\n')


if __name__ == '__main__':
    unittest.main()
