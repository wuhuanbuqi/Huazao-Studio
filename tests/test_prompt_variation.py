import json
import threading
import unittest
from urllib.request import Request, urlopen
from unittest.mock import patch

from batch_web_server import StandaloneHTTPServer, StandaloneTrainerHandler
import comfy_generation as generation
import prompt_api
from prompt_presets import MODEL_PRESETS, PRESET_FILES, PRESET_MIGRATIONS, read_prompt


class PromptVariationTests(unittest.TestCase):
    def setUp(self):
        self.settings = {'provider': 'api', 'temperature': 0.9}

    def test_preset_names_and_migrations(self):
        self.assertEqual(len(PRESET_FILES), 5)
        self.assertEqual(MODEL_PRESETS, {
            'flux': 'FLUX · 文生图',
            'zimage': 'Z-Image Base · 文身图',
            'flux2_edit': 'FLUX.2 · 图片编辑',
            'qwen_edit': 'Qwen Image 2.1 · 图片编辑',
        })
        for name in PRESET_FILES:
            self.assertNotIn('（', name)
            self.assertTrue(read_prompt(name))
        for old, current in PRESET_MIGRATIONS.items():
            self.assertNotIn(old, PRESET_FILES)
            self.assertIn(current, PRESET_FILES)
        self.assertEqual(PRESET_MIGRATIONS['FLUX · 文生图（旧版）'], 'FLUX · 文生图')

    def test_manual_optimization_passes_temperature_and_guidance(self):
        with patch.object(prompt_api, 'optimize') as optimize:
            generation.glm_request('A tattoo design', settings=self.settings, variation=1)
        settings = optimize.call_args.args[1]
        self.assertEqual(settings['temperature'], 0.25)
        self.assertTrue(settings['rewrite_guidance'])
        self.assertNotIn('rewrite_guidance', self.settings)

    def test_batch_levels_and_mix_override(self):
        data = dict(optimization=True, optimization_mode='per_image', optimization_variation=2,
                    mix={'prompt': {'mode': 'once', 'variation': 5}})
        with patch.object(generation.glm_config, 'internal', return_value=self.settings):
            for plan, expected_mode, expected_temp in ((None, 'per_image', 0.4), ({}, 'once', 0.9)):
                settings, mode = generation._batch_optimization(data, plan)
                self.assertEqual(mode, expected_mode)
                self.assertEqual(settings['temperature'], expected_temp)
                self.assertTrue(settings['rewrite_guidance'])
            settings, _ = generation._batch_optimization({'optimization': True}, None)
            self.assertEqual(settings, self.settings)

    def test_invalid_variation_is_rejected(self):
        for level in (True, 0, 6, '3', 3.5):
            with self.subTest(level=level), self.assertRaises(ValueError):
                generation._rewrite_settings(self.settings, level)

    def test_optimize_endpoint_uses_requested_base_model(self):
        self.settings['preset'] = 'FLUX · 文生图（旧版）'
        with StandaloneHTTPServer(('127.0.0.1', 0), StandaloneTrainerHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f'http://127.0.0.1:{server.server_port}'
                with urlopen(base_url + '/api/prompt/capabilities', timeout=5) as response:
                    self.assertTrue(json.load(response)['model_prompt_presets'])
                with patch.object(generation.glm_config, 'internal', return_value=self.settings), \
                        patch.object(prompt_api, 'optimize', return_value={'success': True, 'text': 'Rewritten'}) as optimize:
                    for model, preset in MODEL_PRESETS.items():
                        with self.subTest(model=model):
                            request = Request(base_url + '/api/glm/optimize',
                                              json.dumps(dict(text='Test prompt', variation=2, model=model)).encode(),
                                              {'Content-Type': 'application/json'})
                            with urlopen(request, timeout=5) as response:
                                self.assertTrue(json.load(response)['success'])
                            self.assertEqual(optimize.call_args.args[1]['preset'], preset)
                            self.assertEqual(optimize.call_args.args[1]['temperature'], 0.4)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(self.settings['preset'], 'FLUX · 文生图（旧版）')

    def test_batch_preset_follows_model_including_mix(self):
        self.settings['preset'] = 'FLUX · 文生图（旧版）'
        with patch.object(generation.glm_config, 'internal', return_value=self.settings):
            for model, preset in MODEL_PRESETS.items():
                for plan in (None, {}):
                    with self.subTest(model=model, mix=plan is not None):
                        data = dict(model=model, optimization=True, optimization_mode='per_image',
                                    mix={'prompt': {'mode': 'once', 'variation': 3}})
                        settings, mode = generation._batch_optimization(data, plan)
                        self.assertEqual(settings['preset'], preset)
                        self.assertEqual(mode, 'per_image' if plan is None else 'once')
        self.assertEqual(self.settings['preset'], 'FLUX · 文生图（旧版）')

    def test_disabled_optimization_does_not_load_settings(self):
        with patch.object(generation.glm_config, 'internal') as config:
            self.assertEqual(generation._batch_optimization({'model': 'zimage'}, None), (None, 'once'))
            data = dict(model='flux', optimization=True, mix={'prompt': {'mode': 'off', 'variation': 3}})
            self.assertEqual(generation._batch_optimization(data, {}), (None, 'off'))
            config.assert_not_called()

    def test_manual_prompt_overrides_optimization_toggle(self):
        with patch.object(generation.glm_config, 'internal') as config:
            for opt in (True, False):
                for model in ('flux', 'zimage', 'qwen_edit'):
                    with self.subTest(optimization=opt, model=model):
                        data = dict(model=model, optimization=opt, manual_prompt='用户最终提示词')
                        self.assertEqual(generation._batch_optimization(data, None), (None, 'manual'))
            config.assert_not_called()
