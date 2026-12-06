import unittest
from pathlib import Path
from unittest.mock import patch

import comfy_generation as comfy
import image_upscale as upscale


class ControlNetTests(unittest.TestCase):
    def setUp(self):
        self.image = 'huazao_edit_' + 'c' * 32 + '.png'
        self.base_payload = dict(
            model='flux',
            mode='generate',
            prompt='a concept car',
            width=1024,
            height=768,
            steps=12,
            cfg=1.0,
            sampler='euler',
            scheduler='normal',
            seed=123,
        )

    def test_workflows_merged_into_single_directory(self):
        root = Path(comfy.__file__).resolve().parent / 'workflows'
        self.assertEqual(comfy.WORKFLOW_DIR, root)
        self.assertEqual(upscale.WORKFLOW_DIR, root)
        self.assertFalse((root / 'generation').exists())
        self.assertFalse((root / 'upscale').exists())
        expected = {
            'flux_txt2img.json', 'flux_img2img.json',
            'zimage_txt2img.json', 'zimage_img2img.json',
            'flux2_edit.json', 'qwen_edit.json',
            'controlnet_preprocess.json',
            'model.json', 'ttp.json', 'seedvr2.json', 'ttp_qwen.json',
        }
        actual = {p.name for p in root.glob('*.json')}
        self.assertTrue(expected.issubset(actual))

    @patch.object(comfy, 'sampler_options', return_value={'samplers': ['euler'], 'schedulers': ['normal']})
    @patch.object(comfy, 'list_loras', return_value=[])
    @patch.object(comfy, '_controlnet_models', return_value=['flux-union.safetensors'])
    def test_all_preprocessors_wire_into_graph(self, _cn_models, _loras, _samplers):
        for key, spec in comfy.CONTROLNET_PREPROCESSORS.items():
            with self.subTest(preprocessor=key):
                cn = dict(
                    enabled=True,
                    type=spec['type'],
                    preprocessor=key,
                    model='flux-union.safetensors',
                    image=self.image,
                    weight=0.85,
                    start=0.1,
                    end=0.9,
                )
                graph, count, seed = comfy.build_graph(dict(self.base_payload, controlnet=cn))
                self.assertEqual((count, seed), (1, 123))
                self.assertEqual(graph['cn_image']['inputs']['image'], self.image)
                self.assertEqual(graph['cn_preprocess']['class_type'], spec['class_type'])
                self.assertEqual(graph['cn_preprocess']['inputs']['image'], ['cn_image', 0])
                self.assertEqual(graph['cn_loader']['inputs']['control_net_name'], 'flux-union.safetensors')
                self.assertEqual(graph['cn_apply']['inputs']['image'], ['cn_preprocess', 0])
                self.assertEqual(graph['cn_apply']['inputs']['strength'], 0.85)
                self.assertEqual(graph['cn_apply']['inputs']['start_percent'], 0.1)
                self.assertEqual(graph['cn_apply']['inputs']['end_percent'], 0.9)
                self.assertEqual(graph['sample']['inputs']['positive'], ['cn_apply', 0])
                self.assertEqual(graph['sample']['inputs']['negative'], ['cn_apply', 1])

    @patch.object(comfy, 'sampler_options', return_value={'samplers': ['euler'], 'schedulers': ['normal']})
    @patch.object(comfy, 'list_loras', return_value=[])
    @patch.object(comfy, '_controlnet_models', return_value=['flux-union.safetensors'])
    def test_validation_rejects_invalid_controlnet_inputs(self, _cn_models, _loras, _samplers):
        valid_cn = dict(enabled=True, type='lineart', preprocessor='lineart_anyline',
                        model='flux-union.safetensors', image=self.image, weight=0.8, start=0.0, end=1.0)
        for bad in (
            dict(self.base_payload, controlnet=True),
            dict(self.base_payload, mode='img2img', source_image=self.image, controlnet=valid_cn),
            dict(self.base_payload, model='zimage', controlnet=valid_cn),
            dict(self.base_payload, controlnet=valid_cn | {'image': '../bad.png'}),
            dict(self.base_payload, controlnet=valid_cn | {'model': 'missing.safetensors'}),
            dict(self.base_payload, controlnet=valid_cn | {'preprocessor': 'unknown_pre'}),
            dict(self.base_payload, controlnet=valid_cn | {'start': 0.8, 'end': 0.2}),
            dict(self.base_payload, controlnet=valid_cn | {'weight': 2.5}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                comfy.build_graph(bad)

    def test_controlnet_options_and_preprocess(self):
        nodes = {
            'ControlNetLoader': {'input': {'required': {'control_net_name': [['cn_a.safetensors']]}}},
            'LineArtPreprocessor': {},
            'AnyLineArtPreprocessor_aux': {},
        }
        with patch.object(comfy, 'request', return_value=nodes):
            opts = comfy.controlnet_options()
        self.assertTrue(opts['success'])
        self.assertEqual(opts['models'], ['cn_a.safetensors'])
        self.assertTrue(opts['preprocessors']['lineart_realistic']['available'])
        self.assertTrue(opts['preprocessors']['lineart_anyline']['available'])
        self.assertFalse(opts['preprocessors']['lineart_standard']['available'])

        with patch.object(comfy, 'training_active', return_value=False), \
                patch.object(comfy, 'ensure_comfy_running'), \
                patch.object(comfy, 'submit_graph', return_value={'prompt_id': 'p1'}) as submit, \
                patch.object(comfy, 'history', return_value={'state': 'complete', 'images': ['http://127.0.0.1:8188/view?filename=out.png']}):
            result = comfy.controlnet_preprocess({'image': self.image, 'type': 'lineart', 'preprocessor': 'lineart_standard', 'resolution': 768})
        self.assertTrue(result['success'])
        self.assertEqual(result['preprocessor'], 'lineart_standard')
        self.assertIn('out.png', result['image'])
        submitted_graph = submit.call_args.args[0]
        self.assertEqual(submitted_graph['preprocess']['class_type'], 'LineartStandardPreprocessor')
        self.assertEqual(submitted_graph['preprocess']['inputs']['resolution'], 768)


if __name__ == '__main__':
    unittest.main()
