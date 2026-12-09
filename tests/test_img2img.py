import unittest
from unittest.mock import patch

import comfy_generation as comfy


class ImageToImageTests(unittest.TestCase):
    def setUp(self):
        self.payload = dict(prompt='test', width=768, height=1024, mode='img2img',
                            source_image='huazao_edit_' + 'a' * 32 + '.png', denoise=0.55)

    @patch.object(comfy, '_controlnet_models', return_value=['control.safetensors'])
    @patch.object(comfy, 'sampler_options', return_value={'samplers': ['euler'], 'schedulers': ['normal']})
    @patch.object(comfy, 'list_loras', return_value=[])
    def test_controlnet_accepts_arbitrary_dimensions_and_preserves_output_size(self, _loras, _samplers, _models):
        controlnet = {'image': 'huazao_edit_' + 'a' * 32 + '.png', 'model': 'control.safetensors',
                      'skip_preprocess': True}
        graph, _, _ = comfy.build_graph(dict(model='flux', prompt='test', width=1001, height=777,
                                            controlnet=controlnet))
        self.assertEqual((graph['latent']['inputs']['width'], graph['latent']['inputs']['height']), (1008, 784))
        self.assertEqual((graph['final_size']['inputs']['width'], graph['final_size']['inputs']['height']), (1001, 777))
        self.assertEqual(graph['final_size']['inputs']['image'], ['decode', 0])
        self.assertEqual(graph['save']['inputs']['images'], ['final_size', 0])
        self.assertEqual(graph['sample']['inputs']['positive'], ['cn_apply', 0])

        graph, _, _ = comfy.build_graph(dict(model='flux', prompt='test', width=1001, height=777,
                                             controlnet={'enabled': False}))
        self.assertEqual(graph['save']['inputs']['images'], ['final_size', 0])
        graph, _, _ = comfy.build_graph(dict(self.payload, model='flux', width=1001, height=777))
        self.assertEqual((graph['source_size']['inputs']['width'], graph['source_size']['inputs']['height']), (1008, 784))
        self.assertEqual((graph['final_size']['inputs']['width'], graph['final_size']['inputs']['height']), (1001, 777))

    @patch.object(comfy, 'sampler_options', return_value={'samplers': ['euler'], 'schedulers': ['normal']})
    @patch.object(comfy, 'list_loras', return_value=[])
    def test_image_modes_encode_source_instead_of_blank_latent(self, _loras, _samplers):
        for model in ('flux', 'zimage'):
            with self.subTest(model=model):
                graph, _, _ = comfy.build_graph(dict(self.payload, model=model))
                self.assertEqual(graph['source']['inputs']['image'], self.payload['source_image'])
                self.assertEqual(graph['source_size']['inputs']['width'], 768)
                self.assertEqual(graph['latent']['class_type'], 'VAEEncode')
                self.assertEqual(graph['latent']['inputs']['pixels'], ['source_size', 0])
                self.assertEqual(graph['sample']['inputs']['latent_image'], ['latent', 0])
                self.assertEqual(graph['sample']['inputs']['denoise'], 0.55)
                text_graph, _, _ = comfy.build_graph(dict(self.payload, model=model, mode='generate'))
                self.assertIn(text_graph['latent']['class_type'], ('EmptyLatentImage', 'EmptySD3LatentImage'))
                self.assertEqual(text_graph['sample']['inputs']['denoise'], 1.0)

    def test_rejects_bad_source_and_strength(self):
        for fields in ({'source_image': '../image.png'}, {'denoise': 1.01}, {'denoise': float('nan')}, {'model': 'flux2_edit'}, {'model': 'qwen_edit'}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                comfy.build_graph(dict(self.payload, model='flux') | fields)

    @patch.object(comfy, 'sampler_options', return_value={'samplers': ['euler'], 'schedulers': ['simple']})
    @patch.object(comfy, 'list_loras', return_value=[])
    def test_qwen_edit_uses_zero_offset_workflow(self, _loras, _samplers):
        image = 'huazao_edit_' + 'b' * 32 + '.png'
        graph, count, seed = comfy.build_graph(dict(model='qwen_edit', edit_image=image, prompt='change color',
                                                     width=768, height=1024, steps=8, cfg=1,
                                                     sampler='euler', scheduler='simple', seed=42))
        self.assertEqual((count, seed), (1, 42))
        self.assertEqual(graph['load']['inputs']['image'], image)
        self.assertEqual(graph['condition']['inputs']['prompt'], 'change color')
        self.assertEqual(graph['canvas']['inputs']['width'], 768)
        self.assertEqual(graph['final_size']['inputs']['height'], 1024)
        self.assertEqual(graph['sample']['inputs']['steps'], 8)
        self.assertEqual(graph['turbo']['inputs']['model'], ['consistency', 0])
        self.assertEqual(graph['turbo']['inputs']['strength_model'], 0.5)
        self.assertIn('qwen_image_2.1_turbo_lora', graph['turbo']['inputs']['lora_name'])
        self.assertEqual(graph['cache']['inputs']['model'], ['turbo', 0])
        self.assertEqual(graph['save']['inputs']['images'], ['final_size', 0])
