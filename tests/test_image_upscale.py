import unittest
from unittest.mock import patch

import image_upscale as upscale


class UpscaleTests(unittest.TestCase):
    def test_workflows_save_png_and_use_expected_nodes(self):
        for method in upscale.METHODS:
            with self.subTest(method=method):
                graph = upscale.build_graph(method, 'model', 'input.png', (1280, 720), 'vae')
                self.assertEqual(graph['save']['inputs']['filename_prefix'], upscale.PREFIX)
                self.assertEqual(graph['save']['inputs']['images'], ['final_size', 0])
                self.assertEqual(graph['load']['inputs']['image'], 'input.png')
                self.assertEqual(graph['final_size']['inputs']['width'], 1280)
                if method == 'ttp':
                    self.assertEqual(graph['assemble']['inputs']['positions'], ['tiles', 1])
                    self.assertEqual(graph['redraw']['class_type'], 'SamplerCustomAdvanced')
                    self.assertEqual(graph['scheduler']['inputs']['steps'], 4)
                    self.assertEqual(graph['text_encode']['inputs']['text'], ['caption_join', 0])
                if method == 'seedvr2':
                    self.assertEqual(graph['seedvr2']['inputs']['image'], ['reduce_tiles', 0])
                    self.assertEqual(graph['assemble']['inputs']['tiles'], ['fit_tiles', 0])
                    self.assertEqual(graph['seedvr2']['inputs']['batch_size'], 1)
                    self.assertEqual(graph['canvas']['inputs']['width'], 1280)
                    self.assertEqual(graph['dit']['inputs']['model'], 'model')
                    self.assertEqual(graph['vae']['inputs']['model'], 'vae')
                elif method == 'ttp_qwen':
                    self.assertEqual(graph['canvas']['inputs']['width'], 1280)
                    self.assertEqual(graph['assemble']['inputs']['positions'], ['tiles', 1])
                    self.assertEqual(graph['condition']['inputs']['images.image_1'], ['snap_tile', 0])
                    self.assertEqual(graph['sample']['inputs']['latent_image'], ['condition', 2])
                    self.assertEqual(graph['sample']['inputs']['steps'], 8)
                    self.assertEqual(graph['model']['inputs']['unet_name'], 'qwen_image_2.1_int8_convrot.safetensors')
                else:
                    self.assertEqual(graph['model']['inputs']['model_name'], 'model')

    def test_ttp_qwen_detects_fixed_weights(self):
        graph = upscale._workflow('ttp_qwen')
        nodes = {node['class_type']: {} for node in graph.values()}
        for node_id, field in [('model', 'unet_name'), ('clip', 'clip_name'), ('vae', 'vae_name'), ('consistency', 'lora_name')]:
            node = graph[node_id]
            nodes[node['class_type']] = {'input': {'required': {field: [[node['inputs'][field]]]}}}
        nodes['LoraLoaderModelOnly']['input']['required']['lora_name'][0].append(upscale.QWEN_TURBO)
        with patch.object(upscale.comfy, 'request', return_value=nodes):
            entry = upscale.options()['methods']['ttp_qwen']
            self.assertEqual(entry['models'], [entry['default']])
            self.assertEqual(entry['error'], '')
            nodes['LoraLoaderModelOnly'] = {}
            self.assertIn(graph['consistency']['inputs']['lora_name'], upscale.options()['methods']['ttp_qwen']['error'])

    def test_qwen_controls_and_turbo(self):
        settings = {'tiles_x': 2, 'tiles_y': 4, 'prompt': '保留原图细节'}
        graph = upscale.build_graph('ttp_qwen', 'model', 'input.png', (3000, 2000), qwen_settings=settings)
        self.assertEqual(graph['tile_size']['inputs']['width_factor'], 2)
        self.assertEqual(graph['tile_size']['inputs']['height_factor'], 4)
        self.assertEqual(graph['condition']['inputs']['prompt'], settings['prompt'])
        self.assertEqual(graph['turbo']['inputs']['strength_model'], 0.5)
        self.assertEqual(graph['cache']['inputs']['model'], ['turbo', 0])
        self.assertEqual(upscale.target_size((1200, 800), 3000, custom=True), (3000, 2000))
        with self.assertRaises(ValueError):
            upscale.target_size((1200, 800), 8193, custom=True)

    def test_seed_options_exclude_downloadable_but_uninstalled_weights(self):
        nodes = {node['class_type']: {} for method in ('model', 'seedvr2')
                 for node in upscale._workflow(method).values()}
        for node, field, choices in (
            ('UpscaleModelLoader', 'model_name', [['4x.pth']]),
            ('SeedVR2LoadDiTModel', 'model', ['COMBO', {'options': ['installed', 'remote']}]),
            ('SeedVR2LoadVAEModel', 'model', [['vae']]),
        ):
            nodes[node] = {'input': {'required': {field: choices}}}
        with patch.object(upscale.comfy, 'request', side_effect=[nodes, ['installed', 'vae']]):
            data = upscale.options()
        self.assertEqual(data['methods']['seedvr2']['models'], ['installed'])
        self.assertEqual(data['methods']['model']['models'], ['4x.pth'])
        self.assertIn('缺少 ComfyUI 节点', data['methods']['ttp']['error'])

    def test_ttp_checks_fixed_workflow_assets(self):
        graph = upscale._workflow('ttp')
        nodes = {node['class_type']: {} for node in graph.values()}
        with patch.object(upscale.comfy, 'request', return_value=nodes):
            data = upscale.options()
        self.assertIn('svdq-int4_r32-flux.1-dev.safetensors', data['methods']['ttp']['error'])
        self.assertIn('t5xxl_fp16.safetensors', data['methods']['ttp']['error'])

    def test_submit_uses_converted_graph(self):
        available = {'methods': {'model': {'models': ['4x.pth'], 'error': ''}}, 'vae': ''}
        with patch.object(upscale, '_image_size', return_value=(640, 480)), \
                patch.object(upscale, 'options', return_value=available), \
                patch.object(upscale.comfy, 'training_active', return_value=False), \
                patch.object(upscale.comfy, 'upload_edit_image', return_value={'name': 'uploaded.png'}), \
                patch.object(upscale.comfy, 'request', side_effect=[{}, {'prompt_id': 'test'}]) as request:
            self.assertEqual(upscale.submit({'method': 'model', 'model': '4x.pth', 'size': 2048})['prompt_id'], 'test')
        endpoint, payload = request.call_args.args
        self.assertEqual(endpoint, '/prompt')
        self.assertEqual(payload['prompt']['load']['inputs']['image'], 'uploaded.png')
        self.assertEqual(payload['prompt']['final_size']['inputs']['width'], 2048)

    def test_output_size_limits(self):
        self.assertEqual(upscale.target_size((1200, 800), 2048), (2048, 1365))
        self.assertEqual(upscale.target_size((512, 768), 4096), (2731, 4096))
        for size, value in [((2048, 1024), 2048), ((3000, 3000), 4), ((4096, 2048), 4096)]:
            with self.assertRaises(ValueError):
                upscale.target_size(size, value)

    def test_ttp_submission_uses_selected_controls(self):
        controls = {'sampler': {'choices': ['euler', 'euler_ancestral'], 'default': 'euler_ancestral'},
                    'scheduler': {'choices': ['normal', 'kl_optimal'], 'default': 'kl_optimal'}, 'denoise': 0.4}
        available = {'methods': {'ttp': {'models': ['4x.pth'], 'error': '', 'controls': controls}}, 'vae': ''}
        data = {'method': 'ttp', 'model': '4x.pth', 'size': 4096, 'sampler': 'euler', 'scheduler': 'normal', 'denoise': 0.65}
        with patch.object(upscale, '_image_size', return_value=(640, 480)), \
                patch.object(upscale, 'options', return_value=available), \
                patch.object(upscale.comfy, 'training_active', return_value=False), \
                patch.object(upscale.comfy, 'upload_edit_image', return_value={'name': 'uploaded.png'}) as upload, \
                patch.object(upscale.comfy, 'request', side_effect=[{}, {'prompt_id': 'test'}]) as request:
            for invalid in ({'sampler': 'invalid'}, {'scheduler': 'invalid'}, {'denoise': 1.01}, {'denoise': float('nan')}):
                with self.assertRaises(ValueError):
                    upscale.submit(data | invalid)
            upload.assert_not_called()
            upscale.submit(data)
        graph = request.call_args.args[1]['prompt']
        self.assertEqual(graph['sampler']['inputs']['sampler_name'], 'euler')
        self.assertEqual(graph['scheduler']['inputs']['scheduler'], 'normal')
        self.assertEqual(graph['scheduler']['inputs']['denoise'], 0.65)
        self.assertEqual(graph['final_size']['inputs']['height'], 3072)

    def test_active_training_prevents_submitting_to_comfyui(self):
        with patch.object(upscale, '_image_size', return_value=(640, 480)), \
                patch.object(upscale.comfy, 'training_active', return_value=True), \
                patch.object(upscale.comfy, 'request') as request:
            with self.assertRaises(RuntimeError):
                upscale.submit({'method': 'model', 'model': '4x.pth', 'size': 2048})
        request.assert_not_called()
