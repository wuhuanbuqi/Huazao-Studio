import unittest
from pathlib import Path
from unittest.mock import patch

import comfy_generation as comfy


class ComfySelectAndVerifyTests(unittest.TestCase):
    def test_verify_requires_running_comfy(self):
        with patch.dict(comfy._startup_state, {'state': 'idle', 'message': 'idle'}), \
                patch.object(comfy, 'COMFY_ROOT', None):
            with self.assertRaises(ValueError):
                comfy.verify_comfy_features()

    def test_verify_static_mode_when_idle(self):
        if not comfy.COMFY_ROOT:
            self.skipTest('COMFY_ROOT not configured')
        with patch.dict(comfy._startup_state, {'state': 'idle', 'message': 'idle'}):
            report = comfy.verify_comfy_features()
        self.assertTrue(report['success'])
        self.assertEqual(report['mode'], 'static')
        self.assertEqual(report['features'][0]['id'], 'env')

    def test_verify_reports_missing_models_and_nodes_clearly(self):
        # Provide minimal nodes: Flux loader exists but missing model; ControlNet exists with no models; others missing
        nodes = {
            'NunchakuFluxDiTLoader': {'input': {'required': {'model_path': [['other.safetensors']]}}},
            'DualCLIPLoader': {'input': {'required': {'clip_name1': [['t5xxl_fp16.safetensors']], 'clip_name2': [['clip_l.safetensors']]}}},
            'VAELoader': {'input': {'required': {'vae_name': [['ae.safetensors']]}}},
            'CLIPTextEncode': {}, 'ConditioningZeroOut': {}, 'EmptyLatentImage': {}, 'KSampler': {}, 'VAEDecode': {}, 'SaveImage': {},
            'ControlNetLoader': {'input': {'required': {'control_net_name': [[]]}}},
            'ControlNetApplyAdvanced': {},
            'LineArtPreprocessor': {},
            'DepthAnythingV2Preprocessor': {},
        }
        with patch.dict(comfy._startup_state, {'state': 'ready', 'message': 'ready'}), \
                patch.object(comfy, 'request', return_value=nodes):
            report = comfy.verify_comfy_features()

        self.assertTrue(report['success'])
        by_id = {f['id']: f for f in report['features']}
        self.assertEqual(report['summary']['total'], 9)

        # FLUX.1 should report the exact missing DiT model and directory
        self.assertEqual(by_id['flux']['status'], 'error')
        self.assertEqual(by_id['flux']['missing_nodes'], [])
        self.assertTrue(any(m['file'] == 'svdq-int4_r32-flux.1-dev.safetensors' and m['dir'] == 'models/diffusion_models'
                            for m in by_id['flux']['missing_models']))

        # ControlNet should report missing ControlNet model in models/controlnet and missing preprocessors
        self.assertEqual(by_id['controlnet']['status'], 'error')
        self.assertTrue(any(m['dir'] == 'models/controlnet' for m in by_id['controlnet']['missing_models']))
        self.assertTrue(any('AnyLine' in n for n in by_id['controlnet']['missing_nodes']))

        # Z-Image should report missing UNETLoader etc.
        self.assertEqual(by_id['zimage']['status'], 'error')
        self.assertIn('UNETLoader', by_id['zimage']['missing_nodes'])

    def test_verify_marks_all_ok_when_assets_present(self):
        # Build a mock /object_info containing every node and model referenced across all workflows
        all_workflows = (
            'flux_txt2img.json', 'zimage_txt2img.json', 'flux2_edit.json', 'qwen_edit.json',
            'model.json', 'ttp.json', 'seedvr2.json', 'ttp_qwen.json',
        )
        nodes = {}
        for wf in all_workflows:
            graph = comfy._load_workflow(wf)
            for node in graph.values():
                cls = node['class_type']
                entry = nodes.setdefault(cls, {'input': {'required': {}}})
                for (target_cls, field) in comfy._MODEL_FIELD_DIRS:
                    if cls == target_cls and field in node.get('inputs', {}):
                        choices = entry['input']['required'].setdefault(field, [[]])[0]
                        val = node['inputs'][field]
                        if val not in choices:
                            choices.append(val)
        nodes['ControlNetLoader'] = {'input': {'required': {'control_net_name': [['flux-union-2.0.safetensors']]}}}
        nodes['ControlNetApplyAdvanced'] = {}
        for spec in comfy.CONTROLNET_PREPROCESSORS.values():
            nodes[spec['class_type']] = {}
        nodes['SeedVR2LoadDiTModel'] = {'input': {'required': {'model': [['seed_dit.safetensors']]}}}
        nodes['SeedVR2LoadVAEModel'] = {'input': {'required': {'model': [['seed_vae.safetensors']]}}}

        def fake_request(path, *args, **kwargs):
            if path == '/object_info':
                return nodes
            if path == '/models/seedvr2':
                return ['seed_dit.safetensors', 'seed_vae.safetensors']
            return {}

        with patch.dict(comfy._startup_state, {'state': 'ready', 'message': 'ready'}), \
                patch.object(comfy, 'request', side_effect=fake_request):
            report = comfy.verify_comfy_features()

        self.assertEqual(report['summary']['error'], 0)
        self.assertEqual(report['summary']['warn'], 0)
        self.assertEqual(report['summary']['ok'], report['summary']['total'])

    def test_list_comfy_installations_deduplicates_paths(self):
        root_a = Path('D:/AI/ComfyA')
        root_b = Path('D:/AI/ComfyB')
        with patch.object(comfy, 'COMFY_ROOT', root_a), \
                patch.object(comfy.machine_paths, 'configured_comfy_root', return_value=root_a), \
                patch.object(comfy.machine_paths, 'discover_comfy_roots', return_value=[root_b, root_a]), \
                patch.object(comfy.machine_paths, 'is_comfy_root', return_value=True):
            result = comfy.list_comfy_installations()
        self.assertTrue(result['success'])
        self.assertEqual(len(result['installations']), 2)

    def test_stop_comfy_rejects_active_batch(self):
        with patch.object(comfy, '_active_batch', 'job-1'), \
                patch.object(comfy, 'training_active', return_value=False), \
                patch.object(comfy, '_managed_comfy', object()), \
                patch.object(comfy, '_start_lock'):
            with self.assertRaisesRegex(RuntimeError, '生图任务正在运行'):
                comfy.stop_comfy()

    def test_stop_comfy_stops_managed_process_and_preserves_selected_root(self):
        from unittest.mock import MagicMock

        process = MagicMock()
        process.poll.return_value = None
        process.wait.return_value = 0
        root = Path('D:/AI/ComfyA')
        with patch.object(comfy, '_active_batch', None), \
                patch.object(comfy, 'training_active', return_value=False), \
                patch.object(comfy, '_managed_comfy', process), \
                patch.object(comfy, 'COMFY_ROOT', root), \
                patch.object(comfy, '_start_lock'), \
                patch.object(comfy, '_comfy_lifetime_lock'), \
                patch.object(comfy, '_comfy_lifetime') as lifetime, \
                patch.object(comfy, 'request', return_value={'queue_running': [], 'queue_pending': []}):
            result = comfy.stop_comfy()
            self.assertEqual(comfy.COMFY_ROOT, root)
            self.assertIsNone(comfy._managed_comfy)

        self.assertTrue(result['success'])
        self.assertIn('设置', result['message'])
        lifetime.close.assert_called_once()
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=8)
        self.assertIsInstance(comfy._comfy_lifetime, comfy.ExitStack)


if __name__ == '__main__':
    unittest.main()
