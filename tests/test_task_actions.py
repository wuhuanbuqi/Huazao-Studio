import threading
import time
import unittest
from unittest.mock import patch, call

import batch_web_server as server
import comfy_generation as comfy


class TaskActionTests(unittest.TestCase):
    def test_comfy_stop_only_sends_target_id(self):
        with patch.object(comfy, 'request') as request:
            comfy.stop_comfy_prompt('target')
            self.assertEqual(request.call_args_list, [call('/queue', {'delete': ['target']}),
                                                      call('/interrupt', {'prompt_id': 'target'})])
            with self.assertRaises(ValueError):
                comfy.stop_comfy_prompt('')

    def test_node_events_use_prompt_id_and_real_node(self):
        with patch.dict(comfy._node_jobs, {'target': {'graph': {'sample': {'class_type': 'KSampler'}}}}):
            for pid in ('unrelated', 'target'):
                comfy._apply_node_event({'type': 'executing', 'data': {'prompt_id': pid, 'node': 'sample'}})
                self.assertEqual(bool(comfy.node_phase('target')), pid == 'target')
            comfy._apply_node_event({'type': 'progress', 'data': {'prompt_id': 'target', 'value': 2, 'max': 8}})
            self.assertTrue(comfy.node_phase('target').endswith('KSampler 2/8'))
            comfy._apply_node_event({'type': 'execution_interrupted', 'data': {'prompt_id': 'target'}})
            self.assertEqual(comfy.node_phase('target'), '')

    def test_manual_prompt_always_uses_manual_mode(self):
        data = {'optimization': True, 'manual_prompt': 'edited', 'mix': {'prompt': {'mode': 'off', 'variation': 3}}}
        with patch.object(comfy.glm_config, 'internal', side_effect=AssertionError('unexpected settings load')):
            self.assertEqual(comfy._batch_optimization(data, None), (None, 'manual'))
            self.assertEqual(comfy._batch_optimization(data, object()), (None, 'manual'))
            self.assertEqual(comfy._batch_optimization(data | {'optimization': False}, None), (None, 'manual'))

    def test_batch_current_vs_remaining_during_submit(self):
        for mode, completed in [('current', 0), ('remaining', 1)]:
            with self.subTest(mode=mode):
                entered, proceed = threading.Event(), threading.Event()

                def submit(data):
                    self.assertEqual(data['prompt'], 'edited prompt')
                    entered.set()
                    proceed.wait(3)
                    return {'prompt_id': 'target'}

                reports = [{'state': 'running'}, {'state': 'cancelled'}] if mode == 'current' else [{'state': 'complete', 'images': ['image']}]
                with patch.object(comfy, 'ensure_comfy_running'), patch.object(comfy, 'build_graph'), \
                        patch.object(comfy, 'submit', side_effect=submit) as sender, \
                        patch.object(comfy, 'history', side_effect=reports), patch.object(comfy, 'prompt_queue_state'), \
                        patch.object(comfy, 'stop_comfy_prompt') as interrupt:
                    job = comfy.batch_start({'raw_prompt': 'raw', 'manual_prompt': 'edited prompt', 'optimization': True, 'count': 3})['job_id']
                    try:
                        self.assertTrue(entered.wait(2))
                        comfy.batch_cancel(job, mode)
                    finally:
                        proceed.set()
                    deadline = time.monotonic() + 3
                    while comfy._active_batch == job and time.monotonic() < deadline:
                        time.sleep(.02)
                    state = comfy.batch_status(job)
                    self.assertEqual((state['state'], state['completed']), ('cancelled', completed))
                    self.assertEqual(state['last_image'], 'image' if completed else '')
                    self.assertEqual(sender.call_count, 1)
                    self.assertEqual(interrupt.call_args_list, [call('target')] if mode == 'current' else [])

    def test_stop_remaining_training_does_not_kill_current_process(self):
        manager = server.TrainingManager()
        manager.is_running = True
        manager.status.update(state='training', queue_current=1, queue_total=2)
        self.assertTrue(manager.stop_remaining_training()[0])
        self.assertTrue(manager.get_status()['stop_remaining'])
        self.assertFalse(manager.stop_requested)
        self.assertEqual(manager.get_status()['state'], 'training')
