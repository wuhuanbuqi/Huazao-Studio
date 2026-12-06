import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import batch_web_server as app


class TrainingControlsTests(unittest.TestCase):
    def setUp(self):
        self.manager = app.TrainingManager()
        manager_patch = patch.object(app, 'trainer_mgr', self.manager)
        manager_patch.start()
        self.addCleanup(manager_patch.stop)
        server = app.StandaloneHTTPServer(('127.0.0.1', 0), app.StandaloneTrainerHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 3)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f'http://127.0.0.1:{server.server_port}'

    def post(self, path, body=None):
        request = Request(self.url + path, json.dumps(body or {}).encode(),
                          {'Content-Type': 'application/json', 'Origin': self.url})
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.code, json.load(response)

    def test_pause_and_resume_same_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            heartbeat = Path(tmp) / 'heartbeat'
            script = ('import sys, time\n'
                      'while True:\n'
                      '    with open(sys.argv[1], "ab") as f: f.write(b".")\n'
                      '    time.sleep(0.03)\n')
            with subprocess.Popen([sys.executable, '-c', script, str(heartbeat)]) as process:
                try:
                    self.manager.current_process = process
                    self.manager.is_running = True
                    self.manager.status.update(state='training', step=12, percent=30)

                    def wait_for_heartbeat(previous):
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            if heartbeat.exists() and heartbeat.stat().st_size > previous:
                                return
                            time.sleep(0.02)
                        self.fail('Training process did not advance')

                    wait_for_heartbeat(0)
                    self.assertTrue(self.manager.get_status()['can_pause'])
                    self.assertEqual(self.post('/api/train/pause')[0], 200)
                    time.sleep(0.1)
                    paused_at = heartbeat.stat().st_size
                    time.sleep(0.2)
                    self.assertEqual(heartbeat.stat().st_size, paused_at)
                    status = self.manager.get_status()
                    self.assertEqual((status['state'], status['step'], status['percent']), ('paused', 12, 30))
                    self.assertEqual(self.post('/api/train/resume')[0], 200)
                    wait_for_heartbeat(paused_at)
                    self.assertIs(self.manager.current_process, process)
                    self.assertEqual(self.manager.get_status()['state'], 'training')
                finally:
                    process.kill()

    def test_pause_without_active_process_is_rejected(self):
        self.assertEqual(self.post('/api/train/pause')[0], 409)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows folder picker integration')
    def test_folder_picker_timeout_returns_an_actionable_error(self):
        with patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('powershell', 120)) as launch:
            with urlopen(self.url + '/api/select_folder', timeout=5) as response:
                result = json.load(response)
            self.assertFalse(result['success'])
            self.assertIn('粘贴文件夹路径', result['error'])
            launch.assert_called_once()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows Explorer integration')
    def test_open_batch_uses_recorded_path_and_reports_errors(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(subprocess, 'Popen') as launch,
              patch.object(app, 'raise_explorer_window') as raise_window):
            batch = Path(tmp) / 'batch result'
            batch.mkdir()
            for state in ('training', 'paused'):
                with self.subTest(state=state):
                    self.manager.status.update(state=state, batch_dir=str(batch), step=0, completed_files=[])
                    code, result = self.post('/api/open_folder', {'batch': True, 'path': tmp})
                    self.assertEqual(code, 200)
                    self.assertEqual(result, {'success': True, 'path': str(batch.resolve())})
                    launch.assert_called_once_with(['explorer.exe', str(batch.resolve())])
                    raise_window.assert_called_once_with(batch.resolve())
                    launch.reset_mock()
                    raise_window.reset_mock()
            code, result = self.post('/api/open_folder', {'path': str(batch / 'missing')})
            self.assertEqual(code, 400)
            self.assertFalse(result['success'])
            launch.assert_not_called()
            raise_window.assert_not_called()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows Explorer integration')
    def test_explorer_focus_timeout_does_not_fail_folder_open(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(subprocess, 'Popen') as launch,
              patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('powershell.exe', 7)) as focus):
            directory = Path(tmp).resolve()
            self.assertEqual(app.open_output_directory(tmp), str(directory))
            launch.assert_called_once_with(['explorer.exe', str(directory)])
            self.assertEqual(focus.call_args.kwargs['env']['HUAZAO_EXPLORER_FOLDER'], str(directory))
