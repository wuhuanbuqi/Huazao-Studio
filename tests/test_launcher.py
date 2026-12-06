import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import batch_web_server as server
import comfy_generation as comfy
import machine_paths


def make_comfy(root):
    (root / 'comfy').mkdir(parents=True)
    for name in ('main.py', 'server.py', 'folder_paths.py'):
        (root / name).touch()
    return root


class ComfyPathTests(unittest.TestCase):
    def test_stale_config_finds_renamed_package_by_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = make_comfy(base / 'AI' / 'Portable Package' / 'ComfyUI')
            (base / 'main.py').touch()
            with patch.object(machine_paths, 'settings', return_value={'comfy_root': str(base / 'old')}), \
                    patch.object(machine_paths, 'comfy_discovery_locations', return_value=((base, 3), (root, 0))):
                self.assertEqual(machine_paths.resolve_comfy_root(), root)

    def test_multiple_installations_require_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            first = make_comfy(base / 'checkout')
            second = make_comfy(base / 'portable' / 'ComfyUI')
            with patch.object(machine_paths, 'settings', return_value={}), \
                    patch.object(machine_paths, 'comfy_discovery_locations', return_value=((base, 2),)), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(machine_paths.resolve_comfy_root())
                with patch('builtins.input', side_effect=['9', '2']):
                    self.assertEqual(machine_paths.resolve_comfy_root(interactive=True), second)
                with patch('builtins.input', return_value=''):
                    self.assertIsNone(machine_paths.resolve_comfy_root(interactive=True))
            self.assertIn(f'1. {first}', output.getvalue())
            self.assertIn(f'2. {second}', output.getvalue())

    def test_valid_manual_package_takes_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory).resolve()
            root = make_comfy(package / 'ComfyUI')
            with patch.object(machine_paths, 'settings', return_value={'comfy_root': str(package)}), \
                    patch.object(machine_paths, 'comfy_discovery_locations') as search:
                self.assertEqual(machine_paths.resolve_comfy_root(), root)
            search.assert_not_called()


class LauncherTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows process ownership')
    @patch.object(comfy, '_comfy_stopping', False)
    def test_owned_comfy_process_stops_on_shutdown(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            comfy._own_comfy_process(child)
            self.assertIsNone(child.poll())
            comfy.stop_owned_comfy()
            child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_already_managed_comfy_is_reused(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(comfy, '_managed_comfy', process), patch.object(comfy, '_owns_comfy_port', return_value=True), \
                patch.object(comfy, 'request'), patch.object(comfy.subprocess, 'Popen') as spawn:
            comfy.ensure_comfy_running()
        spawn.assert_not_called()

    def test_takeover_stops_comfy_only_and_preserves_managed_children(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'ComfyUI'
            (root / 'comfy').mkdir(parents=True)
            for name in ('main.py', 'server.py', 'folder_paths.py'):
                (root / name).touch()
            own, child, external, other = (Mock(pid=os.getpid() + i) for i in range(1, 5))
            own.children.return_value = [child]
            external.children.return_value = []
            child.cmdline.return_value = ['python.exe', str(root / 'main.py')]
            external.cmdline.return_value = ['pythonw.exe', '-s', 'main.py', '--port', '8190']
            external.cwd.return_value = str(root)
            other.cmdline.return_value = ['python.exe', str(root.parent / 'main.py')]
            with patch('psutil.process_iter', return_value=[own, child, external, other]), \
                    patch('psutil.Process', return_value=own), patch('psutil.wait_procs', return_value=([external], [])):
                comfy.stop_other_comfy(keep_pid=own.pid)
            external.kill.assert_called_once()
            for ignored in (own, child, other):
                ignored.kill.assert_not_called()

    def test_prompt_starts_with_unique_lora_tags(self):
        self.assertEqual(comfy._merge_triggers('山路，AAD01, 夜景', ['', 'AAD01', 'style, AAD01']),
                         'AAD01, style, 山路, 夜景')
        self.assertEqual(comfy._merge_triggers(' 山路，夜景 ', [' ']), '山路，夜景')
        self.assertEqual(comfy._merge_triggers('', ['AAD01']), 'AAD01')

    def test_missing_installation_reports_manual_setup(self):
        with patch.object(machine_paths, 'settings', return_value={}), \
                patch.object(machine_paths, 'comfy_discovery_locations', return_value=()):
            self.assertIsNone(machine_paths.resolve_comfy_root())
        with patch.object(comfy, 'COMFY_ROOT', None), patch.object(comfy, '_managed_comfy', None), \
                patch.object(comfy, 'request', side_effect=RuntimeError), \
                patch.object(comfy, 'stop_other_comfy') as takeover, \
                patch.object(comfy.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, '设置'):
                comfy.ensure_comfy_running()
        spawn.assert_not_called()
        takeover.assert_not_called()

    def test_manual_path_saved_only_after_backend_is_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory).resolve()
            root = make_comfy(package / 'ComfyUI')
            with patch.object(comfy, 'COMFY_ROOT', None), patch.object(comfy, 'MODEL_DIR', None), \
                    patch.object(comfy, '_managed_comfy', None), patch.object(comfy, 'training_active', return_value=False), \
                    patch.object(comfy, '_startup_state', {'state': 'error'}), \
                    patch.object(machine_paths, 'save_comfy_root') as save, \
                    patch.object(comfy, 'ensure_comfy_running', side_effect=RuntimeError('startup failed')) as start:
                with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                    comfy.configure_comfy_path(str(package))
                self.assertIsNone(comfy.COMFY_ROOT)
                save.assert_not_called()
                start.side_effect = None
                self.assertEqual(comfy.configure_comfy_path(str(package)), str(root))
                save.assert_called_once_with(root)
                self.assertEqual(comfy.MODEL_DIR, root / 'models' / 'loras')
                self.assertEqual(comfy._startup_state['state'], 'ready')

    def test_owned_comfy_does_not_auto_open_its_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'main.py').touch()
            with patch.object(comfy, 'COMFY_ROOT', root), \
                    patch.object(comfy.machine_paths, 'ROOT', root), \
                    patch.object(comfy.machine_paths, 'comfy_python', return_value=Path(sys.executable)), \
                    patch.object(comfy, '_managed_comfy', None), \
                    patch.object(comfy, 'stop_other_comfy') as takeover, \
                    patch.object(comfy, '_owns_comfy_port', return_value=True), \
                    patch.object(comfy, 'request', return_value={}), \
                    patch.object(comfy, '_own_comfy_process'), \
                    patch.object(comfy.subprocess, 'Popen') as spawn:
                spawn.return_value.poll.return_value = None
                comfy.ensure_comfy_running()
            self.assertIn('--disable-auto-launch', spawn.call_args.args[0])
            takeover.assert_called_once_with()

    def test_browser_waits_for_startup_result(self):
        with patch.dict(os.environ, {'HUAZAO_LAUNCHER_CONSOLE': '0'}), \
                patch.object(server.socket, 'socket') as socket, \
                patch.object(server, 'StandaloneHTTPServer') as httpd, \
                patch.object(server, '_running_capabilities', return_value={}), \
                patch.object(comfy, 'start_background') as startup, \
                patch('webbrowser.open') as browser, \
                contextlib.redirect_stdout(io.StringIO()):
            socket.return_value.__enter__.return_value.connect_ex.return_value = 1

            def serve():
                browser.assert_not_called()
                startup.call_args.args[0](None)
                browser.assert_called_once_with('http://127.0.0.1:9099/')

            httpd.return_value.serve_forever.side_effect = serve
            server.run_server()

    def test_startup_error_still_opens_workbench(self):
        with patch.dict(os.environ, {'HUAZAO_LAUNCHER_CONSOLE': '0'}), \
                patch.object(server.socket, 'socket') as socket, \
                patch.object(server, 'StandaloneHTTPServer') as httpd, \
                patch.object(server, '_running_capabilities', return_value={}), \
                patch.object(comfy, 'start_background') as startup, \
                patch('webbrowser.open') as browser, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            socket.return_value.__enter__.return_value.connect_ex.return_value = 1

            def serve():
                startup.call_args.args[0]('test startup failure')
                browser.assert_called_once_with('http://127.0.0.1:9099/')

            httpd.return_value.serve_forever.side_effect = serve
            server.run_server()
            self.assertIn('test startup failure', output.getvalue())
            self.assertIn('http://127.0.0.1:9099/', output.getvalue())

    def test_existing_workbench_waits_without_launching_another_backend(self):
        with patch.dict(os.environ, {'HUAZAO_LAUNCHER_CONSOLE': '0'}), \
                patch.object(server.socket, 'socket') as socket, \
                patch.object(server, '_running_capabilities', side_effect=[{}, {'comfy_takeover': True}]), \
                patch.object(server, '_running_comfy_state') as status, \
                patch.object(comfy, 'stop_other_comfy') as takeover, \
                patch.object(comfy, 'start_background') as startup, \
                patch.object(server.time, 'sleep'), \
                patch('webbrowser.open') as browser, \
                contextlib.redirect_stdout(io.StringIO()):
            socket.return_value.__enter__.return_value.connect_ex.return_value = 0

            def states():
                yield {'state': 'loading'}
                browser.assert_not_called()
                yield {'state': 'ready', 'comfy_pid': 123}

            status.side_effect = states()
            server.run_server()
            startup.assert_not_called()
            takeover.assert_called_once_with(keep_pid=123)
            browser.assert_called_once_with('http://127.0.0.1:9099/')

    def test_disconnected_workbench_starts_a_new_owned_backend(self):
        with patch.dict(os.environ, {'HUAZAO_LAUNCHER_CONSOLE': '1'}), \
                patch.object(server.socket, 'socket') as socket, \
                patch.object(server, 'StandaloneHTTPServer') as httpd, \
                patch.object(server, '_running_capabilities', side_effect=[{}, {'comfy_takeover': True}, {}]), \
                patch.object(server, '_running_comfy_state', return_value={'state': 'error'}), \
                patch.object(server.threading, 'Thread'), \
                patch.object(server.threading, 'Event'), \
                patch.object(comfy, 'start_background') as startup, \
                patch.object(comfy, 'stop_owned_comfy') as stop, \
                patch('webbrowser.open') as browser, \
                contextlib.redirect_stdout(io.StringIO()):
            socket.return_value.__enter__.return_value.connect_ex.return_value = 0

            def serve():
                browser.assert_not_called()
                startup.call_args.args[0](None)

            httpd.return_value.serve_forever.side_effect = serve
            server.run_server()
            httpd.assert_called_once_with(('127.0.0.1', 9101), server.StandaloneTrainerHandler)
            startup.assert_called_once()
            stop.assert_called_once()
            browser.assert_called_once_with('http://127.0.0.1:9101/')


if __name__ == '__main__':
    unittest.main()
