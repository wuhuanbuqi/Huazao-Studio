"""Run the bundled Bonsai prompt optimizer in a private NInfer process."""
import ctypes
import os
import socket
import subprocess
import threading
import time
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import prompt_api

BUNDLE = Path(__file__).resolve().parent / 'local_prompt'
MODEL = BUNDLE.parent / 'models' / 'prompt_optimizer' / 'bonsai2_27b_ternary_ptq1_native_mtp.ninfer'
ENGINE = BUNDLE / 'engine' / 'ninfer-serve-89.exe'
MODEL_ID = 'qwen3.8-27b'
LOG = BUNDLE.parent / 'runtime' / 'local_prompt.log'


@contextmanager
def windows_process_job(process):
    """Let Windows stop an owned subprocess tree when this process exits."""
    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ('per_process_time', ctypes.c_int64), ('per_job_time', ctypes.c_int64),
            ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
            ('max_working_set', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
            ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
            ('scheduling', wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ('basic', BasicLimits), ('io_counters', ctypes.c_uint64 * 6),
            ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
            ('peak_process_memory', ctypes.c_size_t), ('peak_job_memory', ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                               ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.AssignProcessToJobObject(job, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        yield
    finally:
        kernel.CloseHandle(job)


@contextmanager
def session(cancelled=lambda: False):
    template = ENGINE.with_name('chat_template.jinja')
    for path in (MODEL, ENGINE, template):
        if not path.is_file():
            raise RuntimeError(f'本地优化文件缺失：{path.relative_to(BUNDLE.parent)}')

    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    base = f'http://127.0.0.1:{port}/v1'
    env = dict(os.environ, PATH=str(ENGINE.parent) + os.pathsep + os.environ.get('PATH', ''),
               NINFER_TERNARY_PTQ1_FAST='1', NINFER_KV_WINDOW='8192',
               NINFER_KV_RETRIEVE='4096', NINFER_KV_RING='1',
               NINFER_HOST_PAGEABLE='1', NINFER_KV_REUSE_HOSTBACKED='1')
    command = [
        str(ENGINE), str(MODEL), '--host', '127.0.0.1', '--port', str(port),
        '--model-id', MODEL_ID, '--max-context', '8192', '--kv-capacity', '8192',
        '--kv-dtype', 'k8v4', '--host-kv-mib', '0', '--prefill-chunk', '1024',
        '--spec', 'mtp', '--draft-tokens', '4', '--default-reasoning-effort', 'none',
        '--max-concurrency', '1', '--max-shared-prefixes', '0',
        '--chat-template', str(template),
    ]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('wb') as log:
        process = subprocess.Popen(command, cwd=ENGINE.parent, env=env, stdout=log,
                                   stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            with windows_process_job(process):
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if cancelled():
                        raise CancelledError()
                    if process.poll() is not None:
                        raise RuntimeError(f'NInfer 启动失败（退出码 {process.returncode}），请查看 {LOG.name}')
                    try:
                        models = prompt_api.call(base, '', '/models', local=True, timeout=1)
                        if any(item.get('id') == MODEL_ID for item in models.get('data', [])):
                            break
                    except RuntimeError:
                        pass
                    time.sleep(0.25)
                else:
                    raise RuntimeError(f'本地 Bonsai 启动超时，请查看 {LOG.name}')
                yield base
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)


def optimize(base, text, settings, cancelled=None):
    config = dict(settings, api_url=base, model=MODEL_ID, _key='')
    if cancelled is None:
        return prompt_api.optimize(text, config, local=True)
    if cancelled():
        raise CancelledError()

    result = Future()

    def infer():
        try:
            result.set_result(prompt_api.optimize(text, config, local=True))
        except Exception as exc:
            result.set_exception(exc)

    threading.Thread(target=infer, name='bonsai-prompt', daemon=True).start()
    while not cancelled():
        try:
            return result.result(timeout=0.2)
        except FutureTimeoutError:
            if result.done():
                return result.result()
    raise CancelledError()
