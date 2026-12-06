# -*- coding: utf-8 -*-
"""Self-check for the portable LoRA trainer package. Run with the bundled venv Python."""

import os
import subprocess
import sys
from model_profiles import profiles, validate_model


ROOT = os.path.dirname(os.path.abspath(__file__))
AI_TOOLKIT = os.path.join(ROOT, "ai-toolkit")

results = []


def run_check(label, func):
    try:
        detail = func()
        results.append((True, label, detail or ""))
    except Exception as exc:
        results.append((False, label, str(exc)))


def check_python():
    return "%s | %s" % (sys.version.split()[0], sys.executable)


def check_torch():
    import torch

    return "torch %s | CUDA %s" % (torch.__version__, torch.version.cuda)


def check_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check the NVIDIA GPU and driver.")
    tensor = torch.zeros(1, device="cuda")
    props = torch.cuda.get_device_properties(0)
    return "%s | %.1f GB | tensor on %s" % (
        torch.cuda.get_device_name(0),
        props.total_memory / (1024 ** 3),
        tensor.device,
    )


def check_packages():
    import diffusers
    import safetensors
    import torchao
    import transformers

    return "diffusers %s | transformers %s | torchao/safetensors OK" % (
        diffusers.__version__,
        transformers.__version__,
    )


def check_model():
    model_dir = profiles(AI_TOOLKIT)["flux"]["path"]
    errors = validate_model("flux", model_dir)
    if errors:
        raise RuntimeError("；".join(errors))
    total = 0
    for base, _, files in os.walk(model_dir):
        for name in files:
            total += os.path.getsize(os.path.join(base, name))
    return "FLUX.1-dev complete | %.1f GiB | %s" % (total / (1024 ** 3), model_dir)


def check_write():
    probe = os.path.join(ROOT, "cache", "_write_test.tmp")
    os.makedirs(os.path.dirname(probe), exist_ok=True)
    with open(probe, "w", encoding="utf-8") as handle:
        handle.write("ok")
    os.remove(probe)
    return "cache/ is writable"


def check_nvidia_smi():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError("nvidia-smi failed: %s" % (result.stderr.strip() or "no output"))
    return result.stdout.strip().splitlines()[0]


def check_engine():
    old_cwd = os.getcwd()
    try:
        os.chdir(AI_TOOLKIT)
        sys.path.insert(0, AI_TOOLKIT)
        from toolkit.job import get_job  # noqa: F401

        return "ai-toolkit engine import OK"
    finally:
        os.chdir(old_cwd)


def main():
    print("=" * 72)
    print("FLUX LoRA Portable Package Self-Check")
    print("Root: %s" % ROOT)
    print("=" * 72)

    run_check("Python runtime", check_python)
    run_check("PyTorch", check_torch)
    run_check("NVIDIA CUDA", check_cuda)
    run_check("Training libraries", check_packages)
    run_check("FLUX model files", check_model)
    run_check("Package write access", check_write)
    run_check("NVIDIA driver / GPU", check_nvidia_smi)
    run_check("Training engine", check_engine)

    failed = 0
    for ok, label, detail in results:
        print("[%s] %-22s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failed += 1

    print("-" * 72)
    if failed:
        print("RESULT: %d check(s) FAILED." % failed)
        print("If the failure is CUDA/driver related, install a newer NVIDIA driver.")
        print("If the failure is AppLocker/WDAC/antivirus related, ask IT to allow this folder.")
        return 1
    print("RESULT: ALL CHECKS PASSED. Double-click start_web_ui.bat to start training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
