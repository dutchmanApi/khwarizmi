"""Runnable Google Colab cell entry points for interactive setup, model selection, chat, and training.

Copy each cell function (or call them sequentially in Colab cells) to mount Drive,
install CUDA-compatible dependencies (including llama-cpp-python for GGUF models),
select a model & profile, chat with the AI, run closed-loop training, and export snapshots.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _run_pip_with_progress(
    args: List[str],
    label: str,
    verbose: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    """Run a pip command while streaming live progress lines to stdout."""
    cmd = [sys.executable, "-m", "pip", *args]
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    if not verbose:
        cmd.insert(3, "-q")
        subprocess.check_call(cmd, env=env)
        return

    print(f"-> Running: {' '.join(cmd)}", flush=True)
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip("\n")
        if text:
            print(f"   {text}", flush=True)
    rc = proc.wait()
    elapsed = time.perf_counter() - start
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    print(f"   Done: {label} ({elapsed:.1f}s)", flush=True)


def _install_llama_cpp(driver_cuda: tuple[int, ...], verbose: bool = True) -> None:
    """Ensure fast CUDA GGUF runtime (prebuilt llama-server on Linux GPU, else llama-cpp-python)."""
    if sys.platform.startswith("linux"):
        try:
            from models.llama_server import ensure_llama_server_binary

            print(
                f"   Detected CUDA {driver_cuda[0]}.{driver_cuda[1]} -> ensuring prebuilt CUDA llama-server binary...",
                flush=True,
            )
            server_bin, _ = ensure_llama_server_binary()
            print(f"   Ready: {server_bin}", flush=True)
            return
        except Exception as exc:
            print(f"   Prebuilt llama-server setup failed ({exc}); falling back to llama-cpp-python...", flush=True)

    try:
        import llama_cpp  # type: ignore

        supports_gpu = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: True)())
        if supports_gpu:
            print("   llama-cpp-python (CUDA-enabled) is already installed; skipping.", flush=True)
            return
        print("   Existing llama-cpp-python lacks CUDA offload; rebuilding with GGML_CUDA=on...", flush=True)
    except ImportError:
        pass

    major_minor = (driver_cuda[0], driver_cuda[1]) if len(driver_cuda) >= 2 else (12, 4)
    if major_minor >= (12, 4):
        cu_tag = "cu124"
    elif major_minor >= (12, 2):
        cu_tag = "cu122"
    else:
        cu_tag = "cu121"

    wheel_index = f"https://abetlen.github.io/llama-cpp-python/whl/{cu_tag}"
    cuda_env = {"CMAKE_ARGS": "-DGGML_CUDA=on", "FORCE_CMAKE": "1"}
    print(
        f"   Detected CUDA {major_minor[0]}.{major_minor[1]} -> installing with {cu_tag} / GGML_CUDA=on...",
        flush=True,
    )
    try:
        _run_pip_with_progress(
            [
                "install",
                "--upgrade",
                "--force-reinstall",
                "--no-cache-dir",
                "--progress-bar",
                "on",
                "llama-cpp-python",
                "--extra-index-url",
                wheel_index,
            ],
            label=f"llama-cpp-python ({cu_tag})",
            verbose=verbose,
            extra_env=cuda_env,
        )
    except subprocess.CalledProcessError:
        print("   Wheel index failed; falling back to CUDA source install...", flush=True)
        _run_pip_with_progress(
            ["install", "--upgrade", "--no-cache-dir", "--progress-bar", "on", "llama-cpp-python"],
            label="llama-cpp-python (CUDA fallback)",
            verbose=verbose,
            extra_env=cuda_env,
        )


def cell_1_install_dependencies(
    requirements_path: str = "requirements.txt",
    install_llama_cpp: bool = True,
    verbose: bool = True,
) -> None:
    """Colab Cell 1: Install project dependencies with live progress without replacing PyTorch."""
    total_start = time.perf_counter()
    req = Path(requirements_path)
    if not req.exists():
        raise FileNotFoundError(f"Requirements file not found: {req}")

    total_steps = 3 if install_llama_cpp else 2
    print(f"[1/{total_steps}] Reading dependencies from {req}...", flush=True)
    packages = [
        line.strip()
        for line in req.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and re.split(r"[<=>!~]", line.strip(), maxsplit=1)[0].strip().lower()
        not in {"torch", "pytest"}
    ]
    print(
        f"   Packages to install (keeping Colab PyTorch): {', '.join(packages) or 'none'}",
        flush=True,
    )

    print(f"[2/{total_steps}] Installing Python packages...", flush=True)
    if packages:
        _run_pip_with_progress(
            ["install", "--progress-bar", "on", *packages],
            label="Python packages",
            verbose=verbose,
        )
    else:
        print("   No packages to install.", flush=True)

    if install_llama_cpp:
        print(f"[3/{total_steps}] Checking GPU & installing llama-cpp-python (GGUF runtime)...", flush=True)
        from config.model_registry import get_gpu_info

        gpu = get_gpu_info()
        print(f"   GPU status: {gpu.get('summary')}", flush=True)
        if gpu.get("ok"):
            _install_llama_cpp(tuple(gpu.get("driver_cuda", (12, 4))), verbose=verbose)
        else:
            _run_pip_with_progress(
                ["install", "--progress-bar", "on", "llama-cpp-python"],
                label="llama-cpp-python (CPU)",
                verbose=verbose,
            )

    total_elapsed = time.perf_counter() - total_start
    print(f"Setup & dependency installation finished in {total_elapsed:.1f}s.", flush=True)


def cell_2_bootstrap_drive(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Colab Cell 2: Mount Google Drive and initialize persistent workspace layout."""
    from colab_bootstrap import bootstrap_workspace

    print("[1/2] Mounting Google Drive & resolving workspace paths...", flush=True)
    ctx = bootstrap_workspace(config_path=config_path, mount_drive=True)
    print("[2/2] Persistent workspace ready:", flush=True)
    print(f"   Workspace Root : {ctx.paths.root}", flush=True)
    print(f"   Drive Mounted  : {ctx.paths.is_drive_mounted}", flush=True)
    print(f"   Model Preset   : {ctx.config.models.model_preset}", flush=True)
    print(f"   Primary Model  : {ctx.config.models.primary_model_id}", flush=True)
    print(f"   GGUF Quant     : {ctx.config.models.gguf_quant}", flush=True)
    print(f"   Active Profile : {ctx.config.models.active_profile}", flush=True)
    return ctx.runtime_info


def cell_select_model_and_profile(
    model_preset: str = "cyberneurova27b",
    profile: str = "combined",
    config_path: str = "config.colab.yaml",
) -> Dict[str, Any]:
    """Colab helper: Select one of the 3 GGUF model presets and a hardware-tuned profile."""
    from config.model_registry import (
        MODEL_PRESETS,
        get_best_profiles,
        get_gpu_info,
        resolve_model_selection,
    )
    from config.settings import load_config, save_config

    gpu = get_gpu_info()
    vram = float(gpu.get("vram_gb") or 15.0) if gpu.get("ok") else 15.0
    profiles = get_best_profiles(vram_gb=vram)
    if profile not in profiles:
        raise ValueError(f"Unknown profile '{profile}'. Valid: {list(profiles.keys())}")

    resolved = resolve_model_selection(model_preset, vram_gb=vram)

    cfg = load_config(config_path)
    prof_cfg = profiles[profile]
    cfg.models.model_preset = resolved["preset_key"]
    cfg.models.primary_model_id = resolved["repo"]
    cfg.models.gguf_quant = resolved["quant"]
    cfg.models.active_profile = profile
    cfg.models.max_seq_length = int(prof_cfg["ctx_size"])
    cfg.models.max_new_tokens = int(prof_cfg["max_tokens"])
    cfg.models.temperature = float(prof_cfg["temperature"])
    save_config(cfg, config_path)

    summary = {
        "gpu": gpu,
        "selected_model": resolved,
        "available_models": list(MODEL_PRESETS.keys()),
        "selected_profile": {"key": profile, **prof_cfg},
    }
    print(json.dumps(summary, indent=2))
    return summary


def cell_chat_with_ai(
    config_path: str = "config.colab.yaml",
    model_preset: Optional[str] = None,
    profile: Optional[str] = None,
    use_ui: bool = True,
    use_stub: bool = False,
    ui_backend: str = "standalone",
    ui_height: int = 840,
) -> Any:
    """Colab Cell: Launch interactive AI chat (Standalone SSE UI, Gradio UI, or CLI REPL)."""
    from chat.session import launch_gradio_chat, run_cli_chat
    from chat.web_ui import launch_standalone_ui
    from main import KhwarizmiOrchestrator

    orch = KhwarizmiOrchestrator(
        config_path=config_path,
        use_stub=use_stub,
        mount_drive=True,
        model_preset=model_preset,
        profile=profile,
    )
    session = orch.create_chat_session(use_stub=use_stub)
    if use_ui:
        if ui_backend == "gradio":
            return launch_gradio_chat(session, share=True, prevent_thread_lock=False)
        return launch_standalone_ui(session, ui_height=ui_height, show_popout_link=True)
    try:
        run_cli_chat(session)
    finally:
        orch.close()
    return session


def cell_3_run_closed_loop(
    config_path: str = "config.yaml",
    tasks_jsonl: Optional[str] = None,
    use_stub: bool = False,
) -> List[Dict[str, Any]]:
    """Colab Cell 3: Resume from latest Drive checkpoint and run closed-loop RL refinement."""
    from main import DEFAULT_TASKS, KhwarizmiOrchestrator, load_tasks_from_jsonl

    orch = KhwarizmiOrchestrator(config_path=config_path, use_stub=use_stub, mount_drive=True)
    try:
        tasks = load_tasks_from_jsonl(Path(tasks_jsonl)) if tasks_jsonl else DEFAULT_TASKS
        summary = orch.run_training_epoch(tasks)
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        orch.close()


def cell_4_export_snapshot(
    config_path: str = "config.yaml",
    version: Optional[str] = None,
    mark_stable: bool = True,
    archive_format: str = "tar.gz",
    notes: str = "Colab stable release export",
) -> Dict[str, str]:
    """Colab Cell 4: Package weights, checkpoints, code, logs, and manifest into snapshots/."""
    from colab_bootstrap import bootstrap_workspace
    from snapshot.packager import SnapshotPackager

    ctx = bootstrap_workspace(config_path=config_path, mount_drive=True)
    packager = SnapshotPackager(config=ctx.config, paths=ctx.paths)
    res = packager.create_snapshot(
        version=version,
        mark_stable=mark_stable,
        archive_format=archive_format,
        notes=notes,
    )
    out = {
        "archive_path": str(res.archive_path),
        "manifest_path": str(res.manifest_path),
        "snapshot_id": res.manifest.snapshot_id,
    }
    print(json.dumps(out, indent=2))
    return out
