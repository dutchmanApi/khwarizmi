"""Google Colab & Google Drive bootstrapper for persistent Khwarizmi workspaces."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config.settings import AgentConfig, WorkspacePaths, load_config, save_config


@dataclass
class BootstrapContext:
    """Result of workspace bootstrap containing resolved config, paths, and runtime info."""

    config: AgentConfig
    paths: WorkspacePaths
    in_colab: bool
    runtime_info: Dict[str, Any]


def is_colab_runtime() -> bool:
    """Detect whether code is executing inside Google Colab."""
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def mount_google_drive(mount_point: str = "/content/drive", force_remount: bool = False) -> bool:
    """Mount Google Drive when running in Google Colab; returns True if mounted."""
    mydrive = Path(mount_point) / "MyDrive"
    if mydrive.exists() and not force_remount:
        return True

    try:
        from google.colab import drive  # type: ignore
    except ImportError:
        return False

    drive.mount(mount_point, force_remount=force_remount)
    return mydrive.exists()


def collect_hardware_profile() -> Dict[str, Any]:
    """Capture CPU, Python, and CUDA/accelerator telemetry for reproducibility."""
    profile: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_devices": [],
    }
    try:
        import torch  # type: ignore

        profile["torch_version"] = torch.__version__
        profile["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            devices = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
            profile["gpu_devices"] = devices
    except ImportError:
        profile["torch_version"] = None
    return profile


def configure_persistent_caches(paths: WorkspacePaths) -> None:
    """Point Hugging Face & Torch caches into persistent storage to prevent re-downloads."""
    hf_home = str(paths.hf_cache)
    os.environ.setdefault("HF_HOME", hf_home)
    os.environ.setdefault("HF_HUB_CACHE", str(paths.hf_cache / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(paths.hf_cache / "transformers"))
    os.environ.setdefault("TORCH_HOME", str(paths.weights_and_adapters / "torch_cache"))
    os.environ.setdefault("WANDB_DIR", str(paths.logs_and_audits))


def bootstrap_workspace(
    config_path: str | Path = "config.yaml",
    mount_drive: bool = True,
    force_remount: bool = False,
    persist_effective_config: bool = True,
    prefer_drive: bool = True,
) -> BootstrapContext:
    """Mount Drive (if in Colab), create persistent directories, and initialize runtime caches."""
    cfg = load_config(config_path)
    in_colab = is_colab_runtime()

    if mount_drive and in_colab:
        mount_google_drive(cfg.drive.mount_point, force_remount=force_remount)

    paths = cfg.resolve_workspace_paths(prefer_drive=prefer_drive)
    paths.ensure_dirs()
    configure_persistent_caches(paths)

    runtime_info = collect_hardware_profile()
    runtime_info["in_colab"] = in_colab
    runtime_info["drive_mounted"] = paths.is_drive_mounted
    runtime_info["workspace_root"] = str(paths.root)
    runtime_info["models"] = {
        "primary_model_id": cfg.models.primary_model_id,
        "validator_model_id": cfg.models.validator_model_id,
        "rl_critic_model_id": cfg.models.rl_critic_model_id,
    }

    if persist_effective_config:
        save_config(cfg, paths.root / "effective_config.yaml")
        (paths.logs_and_audits / "bootstrap_runtime.json").write_text(
            json.dumps(runtime_info, indent=2),
            encoding="utf-8",
        )

    return BootstrapContext(
        config=cfg,
        paths=paths,
        in_colab=in_colab,
        runtime_info=runtime_info,
    )


if __name__ == "__main__":
    ctx = bootstrap_workspace()
    print(json.dumps(ctx.runtime_info, indent=2))
