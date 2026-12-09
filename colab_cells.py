"""Runnable Google Colab cell entry points for interactive notebook execution.

Copy each cell function (or call them sequentially in Colab cells) to mount Drive,
initialize persistent directories, run closed-loop training/refinement, and export
a portable stable snapshot.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def cell_1_install_dependencies(requirements_path: str = "requirements.txt") -> None:
    """Colab Cell 1: Install project dependencies without replacing Colab's PyTorch."""
    req = Path(requirements_path)
    if not req.exists():
        raise FileNotFoundError(f"Requirements file not found: {req}")
    # Colab already ships a CUDA-enabled PyTorch build. Reinstalling torch from
    # PyPI can replace it with a CPU build or an incompatible CUDA build.
    packages = [
        line.strip()
        for line in req.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and re.split(r"[<=>!~]", line.strip(), maxsplit=1)[0].strip().lower()
        not in {"torch", "pytest"}
    ]
    if packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


def cell_2_bootstrap_drive(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Colab Cell 2: Mount Google Drive and initialize persistent workspace layout."""
    from colab_bootstrap import bootstrap_workspace

    ctx = bootstrap_workspace(config_path=config_path, mount_drive=True)
    print(f"Workspace Root : {ctx.paths.root}")
    print(f"Drive Mounted  : {ctx.paths.is_drive_mounted}")
    print(f"Primary Model  : {ctx.config.models.primary_model_id}")
    print(f"Validator Model: {ctx.config.models.validator_model_id}")
    print(f"RL Critic Model: {ctx.config.models.rl_critic_model_id}")
    return ctx.runtime_info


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
