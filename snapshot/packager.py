"""Version-tagged snapshot archive and portable deployment manifest generator."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from colab_bootstrap import bootstrap_workspace, collect_hardware_profile
from config.settings import AgentConfig, WorkspacePaths, save_config


@dataclass
class SnapshotManifest:
    """Timestamped deployment manifest describing a portable Khwarizmi bundle."""

    snapshot_id: str
    project_name: str
    version: str
    stability_tag: str
    created_at_utc: str
    archive_format: str
    model_identifiers: Dict[str, Optional[str]]
    hardware_specs: Dict[str, Any]
    pinned_dependencies: List[str]
    setup_steps: List[str]
    artifact_checksums: Dict[str, str] = field(default_factory=dict)


@dataclass
class SnapshotResult:
    """Output paths and metadata from a completed snapshot export."""

    archive_path: Path
    manifest_path: Path
    manifest: SnapshotManifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_pinned_dependencies() -> List[str]:
    """Capture installed Python package pins via importlib.metadata or pip freeze."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())
    except Exception:
        pass

    pins: List[str] = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            pins.append(f"{name}=={dist.version}")
    return sorted(set(pins))


class SnapshotPackager:
    """Packages stable weights, checkpoints, datasets, scripts, and logs into a portable archive."""

    CODE_ENTRIES = [
        "config",
        "models",
        "chat",
        "verification",
        "training",
        "tracking",
        "snapshot",
        "main.py",
        "colab_bootstrap.py",
        "colab_cells.py",
        "config.colab.yaml",
        "Khwarizmi_Colab.ipynb",
        "COLAB_GUIDE.md",
        "requirements.txt",
        "pyproject.toml",
        "README.md",
    ]

    def __init__(
        self,
        config: AgentConfig,
        paths: WorkspacePaths,
        source_root: str | Path = ".",
    ) -> None:
        self.config = config
        self.paths = paths
        self.source_root = Path(source_root).resolve()

    def _copy_tree_filtered(
        self,
        src: Path,
        dst: Path,
        exclude_dirs: Optional[set[str]] = None,
    ) -> None:
        if not src.exists():
            return
        excluded = exclude_dirs or set()
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in excluded and not d.startswith(".tmp_") and d != "__pycache__"]
            rel_root = Path(root).relative_to(src)
            target_dir = dst / rel_root
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in files:
                if fname.endswith(".pyc"):
                    continue
                shutil.copy2(Path(root) / fname, target_dir / fname)

    def create_snapshot(
        self,
        version: Optional[str] = None,
        mark_stable: bool = False,
        archive_format: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> SnapshotResult:
        """Create a version-tagged archive and deployment manifest under snapshots/."""
        if mark_stable:
            self.config.stability_tag = "stable"
        if version:
            self.config.version = version

        if self.config.snapshot.require_stable_tag and self.config.stability_tag != "stable":
            raise RuntimeError(
                "snapshot.require_stable_tag is true, but stability_tag is "
                f"'{self.config.stability_tag}'. Pass mark_stable=True or update config.yaml."
            )

        fmt = archive_format or self.config.snapshot.archive_format
        if fmt not in {"tar.gz", "zip"}:
            raise ValueError(f"Unsupported archive format '{fmt}'. Expected 'tar.gz' or 'zip'.")

        ts = datetime.now(timezone.utc)
        ts_slug = ts.strftime("%Y%m%dT%H%M%SZ")
        snapshot_id = f"{self.config.project_name}-v{self.config.version}-{self.config.stability_tag}-{ts_slug}"

        self.paths.snapshots.mkdir(parents=True, exist_ok=True)
        ext = ".tar.gz" if fmt == "tar.gz" else ".zip"
        archive_path = self.paths.snapshots / f"{snapshot_id}{ext}"
        standalone_manifest_path = self.paths.snapshots / f"{snapshot_id}.manifest.json"

        with tempfile.TemporaryDirectory(prefix="khwarizmi_snap_") as tmp_dir:
            staging = Path(tmp_dir) / snapshot_id
            staging.mkdir(parents=True, exist_ok=True)

            # 1. Codebase & configs
            code_dst = staging / "code"
            code_dst.mkdir(parents=True, exist_ok=True)
            for entry in self.CODE_ENTRIES:
                src_entry = self.source_root / entry
                if not src_entry.exists():
                    continue
                if src_entry.is_dir():
                    self._copy_tree_filtered(src_entry, code_dst / entry)
                else:
                    shutil.copy2(src_entry, code_dst / entry)
            save_config(self.config, code_dst / "config.yaml")

            # 2. Persistent state (weights, checkpoints, datasets, logs)
            state_dst = staging / "workspace_state"
            exclude_weights = set() if self.config.snapshot.include_hf_cache else {"hf_cache", "torch_cache"}
            self._copy_tree_filtered(
                self.paths.weights_and_adapters,
                state_dst / "weights_and_adapters",
                exclude_dirs=exclude_weights,
            )
            self._copy_tree_filtered(self.paths.checkpoints, state_dst / "checkpoints")
            self._copy_tree_filtered(self.paths.datasets, state_dst / "datasets")
            self._copy_tree_filtered(self.paths.logs_and_audits, state_dst / "logs_and_audits")

            # 3. Pinned dependencies lockfile
            pins = _collect_pinned_dependencies()
            (staging / "requirements.lock.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")

            # 4. Compute checksums for all staged artifacts before writing manifest
            checksums: Dict[str, str] = {}
            for file_path in sorted(staging.rglob("*")):
                if file_path.is_file():
                    rel = str(file_path.relative_to(staging))
                    checksums[rel] = _sha256_file(file_path)

            setup_steps = [
                f"1. Unpack archive: {'tar -xzf ' + archive_path.name if fmt == 'tar.gz' else 'unzip ' + archive_path.name}",
                f"2. Enter bundle directory: cd {snapshot_id}/code",
                "3. Create virtual environment & install pinned deps: python3 -m venv .venv && source .venv/bin/activate && pip install -r ../requirements.lock.txt",
                "4. Point workspace root to bundled state: export KHWARIZMI_LOCAL_FALLBACK_ROOT=../workspace_state",
                "5. Verify configuration & resume checkpoint: python main.py --mode verify --config config.yaml",
            ]
            if notes:
                setup_steps.append(f"Release Notes: {notes}")

            manifest = SnapshotManifest(
                snapshot_id=snapshot_id,
                project_name=self.config.project_name,
                version=self.config.version,
                stability_tag=self.config.stability_tag,
                created_at_utc=ts.isoformat(),
                archive_format=fmt,
                model_identifiers={
                    "primary_model_id": self.config.models.primary_model_id,
                    "validator_model_id": self.config.models.validator_model_id,
                    "rl_critic_model_id": self.config.models.rl_critic_model_id,
                },
                hardware_specs=collect_hardware_profile(),
                pinned_dependencies=pins,
                setup_steps=setup_steps,
                artifact_checksums=checksums,
            )

            manifest_json = json.dumps(asdict(manifest), indent=2)
            (staging / "deployment_manifest.json").write_text(manifest_json, encoding="utf-8")
            standalone_manifest_path.write_text(manifest_json, encoding="utf-8")

            # 5. Create compressed portable archive
            if fmt == "tar.gz":
                with tarfile.open(archive_path, "w:gz") as tar:
                    tar.add(staging, arcname=snapshot_id)
            else:
                with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for file_path in sorted(staging.rglob("*")):
                        if file_path.is_file():
                            zf.write(file_path, arcname=str(Path(snapshot_id) / file_path.relative_to(staging)))

        return SnapshotResult(
            archive_path=archive_path,
            manifest_path=standalone_manifest_path,
            manifest=manifest,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a portable Khwarizmi project snapshot.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--version", default=None, help="Override version tag for snapshot")
    parser.add_argument("--mark-stable", action="store_true", help="Mark stability_tag as 'stable'")
    parser.add_argument("--format", choices=["tar.gz", "zip"], default=None, help="Archive format")
    parser.add_argument("--notes", default=None, help="Optional release notes")
    args = parser.parse_args()

    ctx = bootstrap_workspace(config_path=args.config, mount_drive=True)
    packager = SnapshotPackager(config=ctx.config, paths=ctx.paths)
    result = packager.create_snapshot(
        version=args.version,
        mark_stable=args.mark_stable,
        archive_format=args.format,
        notes=args.notes,
    )
    print(f"Snapshot archive created: {result.archive_path}")
    print(f"Deployment manifest written: {result.manifest_path}")


if __name__ == "__main__":
    main()
