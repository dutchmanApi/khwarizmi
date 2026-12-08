"""Atomic checkpointing and seamless Drive resume manager."""

from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import AgentConfig, WorkspacePaths


STEP_DIR_RE = re.compile(r"^step_(\d+)$")


@dataclass
class TrainingState:
    """Serializable training, dataset cursor, and calibration state."""

    global_step: int = 0
    epoch: int = 0
    dataset_cursor: int = 0
    best_reward: float = float("-inf")
    reward_mean: float = 0.0
    reward_m2: float = 0.0
    reward_count: int = 0
    kl_coef: float = 0.04
    calibration_metadata: Dict[str, Any] = field(default_factory=dict)

    def update_reward_stats(self, reward: float) -> None:
        """Online Welford update for reward normalization calibration."""
        self.reward_count += 1
        delta = reward - self.reward_mean
        self.reward_mean += delta / self.reward_count
        delta2 = reward - self.reward_mean
        self.reward_m2 += delta * delta2

    @property
    def reward_std(self) -> float:
        if self.reward_count < 2:
            return 1.0
        variance = max(self.reward_m2 / (self.reward_count - 1), 1e-8)
        return variance**0.5


@dataclass
class CheckpointRecord:
    """Metadata describing a persisted checkpoint on Drive or local disk."""

    step: int
    path: Path
    adapter_path: Optional[Path]
    timestamp_utc: str
    best_reward: float
    model_ids: Dict[str, Optional[str]]
    is_best: bool = False


class CheckpointManager:
    """Manages atomic checkpoint persistence, automatic discovery, and resume."""

    def __init__(self, config: AgentConfig, paths: WorkspacePaths) -> None:
        self.config = config
        self.paths = paths
        self.checkpoints_dir = paths.checkpoints
        self.adapters_dir = paths.weights_and_adapters
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

    def _capture_rng_state(self) -> Dict[str, Any]:
        rng_state: Dict[str, Any] = {"python_random": random.getstate()}
        try:
            import numpy as np  # type: ignore

            rng_state["numpy_random"] = np.random.get_state()
        except ImportError:
            pass
        try:
            import torch  # type: ignore

            rng_state["torch_cpu"] = torch.get_rng_state()
            if torch.cuda.is_available():
                rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except ImportError:
            pass
        return rng_state

    def _restore_rng_state(self, rng_state: Dict[str, Any]) -> None:
        if "python_random" in rng_state:
            py_state = rng_state["python_random"]
            # JSON converts tuples inside random state into lists; restore tuple structure
            if isinstance(py_state, list):
                py_state = (py_state[0], tuple(py_state[1]), py_state[2])
            random.setstate(py_state)
        try:
            import numpy as np  # type: ignore

            if "numpy_random" in rng_state:
                np.random.set_state(rng_state["numpy_random"])
        except ImportError:
            pass
        try:
            import torch  # type: ignore

            if "torch_cpu" in rng_state:
                torch.set_rng_state(rng_state["torch_cpu"])
            if "torch_cuda" in rng_state and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
        except ImportError:
            pass

    def list_checkpoints(self) -> List[CheckpointRecord]:
        """Return all valid checkpoints sorted ascending by step."""
        records: List[CheckpointRecord] = []
        if not self.checkpoints_dir.exists():
            return records

        for entry in self.checkpoints_dir.iterdir():
            if not entry.is_dir():
                continue
            match = STEP_DIR_RE.match(entry.name)
            if not match:
                continue
            meta_file = entry / "metadata.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                adapter_dir = entry / "adapter"
                records.append(
                    CheckpointRecord(
                        step=int(meta.get("step", int(match.group(1)))),
                        path=entry,
                        adapter_path=adapter_dir if adapter_dir.exists() else None,
                        timestamp_utc=meta.get("timestamp_utc", ""),
                        best_reward=float(meta.get("best_reward", float("-inf"))),
                        model_ids=meta.get("model_ids", {}),
                        is_best=bool(meta.get("is_best", False)),
                    )
                )
            except (ValueError, OSError):
                continue

        records.sort(key=lambda r: r.step)
        return records

    def discover_latest_checkpoint(self) -> Optional[CheckpointRecord]:
        """Locate the most recent valid checkpoint in Google Drive / workspace."""
        latest_ptr = self.checkpoints_dir / "latest.json"
        if latest_ptr.exists():
            try:
                data = json.loads(latest_ptr.read_text(encoding="utf-8"))
                ckpt_path = Path(data["path"])
                if (ckpt_path / "metadata.json").exists():
                    adapter_dir = ckpt_path / "adapter"
                    return CheckpointRecord(
                        step=int(data["step"]),
                        path=ckpt_path,
                        adapter_path=adapter_dir if adapter_dir.exists() else None,
                        timestamp_utc=data.get("timestamp_utc", ""),
                        best_reward=float(data.get("best_reward", float("-inf"))),
                        model_ids=data.get("model_ids", {}),
                        is_best=bool(data.get("is_best", False)),
                    )
            except (ValueError, KeyError, OSError):
                pass

        records = self.list_checkpoints()
        return records[-1] if records else None

    def save_checkpoint(
        self,
        state: TrainingState,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        is_best: bool = False,
    ) -> CheckpointRecord:
        """Atomically persist model/adapter weights, optimizer, scheduler, RNG, and state."""
        step_name = f"step_{state.global_step:06d}"
        final_dir = self.checkpoints_dir / step_name
        tmp_dir = self.checkpoints_dir / f".tmp_{step_name}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        adapter_dir = tmp_dir / "adapter"
        has_adapter = False
        if model is not None and hasattr(model, "save_pretrained"):
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))
            has_adapter = True

            # Mirror latest adapter under weights_and_adapters/primary_adapter for fast inference load
            primary_adapter = self.adapters_dir / "primary_adapter"
            tmp_primary = self.adapters_dir / ".tmp_primary_adapter"
            if tmp_primary.exists():
                shutil.rmtree(tmp_primary)
            shutil.copytree(adapter_dir, tmp_primary)
            if primary_adapter.exists():
                shutil.rmtree(primary_adapter)
            tmp_primary.rename(primary_adapter)

        state_dict_payload: Dict[str, Any] = {
            "training_state": asdict(state),
            "rng_state": self._capture_rng_state(),
        }
        try:
            import torch  # type: ignore

            torch_payload: Dict[str, Any] = {
                "rng_state": state_dict_payload["rng_state"],
            }
            if optimizer is not None and hasattr(optimizer, "state_dict"):
                torch_payload["optimizer"] = optimizer.state_dict()
            if scheduler is not None and hasattr(scheduler, "state_dict"):
                torch_payload["scheduler"] = scheduler.state_dict()
            if model is not None and not has_adapter and hasattr(model, "state_dict"):
                torch_payload["model_state_dict"] = model.state_dict()
            torch.save(torch_payload, tmp_dir / "trainer_state.pt")
        except ImportError:
            pass

        # Always store JSON-safe training state + python RNG so restoration works even without torch
        json_safe_rng = {"python_random": list(random.getstate())}
        (tmp_dir / "training_state.json").write_text(
            json.dumps(
                {
                    "training_state": asdict(state),
                    "rng_state": json_safe_rng,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        timestamp = datetime.now(timezone.utc).isoformat()
        model_ids = {
            "primary_model_id": self.config.models.primary_model_id,
            "validator_model_id": self.config.models.validator_model_id,
            "rl_critic_model_id": self.config.models.rl_critic_model_id,
        }
        metadata = {
            "step": state.global_step,
            "timestamp_utc": timestamp,
            "best_reward": state.best_reward,
            "is_best": is_best,
            "model_ids": model_ids,
            "extra": extra_metadata or {},
        }
        (tmp_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        if final_dir.exists():
            shutil.rmtree(final_dir)
        tmp_dir.rename(final_dir)

        pointer_payload = {
            "step": state.global_step,
            "path": str(final_dir),
            "timestamp_utc": timestamp,
            "best_reward": state.best_reward,
            "is_best": is_best,
            "model_ids": model_ids,
        }
        self._atomic_write_json(self.checkpoints_dir / "latest.json", pointer_payload)
        if is_best:
            self._atomic_write_json(self.checkpoints_dir / "best.json", pointer_payload)
            best_adapter_dir = self.adapters_dir / "best_adapter"
            if (final_dir / "adapter").exists():
                if best_adapter_dir.exists():
                    shutil.rmtree(best_adapter_dir)
                shutil.copytree(final_dir / "adapter", best_adapter_dir)

        self._prune_old_checkpoints()

        return CheckpointRecord(
            step=state.global_step,
            path=final_dir,
            adapter_path=(final_dir / "adapter") if (final_dir / "adapter").exists() else None,
            timestamp_utc=timestamp,
            best_reward=state.best_reward,
            model_ids=model_ids,
            is_best=is_best,
        )

    def restore_checkpoint(
        self,
        record: Optional[CheckpointRecord] = None,
        optimizer: Any = None,
        scheduler: Any = None,
        model: Any = None,
    ) -> TrainingState:
        """Restore TrainingState, optimizer, scheduler, and RNG from the specified or latest checkpoint."""
        target = record or self.discover_latest_checkpoint()
        if target is None:
            return TrainingState(kl_coef=self.config.training.kl_beta)

        json_state_path = target.path / "training_state.json"
        state = TrainingState(kl_coef=self.config.training.kl_beta)
        if json_state_path.exists():
            raw = json.loads(json_state_path.read_text(encoding="utf-8"))
            ts_dict = raw.get("training_state", {})
            state = TrainingState(**ts_dict)
            if "rng_state" in raw:
                self._restore_rng_state(raw["rng_state"])

        torch_state_path = target.path / "trainer_state.pt"
        if torch_state_path.exists():
            try:
                import torch  # type: ignore

                payload = torch.load(torch_state_path, map_location="cpu", weights_only=False)
                if "rng_state" in payload:
                    self._restore_rng_state(payload["rng_state"])
                if optimizer is not None and "optimizer" in payload and hasattr(optimizer, "load_state_dict"):
                    optimizer.load_state_dict(payload["optimizer"])
                if scheduler is not None and "scheduler" in payload and hasattr(scheduler, "load_state_dict"):
                    scheduler.load_state_dict(payload["scheduler"])
                if model is not None and "model_state_dict" in payload and hasattr(model, "load_state_dict"):
                    model.load_state_dict(payload["model_state_dict"])
            except ImportError:
                pass

        return state

    def _atomic_write_json(self, path: Path, data: Dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _prune_old_checkpoints(self) -> None:
        keep = max(1, self.config.training.max_checkpoints_to_keep)
        records = self.list_checkpoints()
        if len(records) <= keep:
            return

        best_path: Optional[Path] = None
        best_ptr = self.checkpoints_dir / "best.json"
        if best_ptr.exists():
            try:
                best_path = Path(json.loads(best_ptr.read_text(encoding="utf-8"))["path"])
            except (ValueError, KeyError, OSError):
                best_path = None

        candidates = [r for r in records[:-keep] if r.path != best_path]
        for rec in candidates:
            if rec.path.exists():
                shutil.rmtree(rec.path, ignore_errors=True)
