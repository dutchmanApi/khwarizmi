"""Weights & Biases telemetry integration (with safe offline/no-op fallback) and JSONL audit logs."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config.settings import AgentConfig, WorkspacePaths


class TelemetryLogger:
    """Logs training metrics, verification traces, and audit events to W&B and local JSONL."""

    def __init__(
        self,
        config: AgentConfig,
        paths: WorkspacePaths,
        run_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.paths = paths
        self.run_id = run_id or f"{config.project_name}-{uuid.uuid4().hex[:8]}"
        self.logs_dir = paths.logs_and_audits
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.audit_log_path = self.logs_dir / "audit_events.jsonl"
        self.metrics_log_path = self.logs_dir / "training_metrics.jsonl"
        self.verification_log_path = self.logs_dir / "verification_traces.jsonl"

        self._wandb_run: Any = None
        self.wandb_mode = self._init_wandb()

        self.log_audit_event(
            event_type="session_started",
            payload={
                "run_id": self.run_id,
                "wandb_mode": self.wandb_mode,
                "models": {
                    "primary_model_id": config.models.primary_model_id,
                    "validator_model_id": config.models.validator_model_id,
                    "rl_critic_model_id": config.models.rl_critic_model_id,
                },
            },
        )

    def _init_wandb(self) -> str:
        """Initialize W&B safely, falling back to offline or no-op if unavailable/unauthenticated."""
        tcfg = self.config.tracking
        if not tcfg.wandb_enabled or tcfg.wandb_mode == "disabled":
            return "noop"

        try:
            import wandb  # type: ignore
        except ImportError:
            return "noop"

        has_api_key = bool(os.environ.get("WANDB_API_KEY"))
        if tcfg.wandb_mode == "auto":
            mode = "online" if has_api_key else "offline"
        else:
            mode = tcfg.wandb_mode

        if mode == "online" and not has_api_key:
            mode = "offline"

        try:
            self._wandb_run = wandb.init(
                project=tcfg.wandb_project,
                entity=tcfg.wandb_entity,
                name=self.run_id,
                dir=str(self.logs_dir),
                mode=mode,
                config=self.config.to_dict(),
                reinit=True,
            )
            return mode
        except Exception:
            self._wandb_run = None
            return "noop"

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> None:
        envelope = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            **record,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(envelope, default=str) + "\n")

    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Record step metrics to local JSONL and W&B (if active)."""
        self._append_jsonl(self.metrics_log_path, {"step": step, "metrics": metrics})
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(metrics, step=step)
            except Exception:
                pass

    def log_verification(self, task_id: str, prompt: str, report_dict: Dict[str, Any], step: int) -> None:
        """Record full verification trace and diagnostic breakdown to JSONL."""
        self._append_jsonl(
            self.verification_log_path,
            {
                "step": step,
                "task_id": task_id,
                "prompt_preview": prompt[:300],
                "report": report_dict,
            },
        )
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(
                    {
                        "verification/passed": int(bool(report_dict.get("passed"))),
                        "verification/overall_score": float(report_dict.get("overall_score", 0.0)),
                        "verification/semantic_score": float(report_dict.get("semantic_score", 0.0)),
                    },
                    step=step,
                )
            except Exception:
                pass

    def log_audit_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Write a structured audit record for checkpoints, snapshots, and policy updates."""
        self._append_jsonl(
            self.audit_log_path,
            {
                "event_type": event_type,
                "payload": payload,
            },
        )

    def finish(self) -> None:
        """Flush and close active telemetry handles."""
        self.log_audit_event("session_finished", {"run_id": self.run_id})
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
            self._wandb_run = None
