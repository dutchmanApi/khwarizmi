"""Main CLI and programmatic orchestrator for the Khwarizmi closed-loop agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from chat.session import ChatSession, launch_gradio_chat, run_cli_chat
from chat.web_ui import launch_standalone_ui
from colab_bootstrap import bootstrap_workspace
from config.model_registry import MODEL_PRESETS, resolve_model_selection
from models.loader import ModelLoader
from snapshot.packager import SnapshotPackager
from tracking.logger import TelemetryLogger
from training.checkpoint_manager import CheckpointManager
from training.continual_trainer import ContinualTrainer
from training.feedback_loop import ClosedLoopRefiner
from verification.sandbox_runner import SandboxRunner
from verification.validator import CodeValidator


DEFAULT_TASKS: List[Dict[str, str]] = [
    {
        "task_id": "gcd_lcm",
        "prompt": "Write a Python function `solve(a: int, b: int) -> tuple[int, int]` returning (gcd, lcm) handling zeros and negatives safely.",
        "tests": (
            "assert solve(12, 18) == (6, 36)\n"
            "assert solve(0, 5) == (5, 0)\n"
            "assert solve(-12, 8) == (4, 24)\n"
        ),
    },
    {
        "task_id": "merge_intervals",
        "prompt": "Write a Python function `solve(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping closed intervals.",
        "tests": (
            "assert solve([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert solve([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert solve([]) == []\n"
        ),
    },
]


def load_tasks_from_jsonl(path: Path) -> List[Dict[str, str]]:
    tasks: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            tasks.append(
                {
                    "task_id": str(item.get("task_id", f"task_{idx}")),
                    "prompt": str(item["prompt"]),
                    "tests": str(item.get("tests", "")),
                }
            )
    return tasks


class KhwarizmiOrchestrator:
    """Coordinates bootstrap, resume, closed-loop refinement, continual RL, and snapshots."""

    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        use_stub: bool = False,
        mount_drive: bool = True,
        prefer_drive: Optional[bool] = None,
        model_preset: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> None:
        effective_prefer_drive = mount_drive if prefer_drive is None else prefer_drive
        self.ctx = bootstrap_workspace(
            config_path=config_path,
            mount_drive=mount_drive,
            prefer_drive=effective_prefer_drive,
        )
        self.config = self.ctx.config
        self.paths = self.ctx.paths

        if model_preset:
            resolved = resolve_model_selection(model_preset)
            self.config.models.model_preset = resolved["preset_key"]
            self.config.models.primary_model_id = resolved["repo"]
            self.config.models.gguf_quant = resolved["quant"]
        if profile:
            self.config.models.active_profile = profile

        self.ckpt_manager = CheckpointManager(self.config, self.paths)
        latest = self.ckpt_manager.discover_latest_checkpoint() if self.config.training.auto_resume else None
        resume_adapter = latest.adapter_path if latest else None

        loader = ModelLoader(self.config, self.paths)
        self.bundle = loader.load_all(resume_adapter_path=resume_adapter, use_stub=use_stub)

        self.sandbox = SandboxRunner(self.config.sandbox)
        self.validator = CodeValidator(
            validation_config=self.config.validation,
            sandbox_runner=self.sandbox,
            validator_model=self.bundle.validator,
        )
        self.refiner = ClosedLoopRefiner(
            config=self.config,
            primary_model=self.bundle.primary,
            validator=self.validator,
            rl_critic_model=self.bundle.rl_critic,
        )
        self.logger = TelemetryLogger(self.config, self.paths)
        self.state = self.ckpt_manager.restore_checkpoint(latest, model=self.bundle.primary.model)
        self.trainer = ContinualTrainer(
            config=self.config,
            paths=self.paths,
            primary_model=self.bundle.primary,
            checkpoint_manager=self.ckpt_manager,
            telemetry_logger=self.logger,
            state=self.state,
        )

    def run_training_epoch(self, tasks: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Execute closed-loop synthesis + verification + continual updates over a task list."""
        results: List[Dict[str, Any]] = []
        cursor = self.state.dataset_cursor % max(1, len(tasks))
        ordered_tasks = tasks[cursor:] + tasks[:cursor]

        for task in ordered_tasks:
            outcome = self.refiner.run_task(
                task_prompt=task["prompt"],
                tests=task.get("tests") or None,
                task_id=task["task_id"],
            )
            best_attempt = max(outcome.attempts, key=lambda a: a.reward.total_reward)
            self.logger.log_verification(
                task_id=outcome.task_id,
                prompt=outcome.prompt,
                report_dict=best_attempt.report.to_dict(),
                step=self.state.global_step,
            )
            metrics = self.trainer.train_step([outcome])
            results.append(
                {
                    "task_id": outcome.task_id,
                    "passed": outcome.passed,
                    "best_reward": outcome.best_reward,
                    "attempts": len(outcome.attempts),
                    "step_metrics": metrics.to_dict(),
                }
            )
        return results

    def solve_prompt(self, prompt: str, tests: Optional[str] = None) -> Dict[str, Any]:
        """Run closed-loop inference + verification for a single coding prompt."""
        outcome = self.refiner.run_task(task_prompt=prompt, tests=tests, num_group_samples=1)
        best_attempt = max(outcome.attempts, key=lambda a: a.reward.total_reward)
        self.logger.log_verification(
            task_id=outcome.task_id,
            prompt=prompt,
            report_dict=best_attempt.report.to_dict(),
            step=self.state.global_step,
        )
        return {
            "task_id": outcome.task_id,
            "passed": outcome.passed,
            "best_reward": outcome.best_reward,
            "attempts": len(outcome.attempts),
            "code": outcome.best_code,
            "diagnostics": best_attempt.report.diagnostics,
        }

    def create_chat_session(self, use_stub: bool = False) -> ChatSession:
        """Create an interactive multi-turn ChatSession bound to the active model & validator."""
        return ChatSession(
            config=self.config,
            paths=self.paths,
            primary_model=self.bundle.primary,
            validator=self.validator,
            telemetry_logger=self.logger,
            use_stub=use_stub,
        )

    def close(self) -> None:
        self.logger.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Khwarizmi Closed-Loop Autonomous Code Agent")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=["train", "infer", "chat", "verify", "snapshot"],
        default="verify",
        help="Execution mode",
    )
    parser.add_argument(
        "--model-preset",
        choices=list(MODEL_PRESETS.keys()),
        default=None,
        help="Select one of the configured GGUF model presets (default from config)",
    )
    parser.add_argument(
        "--profile",
        choices=["coding", "cybersecurity", "combined", "general"],
        default=None,
        help="Select assistant profile",
    )
    parser.add_argument("--ui", action="store_true", help="Launch Standalone SSE web chat UI in --mode chat")
    parser.add_argument("--gradio", action="store_true", help="Use Gradio instead of Standalone SSE UI with --ui")
    parser.add_argument("--tasks", default=None, help="Path to JSONL tasks file for training")
    parser.add_argument("--prompt", default=None, help="Prompt string for infer mode")
    parser.add_argument("--tests", default=None, help="Optional test assertions for infer mode")
    parser.add_argument("--stub", action="store_true", help="Use lightweight stub models for CPU dry-run")
    parser.add_argument("--mark-stable", action="store_true", help="Mark snapshot as stable")
    parser.add_argument("--version", default=None, help="Snapshot version tag override")
    args = parser.parse_args()

    if args.mode == "snapshot":
        ctx = bootstrap_workspace(config_path=args.config, mount_drive=True)
        packager = SnapshotPackager(config=ctx.config, paths=ctx.paths)
        res = packager.create_snapshot(version=args.version, mark_stable=args.mark_stable)
        print(json.dumps({"archive": str(res.archive_path), "manifest": str(res.manifest_path)}, indent=2))
        return

    orch = KhwarizmiOrchestrator(
        config_path=args.config,
        use_stub=args.stub,
        model_preset=args.model_preset,
        profile=args.profile,
    )
    try:
        if args.mode == "verify":
            sbx_check = orch.sandbox.run("def solve(x):\n    return x * 2\n", tests="assert solve(21) == 42\n")
            print(
                json.dumps(
                    {
                        "workspace_root": str(orch.paths.root),
                        "drive_mounted": orch.paths.is_drive_mounted,
                        "global_step": orch.state.global_step,
                        "sandbox_self_test_passed": sbx_check.passed,
                        "models": orch.ctx.runtime_info["models"],
                        "active_primary_model": orch.bundle.primary.model_id,
                    },
                    indent=2,
                )
            )
        elif args.mode == "chat":
            session = orch.create_chat_session(use_stub=args.stub)
            if args.ui:
                if args.gradio:
                    launch_gradio_chat(session)
                else:
                    launch_standalone_ui(session, block=True)
            else:
                run_cli_chat(session)
        elif args.mode == "infer":
            if not args.prompt:
                raise ValueError("--prompt is required in --mode infer")
            output = orch.solve_prompt(args.prompt, tests=args.tests)
            print(json.dumps(output, indent=2))
        elif args.mode == "train":
            tasks = load_tasks_from_jsonl(Path(args.tasks)) if args.tasks else DEFAULT_TASKS
            summary = orch.run_training_epoch(tasks)
            print(json.dumps(summary, indent=2))
    finally:
        orch.close()


if __name__ == "__main__":
    main()
