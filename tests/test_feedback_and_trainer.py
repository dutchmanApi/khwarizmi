import tempfile
import unittest
from pathlib import Path

from config.settings import load_config, save_config
from models.loader import ModelRoleHandle, StubCausalModel
from tracking.logger import TelemetryLogger
from training.checkpoint_manager import CheckpointManager
from training.continual_trainer import ContinualTrainer
from training.feedback_loop import ClosedLoopRefiner
from verification.sandbox_runner import SandboxRunner
from verification.validator import CodeValidator


class TestFeedbackAndTrainer(unittest.TestCase):
    def test_closed_loop_iterative_refinement_and_grpo_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("config.yaml")
            cfg.drive.local_fallback_root = str(tmp_path)
            cfg.training.max_refinement_steps = 3
            cfg.training.num_generations_per_prompt = 2
            cfg.training.checkpoint_every_steps = 1
            cfg.tracking.wandb_mode = "disabled"
            save_config(cfg, tmp_path / "config.yaml")

            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            call_counter = {"n": 0}

            def buggy_then_fixed_responder(prompt: str) -> str:
                call_counter["n"] += 1
                if "Refinement Iteration" not in prompt:
                    return "Reasoning: initial attempt\n```python\ndef solve(x):\n    return x + 1\n```"
                return (
                    "Reasoning: fixing off-by-one error\n"
                    "```python\n"
                    "def solve(x: int) -> int:\n"
                    '    """Double input integer."""\n'
                    "    return x * 2\n"
                    "```"
                )

            primary = ModelRoleHandle(
                role="primary",
                model_id="stub/primary",
                model=StubCausalModel("stub/primary", responder=buggy_then_fixed_responder),
                is_stub=True,
            )
            critic = ModelRoleHandle(
                role="rl_critic",
                model_id="stub/critic",
                model=StubCausalModel("stub/critic"),
                is_stub=True,
            )

            runner = SandboxRunner(cfg.sandbox)
            validator = CodeValidator(cfg.validation, runner)
            refiner = ClosedLoopRefiner(cfg, primary, validator, rl_critic_model=critic)

            outcome = refiner.run_task(
                task_prompt="Write solve(x) returning x * 2",
                tests="assert solve(5) == 10\nassert solve(0) == 0\n",
                task_id="double_x",
            )
            self.assertTrue(outcome.passed)
            self.assertGreaterEqual(len(outcome.attempts), 3)
            self.assertIsNotNone(outcome.rejected_code)
            self.assertGreater(outcome.best_reward, 0.7)

            adv = ContinualTrainer.compute_group_advantages([0.2, 0.8])
            self.assertAlmostEqual(sum(adv), 0.0, places=5)
            self.assertLess(adv[0], adv[1])

            ckpt_mgr = CheckpointManager(cfg, paths)
            logger = TelemetryLogger(cfg, paths)
            trainer = ContinualTrainer(cfg, paths, primary, ckpt_mgr, logger)
            metrics = trainer.train_step([outcome])
            self.assertEqual(metrics.step, 1)
            self.assertEqual(metrics.pass_rate, 1.0)
            self.assertTrue((paths.datasets / "replay_buffer.jsonl").exists())
            self.assertIsNotNone(ckpt_mgr.discover_latest_checkpoint())
            logger.finish()


if __name__ == "__main__":
    unittest.main()
