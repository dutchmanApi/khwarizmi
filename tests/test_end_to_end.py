import tempfile
import unittest
from pathlib import Path

from config.settings import load_config, save_config
from main import DEFAULT_TASKS, KhwarizmiOrchestrator


class TestEndToEndResume(unittest.TestCase):
    def test_orchestrator_train_and_resume_across_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("config.yaml")
            cfg.drive.mount_point = str(tmp_path / "no_drive")
            cfg.drive.local_fallback_root = str(tmp_path)
            cfg.training.checkpoint_every_steps = 1
            cfg.training.max_refinement_steps = 1
            cfg.training.num_generations_per_prompt = 1
            cfg.tracking.wandb_mode = "disabled"
            cfg_path = tmp_path / "config.yaml"
            save_config(cfg, cfg_path)

            orch1 = KhwarizmiOrchestrator(config_path=cfg_path, use_stub=True, mount_drive=False)
            summary1 = orch1.run_training_epoch(DEFAULT_TASKS[:1])
            self.assertEqual(len(summary1), 1)
            self.assertEqual(orch1.state.global_step, 1)
            orch1.close()

            # Second session should auto-resume from step 1 and advance to step 2
            orch2 = KhwarizmiOrchestrator(config_path=cfg_path, use_stub=True, mount_drive=False)
            self.assertEqual(orch2.state.global_step, 1)
            summary2 = orch2.run_training_epoch(DEFAULT_TASKS[1:2])
            self.assertEqual(len(summary2), 1)
            self.assertEqual(orch2.state.global_step, 2)
            orch2.close()


if __name__ == "__main__":
    unittest.main()
