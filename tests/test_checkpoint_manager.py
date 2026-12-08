import random
import tempfile
import unittest
from pathlib import Path

from config.settings import load_config, save_config
from models.loader import StubCausalModel
from training.checkpoint_manager import CheckpointManager, TrainingState


class TestCheckpointManager(unittest.TestCase):
    def test_save_discover_restore_and_prune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("config.yaml")
            cfg.drive.local_fallback_root = str(tmp_path)
            cfg.training.max_checkpoints_to_keep = 2
            cfg_path = tmp_path / "config.yaml"
            save_config(cfg, cfg_path)

            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()
            mgr = CheckpointManager(cfg, paths)
            model = StubCausalModel("stub/model")

            # Save 4 checkpoints; step 2 is best
            rewards = [0.4, 0.95, 0.6, 0.7]
            for step, rew in enumerate(rewards, start=1):
                state = TrainingState(
                    global_step=step,
                    dataset_cursor=step * 2,
                    best_reward=max(rewards[:step]),
                )
                state.update_reward_stats(rew)
                model.weights["adapter_scale"] = 1.0 + step * 0.1
                mgr.save_checkpoint(state, model=model, is_best=(rew == 0.95))

            latest = mgr.discover_latest_checkpoint()
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.step, 4)
            self.assertTrue((paths.weights_and_adapters / "primary_adapter" / "stub_adapter.json").exists())
            self.assertTrue((paths.weights_and_adapters / "best_adapter" / "stub_adapter.json").exists())

            # Pruning should keep latest 2 (steps 3, 4) plus best (step 2)
            remaining_steps = [r.step for r in mgr.list_checkpoints()]
            self.assertEqual(remaining_steps, [2, 3, 4])

            random.seed(999)
            restored = mgr.restore_checkpoint(latest)
            self.assertEqual(restored.global_step, 4)
            self.assertEqual(restored.dataset_cursor, 8)
            self.assertAlmostEqual(restored.best_reward, 0.95)


if __name__ == "__main__":
    unittest.main()
