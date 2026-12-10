import os
import tempfile
import unittest
from pathlib import Path

from colab_bootstrap import bootstrap_workspace
from config.settings import load_config, save_config


class TestConfigAndBootstrap(unittest.TestCase):
    def test_load_default_config_and_env_overrides(self) -> None:
        old_env = os.environ.copy()
        try:
            for k in list(os.environ.keys()):
                if k.startswith("KHWARIZMI_"):
                    os.environ.pop(k, None)
            os.environ["KHWARIZMI_PRIMARY_MODEL_ID"] = "custom/coder-32b"
            os.environ["KHWARIZMI_VALIDATOR_MODEL_ID"] = "custom/validator-1.5b"
            os.environ["KHWARIZMI_RL_CRITIC_MODEL_ID"] = "custom/critic-3b"
            os.environ["KHWARIZMI_SANDBOX_TIMEOUT"] = "7.5"

            cfg = load_config("config.yaml")
            self.assertEqual(cfg.models.primary_model_id, "custom/coder-32b")
            self.assertEqual(cfg.models.validator_model_id, "custom/validator-1.5b")
            self.assertEqual(cfg.models.rl_critic_model_id, "custom/critic-3b")
            self.assertEqual(cfg.sandbox.timeout_seconds, 7.5)
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_bootstrap_creates_persistent_drive_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_drive = tmp_path / "gdrive"
            (fake_drive / "MyDrive").mkdir(parents=True)

            cfg = load_config("config.yaml")
            cfg.drive.mount_point = str(fake_drive)
            cfg.drive.project_root = "test_proj"
            cfg_path = tmp_path / "config.yaml"
            save_config(cfg, cfg_path)

            ctx = bootstrap_workspace(config_path=cfg_path, mount_drive=False)
            self.assertTrue(ctx.paths.is_drive_mounted)
            expected_root = fake_drive / "MyDrive" / "test_proj"
            self.assertEqual(ctx.paths.root, expected_root)
            for sub in (
                ctx.paths.checkpoints,
                ctx.paths.weights_and_adapters,
                ctx.paths.datasets,
                ctx.paths.logs_and_audits,
                ctx.paths.snapshots,
                ctx.paths.hf_cache,
            ):
                self.assertTrue(sub.exists() and sub.is_dir())
            self.assertTrue((ctx.paths.root / "effective_config.yaml").exists())
            self.assertTrue((ctx.paths.logs_and_audits / "bootstrap_runtime.json").exists())


if __name__ == "__main__":
    unittest.main()
