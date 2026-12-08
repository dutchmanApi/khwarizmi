import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from config.settings import load_config
from snapshot.packager import SnapshotPackager
from tracking.logger import TelemetryLogger


class TestLoggerAndSnapshot(unittest.TestCase):
    def test_telemetry_jsonl_logs_and_noop_wandb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config("config.yaml")
            cfg.drive.local_fallback_root = tmp
            cfg.tracking.wandb_mode = "disabled"
            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            logger = TelemetryLogger(cfg, paths, run_id="test-run")
            self.assertEqual(logger.wandb_mode, "noop")
            logger.log_metrics({"loss": 0.123, "reward": 0.9}, step=1)
            logger.log_verification("t1", "write solve()", {"passed": True, "overall_score": 0.95}, step=1)
            logger.finish()

            audit_lines = logger.audit_log_path.read_text(encoding="utf-8").strip().splitlines()
            metric_lines = logger.metrics_log_path.read_text(encoding="utf-8").strip().splitlines()
            verif_lines = logger.verification_log_path.read_text(encoding="utf-8").strip().splitlines()

            self.assertGreaterEqual(len(audit_lines), 2)
            self.assertEqual(len(metric_lines), 1)
            self.assertEqual(len(verif_lines), 1)
            self.assertEqual(json.loads(metric_lines[0])["metrics"]["loss"], 0.123)

    def test_snapshot_tar_gz_and_zip_with_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config("config.yaml")
            cfg.drive.local_fallback_root = tmp
            cfg.snapshot.require_stable_tag = True
            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            # Seed dummy weights, datasets, checkpoints, and logs
            (paths.weights_and_adapters / "primary_adapter").mkdir(parents=True)
            (paths.weights_and_adapters / "primary_adapter" / "adapter.bin").write_text("weights", encoding="utf-8")
            (paths.datasets / "replay_buffer.jsonl").write_text('{"task_id": "t1"}\n', encoding="utf-8")
            (paths.logs_and_audits / "audit_events.jsonl").write_text('{"event": "ok"}\n', encoding="utf-8")

            packager = SnapshotPackager(cfg, paths, source_root=".")

            # Should fail if not marked stable when require_stable_tag=True
            with self.assertRaises(RuntimeError):
                packager.create_snapshot(mark_stable=False)

            tar_res = packager.create_snapshot(version="1.0.0", mark_stable=True, archive_format="tar.gz")
            self.assertTrue(tar_res.archive_path.exists())
            self.assertTrue(tar_res.manifest_path.exists())
            self.assertEqual(tar_res.manifest.stability_tag, "stable")
            self.assertEqual(tar_res.manifest.version, "1.0.0")
            self.assertIn("primary_model_id", tar_res.manifest.model_identifiers)
            self.assertTrue(len(tar_res.manifest.artifact_checksums) > 0)

            with tarfile.open(tar_res.archive_path, "r:gz") as tf:
                names = tf.getnames()
                self.assertTrue(any(n.endswith("deployment_manifest.json") for n in names))
                self.assertTrue(any(n.endswith("requirements.lock.txt") for n in names))
                self.assertTrue(any("adapter.bin" in n for n in names))

            zip_res = packager.create_snapshot(version="1.0.1", mark_stable=True, archive_format="zip")
            self.assertTrue(zip_res.archive_path.exists())
            with zipfile.ZipFile(zip_res.archive_path, "r") as zf:
                znames = zf.namelist()
                self.assertTrue(any(n.endswith("deployment_manifest.json") for n in znames))


if __name__ == "__main__":
    unittest.main()
