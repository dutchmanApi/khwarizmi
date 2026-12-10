import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from config.model_registry import (
    DEFAULT_MODEL_PRESET,
    DEFAULT_MODEL_REPO,
    MODEL_PRESETS,
    get_best_profiles,
    get_gpu_info,
    is_gguf_model_id,
    resolve_model_selection,
    select_gguf_filename,
)
from config.settings import load_config
from main import KhwarizmiOrchestrator


class TestChatAndModelRegistry(unittest.TestCase):
    def test_default_model_and_presets(self) -> None:
        self.assertEqual(DEFAULT_MODEL_PRESET, "cyberneurova27b")
        self.assertEqual(DEFAULT_MODEL_REPO, "cyberneurova/cyberneurova-Qwen3.8-27B-GGUF")
        self.assertEqual(set(MODEL_PRESETS.keys()), {"coder27b", "cyberstrike", "cyberneurova27b"})

        cfg = load_config("config.yaml")
        self.assertEqual(cfg.models.primary_model_id, DEFAULT_MODEL_REPO)
        self.assertEqual(cfg.models.model_preset, "cyberneurova27b")

    def test_auto_quant_and_gguf_filename_selection(self) -> None:
        t4_sel = resolve_model_selection("cyberneurova27b", vram_gb=15.0)
        self.assertEqual(t4_sel["quant"], "Q2_K")
        self.assertEqual(t4_sel["repo"], DEFAULT_MODEL_REPO)

        a100_sel = resolve_model_selection("cyberneurova27b", vram_gb=40.0)
        self.assertEqual(a100_sel["quant"], "Q4_K_M")

        coder_sel = resolve_model_selection("coder27b", vram_gb=15.0)
        self.assertEqual(coder_sel["quant"], "IQ3_S3")
        self.assertTrue(is_gguf_model_id(coder_sel["repo"]))

        files = [
            "README.md",
            "mmproj-model-f16.gguf",
            "model-Q2_K.gguf",
            "model-IQ3_S3.gguf",
            "model-Q4_K_M.gguf",
        ]
        self.assertEqual(select_gguf_filename(files, "Q2_K"), "model-Q2_K.gguf")
        self.assertEqual(select_gguf_filename(files, "IQ3_S3"), "model-IQ3_S3.gguf")
        self.assertEqual(select_gguf_filename(files, "Q4_K_M"), "model-Q4_K_M.gguf")
        self.assertEqual(select_gguf_filename(["mmproj-f16.gguf", "model-Q4_K_M.gguf"], "f16"), "model-Q4_K_M.gguf")

    def test_gpu_info_and_best_profiles(self) -> None:
        gpu = get_gpu_info()
        self.assertIn("ok", gpu)
        self.assertIn("vram_gb", gpu)
        self.assertIn("driver_cuda", gpu)

        t4_profiles = get_best_profiles(vram_gb=15.0)
        self.assertEqual(t4_profiles["coding"]["ctx_size"], 8192)
        self.assertEqual(t4_profiles["combined"]["model_preset"], "coder27b")
        self.assertFalse(t4_profiles["general"]["enable_tools"])

        l4_profiles = get_best_profiles(vram_gb=24.0)
        self.assertEqual(l4_profiles["coding"]["ctx_size"], 32768)
        self.assertEqual(l4_profiles["combined"]["model_preset"], "cyberstrike")

    def test_env_preset_override_updates_primary_model(self) -> None:
        old_env = os.environ.copy()
        try:
            for k in list(os.environ.keys()):
                if k.startswith("KHWARIZMI_"):
                    os.environ.pop(k, None)
            os.environ["KHWARIZMI_MODEL_PRESET"] = "cyberstrike"
            cfg = load_config("config.yaml")
            self.assertEqual(
                cfg.models.primary_model_id,
                "huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF",
            )
            self.assertEqual(cfg.models.gguf_quant, "Q4_K_M")
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_chat_session_turns_model_switch_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg_path.write_text(
                f"drive:\n  mount_point: {tmp}/no_drive\n  local_fallback_root: {tmp}\ntracking:\n  wandb_mode: disabled\n",
                encoding="utf-8",
            )
            orch = KhwarizmiOrchestrator(
                config_path=cfg_path,
                use_stub=True,
                mount_drive=False,
                prefer_drive=False,
            )
            try:
                session = orch.create_chat_session(use_stub=True)
                self.assertEqual(session.primary_model.model_id, DEFAULT_MODEL_REPO)

                res = session.send_message("Write a solve(x) helper", auto_verify_code=True)
                self.assertIn("def solve", res["reply"])
                self.assertIsNotNone(res["verification"])
                self.assertTrue(res["verification"]["passed"])

                switched = session.switch_model("coder27b")
                self.assertEqual(
                    switched["repo"],
                    "huihui-ai/Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-GGUF",
                )
                self.assertEqual(session.primary_model.model_id, switched["repo"])

                prof = session.set_profile("cybersecurity")
                self.assertEqual(prof["label"], "CyberSec")
                self.assertEqual(session.active_profile, "cybersecurity")

                self.assertTrue(session.history_path.exists())
                lines = session.history_path.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 2)
                self.assertEqual(json.loads(lines[0])["role"], "user")
            finally:
                orch.close()

    def test_cell_1_install_dependencies_shows_progress(self) -> None:
        import builtins
        import colab_cells

        class _FakeProc:
            def __init__(self, cmd, **kwargs) -> None:
                self.stdout = io.StringIO(f"Collecting {cmd[-1]}\nSuccessfully installed mock\n")

            def wait(self) -> int:
                return 0

        real_import = builtins.__import__

        def _fake_import(name, *args, **kwargs):
            if name == "llama_cpp":
                raise ImportError("mocked missing llama_cpp")
            return real_import(name, *args, **kwargs)

        buf = io.StringIO()
        with (
            patch.object(colab_cells.subprocess, "Popen", side_effect=lambda cmd, **kw: _FakeProc(cmd, **kw)),
            patch.object(builtins, "__import__", side_effect=_fake_import),
        ):
            with redirect_stdout(buf):
                colab_cells.cell_1_install_dependencies("requirements.txt", install_llama_cpp=True)

        out = buf.getvalue()
        self.assertIn("[1/3] Reading dependencies", out)
        self.assertIn("[2/3] Installing Python packages", out)
        self.assertIn("[3/3] Checking GPU & installing llama-cpp-python", out)
        self.assertIn("Successfully installed mock", out)
        self.assertIn("Setup & dependency installation finished", out)

    def test_gguf_llama_like_object_works_with_trainer_and_chat(self) -> None:
        from chat.session import ChatSession
        from models.loader import ModelRoleHandle
        from tracking.logger import TelemetryLogger
        from training.checkpoint_manager import CheckpointManager
        from training.continual_trainer import ContinualTrainer
        from training.feedback_loop import RefinementOutcome

        class _FakeLlama:
            def create_chat_completion(self, messages, **kwargs):
                return {"choices": [{"message": {"content": "```python\ndef solve(x):\n    return x\n```"}}]}

            def create_completion(self, prompt, **kwargs):
                return {"choices": [{"text": "def solve(x):\n    return x\n"}]}

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg_path.write_text(
                f"drive:\n  mount_point: {tmp}/no_drive\n  local_fallback_root: {tmp}\ntracking:\n  wandb_mode: disabled\n",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            handle = ModelRoleHandle(
                role="primary",
                model_id=DEFAULT_MODEL_REPO,
                model=_FakeLlama(),
                is_gguf=True,
                quantization="Q2_K",
            )
            ckpt_mgr = CheckpointManager(cfg, paths)
            logger = TelemetryLogger(cfg, paths)
            trainer = ContinualTrainer(cfg, paths, handle, ckpt_mgr, logger)
            session = ChatSession(cfg, paths, handle, telemetry_logger=logger)

            reply = session.send_message("Write solve(x)", auto_verify_code=True)
            self.assertTrue(reply["verification"]["passed"])

            outcome = RefinementOutcome(
                task_id="t1",
                prompt="Write solve(x)",
                best_code="def solve(x):\n    return x",
                best_reward=0.95,
                passed=True,
                chosen_code="def solve(x):\n    return x",
            )
            metrics = trainer.train_step([outcome])
            self.assertEqual(metrics.step, 1)
            logger.finish()

    def test_find_free_port_skips_occupied_port(self) -> None:
        import socket
        from chat.session import _find_free_port

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            busy_port = occupied.getsockname()[1]
            chosen = _find_free_port(preferred_port=busy_port, max_tries=20)
            self.assertNotEqual(chosen, busy_port)
            self.assertGreater(chosen, busy_port)

    def test_stage_gguf_resolves_symlink_path(self) -> None:
        from models.loader import ModelLoader

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob = tmp_path / "blob_sha"
            blob.write_bytes(b"gguf-data")
            link = tmp_path / "model.gguf"
            link.symlink_to(blob)

            resolved, use_mmap = ModelLoader._stage_gguf_for_local_load(link, "model.gguf")
            self.assertEqual(resolved, blob.resolve())
            self.assertTrue(use_mmap)

    def test_gguf_reasoning_fallback_and_unload_close(self) -> None:
        from models.llama_server import _parse_cuda_ver_from_name, is_valid_gguf
        from models.loader import ModelRoleHandle

        class _MockServer:
            def __init__(self) -> None:
                self.closed = False

            def create_chat_completion(self, messages, **kwargs):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "Step 1: analyze input",
                            }
                        }
                    ]
                }

            def close(self) -> None:
                self.closed = True

        srv = _MockServer()
        handle = ModelRoleHandle(role="primary", model_id="mock-gguf", model=srv, is_gguf=True)
        out = handle.chat([{"role": "user", "content": "hi"}])
        self.assertIn("[Reasoning]", out)
        self.assertIn("Step 1: analyze input", out)

        handle.unload()
        self.assertTrue(srv.closed)
        self.assertIsNone(handle.model)

        self.assertEqual(_parse_cuda_ver_from_name("llama-b13132-bin-ubuntu-cuda-12.8-x64.tar.gz"), (12, 8))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "tiny.gguf"
            bad.write_bytes(b"GGUF" + b"\x00" * 10)
            self.assertFalse(is_valid_gguf(bad))

    def test_chat_stream_message_logs_planning_thinking_and_verify(self) -> None:
        from chat.session import ChatSession
        from models.loader import ModelRoleHandle, StubCausalModel

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg_path.write_text(
                f"drive:\n  mount_point: {tmp}/no_drive\n  local_fallback_root: {tmp}\ntracking:\n  wandb_mode: disabled\n",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            handle = ModelRoleHandle(
                role="primary",
                model_id=DEFAULT_MODEL_REPO,
                model=StubCausalModel(DEFAULT_MODEL_REPO),
                is_stub=True,
            )
            session = ChatSession(cfg, paths, handle, use_stub=True)
            events = list(session.stream_message("Write solve(x)", auto_verify_code=True, emit_interval_s=0.0))

            phases = [e["phase"] for e in events]
            self.assertIn("planning", phases)
            self.assertIn("thinking", phases)
            self.assertIn("answering", phases)
            self.assertIn("verifying", phases)
            self.assertEqual(phases[-1], "done")

            final = events[-1]
            self.assertIn("[1/4] Planning", final["activity_log"])
            self.assertIn("[2/4] Reasoning & synthesis", final["activity_log"])
            self.assertIn("[4/4] Running static AST & isolated sandbox verification", final["activity_log"])
            self.assertTrue(final["verification"]["passed"])

    def test_standalone_web_ui_http_and_sse(self) -> None:
        import urllib.request
        from chat.session import ChatSession
        from chat.web_ui import launch_standalone_ui, stop_standalone_ui
        from models.loader import ModelRoleHandle, StubCausalModel

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg_path.write_text(
                f"drive:\n  mount_point: {tmp}/no_drive\n  local_fallback_root: {tmp}\ntracking:\n  wandb_mode: disabled\n",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            paths = cfg.resolve_workspace_paths(prefer_drive=False)
            paths.ensure_dirs()

            handle = ModelRoleHandle(
                role="primary",
                model_id=DEFAULT_MODEL_REPO,
                model=StubCausalModel(DEFAULT_MODEL_REPO),
                is_stub=True,
            )
            session = ChatSession(cfg, paths, handle, use_stub=True)
            info = launch_standalone_ui(session, server_port=18181)
            base_url = info["url"].rstrip("/")
            try:
                with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("Khwarizmi AI Chat", html)

                with urllib.request.urlopen(f"{base_url}/api/status", timeout=5) as resp:
                    status_data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(status_data["status"]["is_stub"])

                req = urllib.request.Request(
                    f"{base_url}/api/chat",
                    data=json.dumps({"message": "Write solve(x)", "auto_verify": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                events = []
                with urllib.request.urlopen(req, timeout=10) as resp:
                    for raw in resp:
                        line = raw.decode("utf-8").strip()
                        if line.startswith("data:"):
                            events.append(json.loads(line[5:]))
                self.assertTrue(any(e.get("phase") == "planning" for e in events))
                self.assertTrue(events[-1].get("done"))
                self.assertTrue(events[-1]["verification"]["passed"])

                save_req = urllib.request.Request(
                    f"{base_url}/api/chats/save",
                    data=json.dumps(
                        {
                            "mode": "combined",
                            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(save_req, timeout=5) as resp:
                    saved = json.loads(resp.read().decode("utf-8"))
                self.assertIn("id", saved)

                with urllib.request.urlopen(f"{base_url}/api/chats/export_all.zip", timeout=5) as resp:
                    zdata = resp.read()
                self.assertTrue(zdata.startswith(b"PK"))
            finally:
                stop_standalone_ui()


if __name__ == "__main__":
    unittest.main()
