"""Interactive multi-turn chat session with selectable models, profiles, and sandbox verification."""

from __future__ import annotations

import gc
import inspect
import json
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config.model_registry import (
    DEFAULT_MODEL_PRESET,
    MODEL_PRESETS,
    get_best_profiles,
    get_gpu_info,
    resolve_model_selection,
)
from config.settings import AgentConfig, WorkspacePaths
from models.loader import ModelLoader, ModelRoleHandle
from tracking.logger import TelemetryLogger
from training.feedback_loop import extract_python_code
from verification.sandbox_runner import SandboxRunner
from verification.validator import CodeValidator


PROFILE_SYSTEM_PROMPTS: Dict[str, str] = {
    "coding": (
        "You are Khwarizmi (Code profile), an autonomous software synthesis and formal verification assistant. "
        "Reason carefully about edge cases, types, and complexity, and provide clean, testable Python code."
    ),
    "cybersecurity": (
        "You are Khwarizmi (CyberSec profile), a defensive security audit, AppSec, and hardening assistant. "
        "Focus on accurate static/dynamic vulnerability analysis, root-cause remediation, and safe verification."
    ),
    "combined": (
        "You are Khwarizmi (Combined profile), a balanced Coding and Cybersecurity reasoning assistant. "
        "Prioritize logical rigor, static/dynamic fault detection, and verifiable code."
    ),
    "general": (
        "You are Khwarizmi (General profile), a helpful, clear, and concise AI assistant."
    ),
}


class ChatSession:
    """Manages multi-turn conversation state, model/profile switching, and sandbox verification."""

    def __init__(
        self,
        config: AgentConfig,
        paths: WorkspacePaths,
        primary_model: ModelRoleHandle,
        validator: Optional[CodeValidator] = None,
        telemetry_logger: Optional[TelemetryLogger] = None,
        use_stub: bool = False,
        session_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.paths = paths
        self.primary_model = primary_model
        self.use_stub = use_stub
        self.logger = telemetry_logger
        self.session_id = session_id or uuid.uuid4().hex[:10]
        self.history_path = paths.logs_and_audits / f"chat_{self.session_id}.jsonl"

        self.validator = validator or CodeValidator(
            validation_config=config.validation,
            sandbox_runner=SandboxRunner(config.sandbox),
        )

        self.gpu_info = get_gpu_info()
        vram = float(self.gpu_info.get("vram_gb") or 15.0) if self.gpu_info.get("ok") else 15.0
        self.profiles = get_best_profiles(vram_gb=vram)

        self.active_profile = (
            config.models.active_profile
            if config.models.active_profile in self.profiles
            else "combined"
        )
        self.active_preset = (
            config.models.model_preset
            if config.models.model_preset in MODEL_PRESETS
            else DEFAULT_MODEL_PRESET
        )
        profile_cfg = self.profiles[self.active_profile]
        self.temperature: float = float(profile_cfg["temperature"])
        self.max_tokens: int = int(profile_cfg["max_tokens"])
        self.ctx_size: int = int(profile_cfg["ctx_size"])
        self.enable_tools: bool = bool(profile_cfg["enable_tools"])

        self.messages: List[Dict[str, str]] = []
        self.last_generated_code: str = ""

    def set_profile(self, profile_key: str, apply_recommended_model: bool = False) -> Dict[str, Any]:
        """Switch active profile (coding, cybersecurity, combined, general)."""
        if profile_key not in self.profiles:
            raise ValueError(
                f"Unknown profile '{profile_key}'. Expected one of: {list(self.profiles.keys())}"
            )
        self.active_profile = profile_key
        cfg = self.profiles[profile_key]
        self.temperature = float(cfg["temperature"])
        self.max_tokens = int(cfg["max_tokens"])
        self.ctx_size = int(cfg["ctx_size"])
        self.enable_tools = bool(cfg["enable_tools"])

        if apply_recommended_model and cfg["model_preset"] != self.active_preset:
            self.switch_model(cfg["model_preset"])

        return dict(cfg)

    def switch_model(
        self,
        preset_or_repo: str,
        quant_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Hot-swap the active primary model and release previous VRAM/memory."""
        vram = float(self.gpu_info.get("vram_gb") or 15.0) if self.gpu_info.get("ok") else 15.0
        resolved = resolve_model_selection(
            preset_or_repo=preset_or_repo,
            quant_override=quant_override,
            vram_gb=vram,
        )

        # Free previous model memory / stop llama-server cleanly before loading next model
        if hasattr(self.primary_model, "unload"):
            self.primary_model.unload()
        else:
            old_model = getattr(self.primary_model, "model", None)
            self.primary_model.model = None  # type: ignore[assignment]
            del old_model
            gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        self.config.models.model_preset = resolved["preset_key"]
        self.config.models.primary_model_id = resolved["repo"]
        self.config.models.gguf_quant = resolved["quant"]
        self.active_preset = resolved["preset_key"]

        loader = ModelLoader(self.config, self.paths)
        bundle = loader.load_all(use_stub=self.use_stub)
        self.primary_model = bundle.primary

        if self.logger is not None:
            self.logger.log_audit_event("chat_model_switched", resolved)
        return resolved

    def _build_conversation_messages(self) -> List[Dict[str, str]]:
        sys_prompt = PROFILE_SYSTEM_PROMPTS.get(
            self.active_profile,
            PROFILE_SYSTEM_PROMPTS["combined"],
        )
        return [{"role": "system", "content": sys_prompt}, *self.messages]

    def _record_turn(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "model_id": self.primary_model.model_id,
            "profile": self.active_profile,
            "role": role,
            "content": content,
            "metadata": metadata or {},
        }
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def verify_code(self, code: str, tests: Optional[str] = None, prompt: str = "") -> Dict[str, Any]:
        """Run static + sandboxed dynamic verification on a Python snippet."""
        report = self.validator.validate(prompt=prompt or "verify snippet", code=code, tests=tests)
        return report.to_dict()

    def stream_message(
        self,
        user_message: str,
        auto_verify_code: bool = False,
        emit_interval_s: float = 0.2,
    ) -> Iterator[Dict[str, Any]]:
        """Stream live planning, thinking, generation, and sandbox verification progress."""
        text = user_message.strip()
        if not text:
            raise ValueError("User message cannot be empty.")

        start = time.perf_counter()
        log_entries: List[str] = []

        def _log(msg: str) -> str:
            ts = datetime.now().strftime("%H:%M:%S")
            elapsed = time.perf_counter() - start
            line = f"[{ts}] (+{elapsed:.1f}s) {msg}"
            log_entries.append(line)
            print(f"[Chat] {line}", flush=True)
            return "\n".join(log_entries)

        self.messages.append({"role": "user", "content": text})
        self._record_turn("user", text)

        _log(
            f"[1/4] Planning: profile='{self.active_profile}', model='{self.primary_model.model_id}', "
            f"history={len(self.messages) - 1} msgs"
        )
        yield {
            "done": False,
            "phase": "planning",
            "thinking": "",
            "partial_reply": "",
            "reply": "",
            "activity_log": "\n".join(log_entries),
            "extracted_code": "",
            "verification": None,
        }

        _log("[2/4] Reasoning & synthesis started...")
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        thinking_started = False
        answering_started = False
        last_emit = time.perf_counter()

        for chunk in self.primary_model.stream_chat(
            self._build_conversation_messages(),
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.config.models.top_p,
        ):
            r_del = chunk.get("reasoning_delta", "")
            c_del = chunk.get("content_delta", "")
            if r_del:
                thinking_parts.append(r_del)
                if not thinking_started:
                    thinking_started = True
                    _log("AI is thinking / planning steps...")
            if c_del:
                content_parts.append(c_del)
                if not answering_started:
                    answering_started = True
                    _log(
                        f"[3/4] Writing final response (thinking chars={sum(len(p) for p in thinking_parts)})..."
                    )

            now = time.perf_counter()
            if (now - last_emit) >= emit_interval_s or (not thinking_started and r_del) or (not answering_started and c_del):
                last_emit = now
                cur_think = "".join(thinking_parts)
                cur_content = "".join(content_parts)
                yield {
                    "done": False,
                    "phase": "answering" if answering_started else "thinking",
                    "thinking": cur_think,
                    "partial_reply": cur_content,
                    "reply": cur_content,
                    "activity_log": "\n".join(log_entries),
                    "extracted_code": "",
                    "verification": None,
                }

        thinking_full = "".join(thinking_parts).strip()
        reply = "".join(content_parts).strip()
        if not reply and thinking_full:
            reply = f"[Reasoning]\n{thinking_full}"

        self.messages.append({"role": "assistant", "content": reply})

        extracted = extract_python_code(reply)
        has_code_fence = "```" in reply
        if has_code_fence and extracted:
            self.last_generated_code = extracted

        verification: Optional[Dict[str, Any]] = None
        if auto_verify_code and self.enable_tools and "```python" in reply.lower() and extracted:
            _log("[4/4] Running static AST & isolated sandbox verification on generated Python...")
            yield {
                "done": False,
                "phase": "verifying",
                "thinking": thinking_full,
                "partial_reply": reply,
                "reply": reply,
                "activity_log": "\n".join(log_entries),
                "extracted_code": extracted,
                "verification": None,
            }
            verification = self.verify_code(extracted, prompt=text)
            sbx = verification.get("sandbox") or {}
            _log(
                f"Sandbox result: passed={verification['passed']}, "
                f"score={verification['overall_score']}, duration={sbx.get('duration_ms', 0)}ms"
            )
        else:
            _log("[4/4] Sandbox verification skipped (no auto-verify Python block).")

        _log(f"Completed turn (reply={len(reply)} chars).")
        self._record_turn(
            "assistant",
            reply,
            metadata={
                "verification_passed": verification["passed"] if verification else None,
                "thinking_chars": len(thinking_full),
                "activity_log": log_entries,
            },
        )
        yield {
            "done": True,
            "phase": "done",
            "thinking": thinking_full,
            "partial_reply": reply,
            "reply": reply,
            "model_id": self.primary_model.model_id,
            "profile": self.active_profile,
            "activity_log": "\n".join(log_entries),
            "extracted_code": extracted if has_code_fence else "",
            "verification": verification,
        }

    def send_message(
        self,
        user_message: str,
        auto_verify_code: bool = False,
    ) -> Dict[str, Any]:
        """Send a user turn, get assistant reply, and optionally run sandbox verification."""
        final_event: Dict[str, Any] = {}
        for event in self.stream_message(user_message, auto_verify_code=auto_verify_code):
            final_event = event
        return final_event

    def clear(self) -> None:
        """Reset conversation history for a fresh chat."""
        self.messages.clear()
        self.last_generated_code = ""

    def status_summary(self) -> Dict[str, Any]:
        """Return active model, profile, and GPU telemetry summary."""
        return {
            "session_id": self.session_id,
            "model_preset": self.active_preset,
            "model_id": self.primary_model.model_id,
            "quantization": self.primary_model.quantization,
            "is_gguf": self.primary_model.is_gguf,
            "is_stub": self.primary_model.is_stub,
            "profile": self.active_profile,
            "ctx_size": self.ctx_size,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "enable_tools": self.enable_tools,
            "gpu": self.gpu_info,
        }


def run_cli_chat(session: ChatSession) -> None:
    """Run an interactive terminal chat loop with slash commands for model/profile switching."""
    status = session.status_summary()
    print("=== Khwarizmi Interactive AI Chat ===")
    print(f"GPU    : {status['gpu']['summary']}")
    print(f"Model  : {status['model_preset']} -> {status['model_id']} ({status['quantization']})")
    print(f"Profile: {status['profile']} (ctx={status['ctx_size']}, temp={status['temperature']})")
    print("Commands: /models, /model <key>, /profiles, /profile <key>, /verify, /gpu, /clear, /exit\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if user_input == "/clear":
            session.clear()
            print("Conversation cleared.\n")
            continue
        if user_input == "/gpu":
            print(json.dumps(get_gpu_info(), indent=2))
            continue
        if user_input == "/models":
            for k, v in MODEL_PRESETS.items():
                mark = "*" if k == session.active_preset else " "
                print(f" {mark} {k}: {v['label']} [{v['repo']}]")
            print()
            continue
        if user_input.startswith("/model "):
            target = user_input.split(maxsplit=1)[1].strip()
            res = session.switch_model(target)
            print(f"Switched model to: {res['preset_key']} ({res['repo']}, quant={res['quant']})\n")
            continue
        if user_input == "/profiles":
            for k, v in session.profiles.items():
                mark = "*" if k == session.active_profile else " "
                print(f" {mark} {k} ({v['label']}): {v['description']}")
            print()
            continue
        if user_input.startswith("/profile "):
            target = user_input.split(maxsplit=1)[1].strip()
            cfg = session.set_profile(target)
            print(f"Switched profile to {target}: temp={cfg['temperature']}, ctx={cfg['ctx_size']}\n")
            continue
        if user_input == "/verify":
            if not session.last_generated_code:
                print("No generated Python code block found yet.\n")
                continue
            v_res = session.verify_code(session.last_generated_code)
            print(json.dumps(v_res, indent=2))
            continue

        out: Dict[str, Any] = {}
        for event in session.stream_message(user_input, auto_verify_code=session.enable_tools):
            out = event
        print(f"\nAI ({out['profile']})>\n{out['reply']}\n")
        if out.get("verification") is not None:
            v = out["verification"]
            print(
                f"[Sandbox] passed={v['passed']} | overall_score={v['overall_score']} | "
                f"diagnostics={v['diagnostics']}\n"
            )


_ACTIVE_GRADIO_DEMO: Any = None


def _find_free_port(preferred_port: int = 7860, max_tries: int = 100) -> int:
    """Return preferred_port if available, otherwise scan upward for an open TCP port."""
    for offset in range(max_tries):
        port = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def launch_gradio_chat(
    session: ChatSession,
    share: Optional[bool] = None,
    server_port: Optional[int] = None,
    prevent_thread_lock: bool = False,
) -> Any:
    """Launch an interactive Gradio web chat UI with model & profile selectors."""
    global _ACTIVE_GRADIO_DEMO
    try:
        import gradio as gr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Gradio is not installed. Run `pip install gradio` or use `--mode chat` for CLI chat."
        ) from exc

    # Close any previously running Gradio instance in this notebook/process before re-launching
    if _ACTIVE_GRADIO_DEMO is not None:
        try:
            _ACTIVE_GRADIO_DEMO.close()
        except Exception:
            pass
        _ACTIVE_GRADIO_DEMO = None
    if hasattr(gr, "close_all"):
        try:
            gr.close_all()
        except Exception:
            pass

    from colab_bootstrap import is_colab_runtime

    use_share = is_colab_runtime() if share is None else share
    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    gradio_major = int(str(getattr(gr, "__version__", "4.0")).split(".")[0] or 4)
    supports_messages_dict = ("type" in chatbot_params) or (gradio_major >= 6)

    model_choices: List[Tuple[str, str]] = [
        (f"{v['label']} ({k})", k) for k, v in MODEL_PRESETS.items()
    ]
    profile_choices: List[Tuple[str, str]] = [
        (f"{v['label']} — {v['description']}", k) for k, v in session.profiles.items()
    ]

    def _status_markdown() -> str:
        s = session.status_summary()
        mode_badge = (
            "**Mode:** `⚠️ STUB (Dummy Replies — set USE_STUB_CHAT = False in Colab Cell 7 for real AI)`"
            if s["is_stub"]
            else "**Mode:** `✅ LIVE MODEL`"
        )
        return (
            f"{mode_badge} | "
            f"**GPU:** `{s['gpu']['summary']}` | "
            f"**Model:** `{s['model_id']}` (`{s['quantization']}`) | "
            f"**Profile:** `{s['profile']}` (`ctx={s['ctx_size']}`, `temp={s['temperature']}`, `tools={s['enable_tools']}`)"
        )

    def _on_model_change(preset_key: str):
        yield f"**Status:** `⏳ Switching model to {preset_key}...`", f"[{datetime.now().strftime('%H:%M:%S')}] Switching model to '{preset_key}'..."
        res = session.switch_model(preset_key)
        yield _status_markdown(), f"[{datetime.now().strftime('%H:%M:%S')}] Loaded model '{res['repo']}' ({res['quant']})."

    def _on_profile_change(profile_key: str, auto_switch_model: bool) -> Tuple[str, float, int, bool, str, str]:
        cfg = session.set_profile(profile_key, apply_recommended_model=auto_switch_model)
        log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] Switched profile to '{profile_key}' (ctx={cfg['ctx_size']}, temp={cfg['temperature']})."
        return (
            _status_markdown(),
            float(cfg["temperature"]),
            int(cfg["max_tokens"]),
            bool(cfg["enable_tools"]),
            session.active_preset,
            log_msg,
        )

    def _format_history_with_pending(
        base_history: List[Any],
        user_msg: str,
        assistant_text: str,
    ) -> List[Any]:
        if supports_messages_dict:
            return list(base_history) + [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_text},
            ]
        return list(base_history) + [[user_msg, assistant_text]]

    def _on_send(
        message: str,
        chat_history: List[Any],
        temp: float,
        max_tok: int,
        tools_on: bool,
        auto_verify: bool,
    ):
        if not message.strip():
            yield "", chat_history, "Waiting for prompt...", ""
            return
        session.temperature = float(temp)
        session.max_tokens = int(max_tok)
        session.enable_tools = bool(tools_on)

        base_history = list(chat_history)
        for event in session.stream_message(message, auto_verify_code=auto_verify):
            phase = event["phase"]
            thinking = event.get("thinking", "")
            partial = event.get("partial_reply", "")
            log_text = event.get("activity_log", "")

            if not event["done"]:
                if partial:
                    bubble = partial
                elif thinking:
                    tail = thinking[-600:]
                    bubble = f"💭 **Planning & Thinking...**\n\n```\n{tail}\n```"
                elif phase == "verifying":
                    bubble = f"{partial}\n\n⏳ *Running sandbox verification...*"
                else:
                    bubble = f"⏳ *[{phase}] Preparing response...*"
                yield "", _format_history_with_pending(base_history, message, bubble), log_text, ""
            else:
                final_reply = event["reply"]
                if thinking and "[Reasoning]" not in final_reply:
                    final_reply = (
                        f"<details>\n<summary>💭 AI Planning / Reasoning ({len(thinking)} chars)</summary>\n\n"
                        f"{thinking}\n\n</details>\n\n{final_reply}"
                    )
                verif_text = (
                    json.dumps(event["verification"], indent=2)
                    if event["verification"] is not None
                    else "No sandbox verification run for this turn."
                )
                yield (
                    "",
                    _format_history_with_pending(base_history, message, final_reply),
                    log_text,
                    verif_text,
                )

    def _on_verify_last() -> Tuple[str, str]:
        if not session.last_generated_code:
            return "No generated Python code block available to verify.", "No code block to verify."
        res = session.verify_code(session.last_generated_code)
        log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] Manual sandbox verification: passed={res['passed']}, score={res['overall_score']}."
        return json.dumps(res, indent=2), log_msg

    def _on_clear() -> Tuple[List[Any], str, str]:
        session.clear()
        return [], "Conversation cleared. Ready.", ""

    with gr.Blocks(title="Khwarizmi AI Chat") as demo:
        gr.Markdown("# Khwarizmi AI Chat & Verification Console")
        status_md = gr.Markdown(_status_markdown())

        with gr.Row():
            model_dd = gr.Dropdown(
                choices=model_choices,
                value=session.active_preset,
                label="Select Model",
            )
            profile_dd = gr.Dropdown(
                choices=profile_choices,
                value=session.active_profile,
                label="Select Profile",
            )
            auto_model_chk = gr.Checkbox(
                value=False,
                label="Auto-switch model when changing profile",
            )

        with gr.Row():
            temp_slider = gr.Slider(0.0, 1.2, value=session.temperature, step=0.05, label="Temperature")
            max_tok_slider = gr.Slider(128, 8192, value=session.max_tokens, step=128, label="Max Tokens")
            tools_chk = gr.Checkbox(value=session.enable_tools, label="Enable Sandbox Tools")
            auto_verify_chk = gr.Checkbox(value=True, label="Auto-verify Python blocks")

        chatbot_kwargs: Dict[str, Any] = {"label": "Conversation", "height": 420}
        if "type" in chatbot_params:
            chatbot_kwargs["type"] = "messages"
        chatbot = gr.Chatbot(**chatbot_kwargs)
        msg_box = gr.Textbox(
            placeholder="Ask a coding, cybersecurity, or general question...",
            label="Message",
            lines=2,
        )
        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            verify_btn = gr.Button("Verify Last Code in Sandbox")
            clear_btn = gr.Button("Clear Chat")

        activity_box = gr.Textbox(
            value="Ready. Send a message to see live AI planning, thinking, and verification logs.",
            label="AI Activity & Planning Log (Live)",
            lines=6,
            interactive=False,
        )
        verif_out = gr.Code(label="Sandbox Verification Output", language="json")

        model_dd.change(_on_model_change, inputs=[model_dd], outputs=[status_md, activity_box])
        profile_dd.change(
            _on_profile_change,
            inputs=[profile_dd, auto_model_chk],
            outputs=[status_md, temp_slider, max_tok_slider, tools_chk, model_dd, activity_box],
        )
        send_btn.click(
            _on_send,
            inputs=[msg_box, chatbot, temp_slider, max_tok_slider, tools_chk, auto_verify_chk],
            outputs=[msg_box, chatbot, activity_box, verif_out],
        )
        msg_box.submit(
            _on_send,
            inputs=[msg_box, chatbot, temp_slider, max_tok_slider, tools_chk, auto_verify_chk],
            outputs=[msg_box, chatbot, activity_box, verif_out],
        )
        verify_btn.click(_on_verify_last, outputs=[verif_out, activity_box])
        clear_btn.click(_on_clear, outputs=[chatbot, activity_box, verif_out])

    if hasattr(demo, "queue"):
        demo.queue()

    chosen_port = _find_free_port(server_port or 7860)
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: Dict[str, Any] = {
        "share": use_share,
        "server_port": chosen_port if chosen_port > 0 else None,
        "prevent_thread_lock": prevent_thread_lock,
    }
    if "inline" in launch_params:
        launch_kwargs["inline"] = is_colab_runtime()
    if "debug" in launch_params and is_colab_runtime():
        launch_kwargs["debug"] = True
    _ACTIVE_GRADIO_DEMO = demo
    demo.launch(**launch_kwargs)
    return demo
