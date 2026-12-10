"""Configurable open-weights & GGUF model loader with quantization, LoRA, chat, and Drive resume."""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from config.model_registry import (
    get_best_profiles,
    get_gpu_info,
    is_gguf_model_id,
    resolve_model_selection,
    select_gguf_filename,
)
from config.settings import AgentConfig, WorkspacePaths

logger = logging.getLogger(__name__)


def _format_chat_prompt(messages: List[Dict[str, str]]) -> str:
    """Format OpenAI-style chat messages into a clean plain-text prompt fallback."""
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user").strip().upper()
        content = msg.get("content", "").strip()
        parts.append(f"[{role}]\n{content}")
    parts.append("[ASSISTANT]\n")
    return "\n\n".join(parts)


class StubCausalModel:
    """Deterministic lightweight model stub for CPU testing, chat dry-runs, and CI."""

    def __init__(self, model_id: str, responder: Optional[Callable[[str], str]] = None) -> None:
        self.model_id = model_id
        self._responder = responder
        self.saved_paths: List[str] = []
        self.weights: Dict[str, float] = {"adapter_scale": 1.0, "bias": 0.0}

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self._responder is not None:
            return self._responder(prompt)
        return (
            "```python\n"
            "def solve(x):\n"
            "    return x\n"
            "```\n"
        )

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        last_user = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        if self._responder is not None:
            return self._responder(last_user)
        return (
            f"[Stub:{self.model_id}] Received: {last_user[:160]}\n\n"
            "```python\n"
            "def solve(x):\n"
            "    return x\n"
            "```\n"
        )

    def score_text(self, prompt: str, candidate: str) -> float:
        digest = hashlib.sha256(f"{prompt}\n{candidate}".encode("utf-8")).hexdigest()
        return 0.55 + (int(digest[:4], 16) / 65535.0) * 0.40

    def embed_text(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[:16]]

    def save_pretrained(self, save_directory: str | Path) -> None:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "stub_adapter.json").write_text(
            f'{{"model_id": "{self.model_id}", "adapter_scale": {self.weights["adapter_scale"]}}}\n',
            encoding="utf-8",
        )
        self.saved_paths.append(str(out))


@dataclass
class ModelRoleHandle:
    """Wrapper holding a model (HF, GGUF, or Stub), tokenizer, and metadata for one role."""

    role: str
    model_id: str
    model: Any
    tokenizer: Any = None
    is_peft: bool = False
    is_stub: bool = False
    is_gguf: bool = False
    quantization: str = "none"
    device: str = "cpu"
    adapter_path: Optional[Path] = None
    gguf_file: Optional[Path] = None

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> str:
        """Generate text from a stub, GGUF llama.cpp model, or Hugging Face causal LM."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            return self.model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

        if self.is_gguf:
            resp = self.model.create_completion(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            choices = resp.get("choices", [])
            return choices[0].get("text", "") if choices else ""

        import torch  # type: ignore

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        target_device = getattr(self.model, "device", self.device)
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        do_sample = temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> str:
        """Run multi-turn chat completion using the active backend."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            return self.model.chat(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

        if self.is_gguf:
            resp = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            choices = resp.get("choices", [])
            if choices:
                msg = choices[0].get("message", {}) or {}
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                if content:
                    return content
                if reasoning:
                    return f"[Reasoning]\n{reasoning}"
            return ""

        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt = _format_chat_prompt(messages)
        else:
            prompt = _format_chat_prompt(messages)

        return self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> Iterator[Dict[str, str]]:
        """Stream incremental reasoning/content chunks across Stub, GGUF, or HF backends."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            last_user = next(
                (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            yield {
                "reasoning_delta": f"Planning solution for: {last_user[:120]}...",
                "content_delta": "",
            }
            full_reply = self.model.chat(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            yield {"reasoning_delta": "", "content_delta": full_reply}
            return

        if self.is_gguf:
            if hasattr(self.model, "stream_chat_completion"):
                yielded = False
                for chunk in self.model.stream_chat_completion(
                    messages=messages,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                ):
                    yielded = True
                    yield chunk
                if yielded:
                    return

            try:
                stream_iter = self.model.create_chat_completion(
                    messages=messages,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stream=True,
                )
                if isinstance(stream_iter, dict):
                    choices = stream_iter.get("choices", [])
                    if choices:
                        msg = choices[0].get("message", {}) or {}
                        r_full = msg.get("reasoning_content") or ""
                        c_full = msg.get("content") or ""
                        if r_full or c_full:
                            yield {"reasoning_delta": str(r_full), "content_delta": str(c_full)}
                    return
                for chunk in stream_iter:
                    choices = chunk.get("choices", []) if isinstance(chunk, dict) else []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}) or {}
                    r_del = delta.get("reasoning_content") or ""
                    c_del = delta.get("content") or ""
                    if r_del or c_del:
                        yield {"reasoning_delta": str(r_del), "content_delta": str(c_del)}
                return
            except TypeError:
                pass

        reply = self.chat(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        yield {"reasoning_delta": "", "content_delta": reply}

    def unload(self) -> None:
        """Release underlying model resources and close llama-server if active."""
        if self.model is not None:
            close_fn = getattr(self.model, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self.model = None
        self.tokenizer = None
        gc.collect()

    def embed(self, text: str) -> Optional[List[float]]:
        """Compute a pooled normalized embedding vector if supported by the model."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            return self.model.embed_text(text)

        if self.is_gguf:
            if hasattr(self.model, "embed"):
                try:
                    vec = self.model.embed(text)
                    if isinstance(vec, list) and vec and isinstance(vec[0], list):
                        vec = vec[0]
                    return [float(x) for x in vec] if vec else None
                except Exception:
                    return None
            return None

        if self.tokenizer is None:
            return None
        import torch  # type: ignore

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        target_device = getattr(self.model, "device", self.device)
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None and getattr(outputs, "hidden_states", None):
                hidden = outputs.hidden_states[-1]
            if hidden is None:
                return None
            pooled = hidden.mean(dim=1).squeeze(0)
            norm = pooled.norm(p=2).clamp(min=1e-8)
            return (pooled / norm).detach().cpu().tolist()


@dataclass
class LoadedModelBundle:
    """Collection of active model handles configured for the current project."""

    primary: ModelRoleHandle
    validator: Optional[ModelRoleHandle] = None
    rl_critic: Optional[ModelRoleHandle] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelLoader:
    """Loads configured primary, validator, and RL critic models (GGUF, HF Transformers, or Stub)."""

    def __init__(self, config: AgentConfig, paths: WorkspacePaths) -> None:
        self.config = config
        self.paths = paths

    def _resolve_dtype(self) -> Any:
        import torch  # type: ignore

        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        req = self.config.models.torch_dtype
        if req == "auto":
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            if torch.cuda.is_available():
                return torch.float16
            return torch.float32
        return mapping.get(req, torch.float32)

    def _build_quantization_config(self) -> tuple[Any, str]:
        quant = self.config.models.quantization
        if quant == "none":
            return None, "none"
        try:
            import torch  # type: ignore
            from transformers import BitsAndBytesConfig  # type: ignore
        except ImportError:
            logger.warning("bitsandbytes/transformers unavailable; disabling quantization.")
            return None, "none"

        if not torch.cuda.is_available():
            logger.warning("CUDA not available; falling back from %s quantization to none.", quant)
            return None, "none"

        if quant == "4bit":
            return (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self._resolve_dtype(),
                ),
                "4bit",
            )
        return BitsAndBytesConfig(load_in_8bit=True), "8bit"

    @staticmethod
    def _estimate_gguf_gpu_layers(configured_layers: int, gpu_info: Dict[str, Any], model_id: str) -> int:
        if not gpu_info.get("ok"):
            return 0
        if configured_layers >= 0:
            return configured_layers
        vram_gb = float(gpu_info.get("vram_gb", 0.0))
        if vram_gb >= 22.0:
            return -1  # Offload all layers on 24GB+ GPUs (L4 / A100 / 3090)
        # On 15-16GB T4, offload partial layers and allow automatic CPU RAM offload for 27B/35B MoE
        if "35b" in model_id.lower() or "cyberstrike" in model_id.lower():
            return 22
        return 44

    @staticmethod
    def _stage_gguf_for_local_load(gguf_path: Path, display_name: str) -> tuple[Path, bool]:
        """Resolve HF symlinks and stage Drive-hosted GGUFs onto local SSD to avoid FUSE mmap errors."""
        resolved = Path(os.path.realpath(str(gguf_path)))
        if not resolved.exists():
            raise FileNotFoundError(f"GGUF file does not exist: {resolved}")

        is_drive_fuse = str(resolved).startswith("/content/drive") or str(gguf_path).startswith("/content/drive")
        if not is_drive_fuse:
            return resolved, True

        local_dir = Path("/tmp/khwarizmi_gguf")
        local_dir.mkdir(parents=True, exist_ok=True)
        local_path = local_dir / display_name
        src_size = resolved.stat().st_size

        if local_path.exists() and local_path.stat().st_size == src_size:
            print(f"Using locally staged GGUF: {local_path}", flush=True)
            return local_path, True

        free_bytes = shutil.disk_usage(local_dir).free
        if free_bytes > src_size + (2 * 1024**3):
            print(
                f"Staging {display_name} ({src_size / (1024**3):.2f} GB) from Google Drive to local SSD...",
                flush=True,
            )
            tmp_copy = local_path.with_suffix(".tmp")
            shutil.copyfile(resolved, tmp_copy)
            tmp_copy.replace(local_path)
            return local_path, True

        print(
            "Insufficient local SSD space to stage GGUF; loading directly from Drive with use_mmap=False.",
            flush=True,
        )
        return resolved, False

    def _load_gguf_role(
        self,
        role: str,
        model_id: str,
        quant_override: Optional[str] = None,
        filename_override: Optional[str] = None,
    ) -> ModelRoleHandle:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore
        from models.llama_server import LlamaServerClient, detect_vram_gb, is_valid_gguf

        gpu_info = get_gpu_info()
        vram_gb = float(gpu_info.get("vram_gb", 15.0)) if gpu_info.get("ok") else 0.0
        selection = resolve_model_selection(
            model_id,
            quant_override=quant_override or self.config.models.gguf_quant,
            vram_gb=vram_gb or 15.0,
        )
        repo_id = selection["repo"]
        target_quant = selection["quant"]

        local_path = Path(model_id)
        if local_path.exists() and local_path.is_file():
            gguf_path = local_path
        else:
            api = HfApi()
            repo_files = api.list_repo_files(repo_id=repo_id)
            chosen_file = filename_override or self.config.models.gguf_filename
            if not chosen_file:
                chosen_file = select_gguf_filename(repo_files, target_quant)
            if not chosen_file:
                raise FileNotFoundError(f"No .gguf files found in Hugging Face repo '{repo_id}'.")

            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=chosen_file,
                cache_dir=str(self.paths.hf_cache),
            )
            gguf_path = Path(downloaded)
            if not is_valid_gguf(gguf_path):
                logger.warning("Invalid or incomplete GGUF at %s; re-downloading.", gguf_path)
                gguf_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=chosen_file,
                        cache_dir=str(self.paths.hf_cache),
                        force_download=True,
                    )
                )

        load_path, use_mmap = self._stage_gguf_for_local_load(gguf_path, gguf_path.name)

        profiles = get_best_profiles(vram_gb if gpu_info.get("ok") else 15.0)
        profile_cfg = profiles.get(self.config.models.active_profile, profiles["combined"])
        n_ctx = (
            int(profile_cfg["ctx_size"])
            if self.config.models.auto_tune_from_gpu
            else int(self.config.models.max_seq_length)
        )
        n_gpu_layers = self._estimate_gguf_gpu_layers(
            self.config.models.n_gpu_layers,
            gpu_info,
            repo_id,
        )

        llm: Any = None
        is_mocked_hub = "unittest.mock" in type(hf_hub_download).__module__
        if not is_mocked_hub and sys.platform.startswith("linux") and (gpu_info.get("ok") or detect_vram_gb() > 0):
            print(
                f"Starting llama-server CUDA backend for {load_path.name} (n_ctx={n_ctx}, n_gpu_layers={n_gpu_layers})...",
                flush=True,
            )
            try:
                llm = LlamaServerClient(
                    model_path=str(load_path),
                    n_ctx=n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    model_id=repo_id,
                )
            except Exception as srv_err:
                logger.warning("LlamaServerClient failed (%s); falling back to llama_cpp.", srv_err)
                llm = None

        if llm is None:
            import llama_cpp  # type: ignore
            from llama_cpp import Llama  # type: ignore

            supports_gpu_offload = True
            if hasattr(llama_cpp, "llama_supports_gpu_offload"):
                try:
                    supports_gpu_offload = bool(llama_cpp.llama_supports_gpu_offload())
                except Exception:
                    supports_gpu_offload = True
            if n_gpu_layers != 0 and not supports_gpu_offload:
                print(
                    "Warning: Installed llama-cpp-python lacks CUDA offload support; falling back to n_gpu_layers=0 (CPU).",
                    flush=True,
                )
                n_gpu_layers = 0

            print(
                f"Loading GGUF model {load_path.name} (n_ctx={n_ctx}, n_gpu_layers={n_gpu_layers}, use_mmap={use_mmap})...",
                flush=True,
            )
            attempts = [
                (n_ctx, n_gpu_layers, use_mmap, False),
                (min(n_ctx, 4096), 16 if n_gpu_layers != 0 else 0, False, False),
                (min(n_ctx, 4096), 0, False, True),
            ]
            last_err: Optional[Exception] = None
            for idx, (ctx_try, layers_try, mmap_try, verbose_try) in enumerate(attempts):
                try:
                    llm = Llama(
                        model_path=str(load_path),
                        n_ctx=ctx_try,
                        n_gpu_layers=layers_try,
                        use_mmap=mmap_try,
                        verbose=verbose_try,
                    )
                    n_gpu_layers = layers_try
                    break
                except Exception as err:
                    last_err = err
                    if idx + 1 < len(attempts):
                        next_ctx, next_layers, next_mmap, _ = attempts[idx + 1]
                        print(
                            f"GGUF load attempt {idx + 1} failed ({err}); retrying with n_ctx={next_ctx}, n_gpu_layers={next_layers}, use_mmap={next_mmap}...",
                            flush=True,
                        )

            if llm is None and last_err is not None:
                raise last_err
        device = f"cuda (n_gpu_layers={n_gpu_layers})" if n_gpu_layers != 0 else "cpu"
        return ModelRoleHandle(
            role=role,
            model_id=repo_id,
            model=llm,
            tokenizer=None,
            is_peft=False,
            is_stub=False,
            is_gguf=True,
            quantization=target_quant,
            device=device,
            gguf_file=gguf_path,
        )

    def _load_hf_causal_role(
        self,
        role: str,
        model_id: str,
        apply_lora: bool = False,
        resume_adapter_path: Optional[Path] = None,
    ) -> ModelRoleHandle:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        cache_dir = str(self.paths.hf_cache)
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            trust_remote_code=self.config.models.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config, effective_quant = self._build_quantization_config()
        model_kwargs: Dict[str, Any] = {
            "cache_dir": cache_dir,
            "trust_remote_code": self.config.models.trust_remote_code,
            "device_map": self.config.models.device_map if torch.cuda.is_available() else None,
        }
        if bnb_config is not None:
            model_kwargs["quantization_config"] = bnb_config
        else:
            model_kwargs["torch_dtype"] = self._resolve_dtype()

        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        is_peft = False
        loaded_adapter_path: Optional[Path] = None

        if apply_lora and self.config.models.lora.enabled:
            try:
                from peft import (  # type: ignore
                    LoraConfig,
                    PeftModel,
                    get_peft_model,
                    prepare_model_for_kbit_training,
                )

                if effective_quant in {"4bit", "8bit"}:
                    model = prepare_model_for_kbit_training(model)

                if resume_adapter_path and resume_adapter_path.exists():
                    logger.info("Resuming %s LoRA adapter from %s", role, resume_adapter_path)
                    model = PeftModel.from_pretrained(model, str(resume_adapter_path), is_trainable=True)
                    loaded_adapter_path = resume_adapter_path
                else:
                    lora_cfg = LoraConfig(
                        r=self.config.models.lora.r,
                        lora_alpha=self.config.models.lora.lora_alpha,
                        lora_dropout=self.config.models.lora.lora_dropout,
                        bias=self.config.models.lora.bias,
                        task_type="CAUSAL_LM",
                        target_modules=list(self.config.models.lora.target_modules),
                    )
                    model = get_peft_model(model, lora_cfg)
                is_peft = True
            except ImportError:
                logger.warning("peft not installed; %s loaded without LoRA adapters.", role)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return ModelRoleHandle(
            role=role,
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            is_peft=is_peft,
            is_stub=False,
            is_gguf=False,
            quantization=effective_quant,
            device=device,
            adapter_path=loaded_adapter_path,
        )

    def _load_role(
        self,
        role: str,
        model_id: str,
        apply_lora: bool = False,
        resume_adapter_path: Optional[Path] = None,
    ) -> ModelRoleHandle:
        if is_gguf_model_id(model_id):
            return self._load_gguf_role(role=role, model_id=model_id)
        return self._load_hf_causal_role(
            role=role,
            model_id=model_id,
            apply_lora=apply_lora,
            resume_adapter_path=resume_adapter_path,
        )

    def load_all(
        self,
        resume_adapter_path: Optional[Path] = None,
        use_stub: bool = False,
        stub_responder: Optional[Callable[[str], str]] = None,
    ) -> LoadedModelBundle:
        """Load primary model and any configured optional validator / RL critic models."""
        if use_stub:
            primary = ModelRoleHandle(
                role="primary",
                model_id=self.config.models.primary_model_id,
                model=StubCausalModel(self.config.models.primary_model_id, responder=stub_responder),
                is_stub=True,
                adapter_path=resume_adapter_path,
            )
            validator = (
                ModelRoleHandle(
                    role="validator",
                    model_id=self.config.models.validator_model_id,
                    model=StubCausalModel(self.config.models.validator_model_id),
                    is_stub=True,
                )
                if self.config.models.validator_model_id
                else None
            )
            critic = (
                ModelRoleHandle(
                    role="rl_critic",
                    model_id=self.config.models.rl_critic_model_id,
                    model=StubCausalModel(self.config.models.rl_critic_model_id),
                    is_stub=True,
                )
                if self.config.models.rl_critic_model_id
                else None
            )
            return LoadedModelBundle(
                primary=primary,
                validator=validator,
                rl_critic=critic,
                metadata={"mode": "stub"},
            )

        default_adapter = self.paths.weights_and_adapters / "primary_adapter"
        effective_adapter = resume_adapter_path or (default_adapter if default_adapter.exists() else None)

        primary = self._load_role(
            role="primary",
            model_id=self.config.models.primary_model_id,
            apply_lora=True,
            resume_adapter_path=effective_adapter,
        )

        validator = None
        if self.config.models.validator_model_id:
            validator = self._load_role(
                role="validator",
                model_id=self.config.models.validator_model_id,
                apply_lora=False,
            )

        rl_critic = None
        if self.config.models.rl_critic_model_id:
            rl_critic = self._load_role(
                role="rl_critic",
                model_id=self.config.models.rl_critic_model_id,
                apply_lora=False,
            )

        return LoadedModelBundle(
            primary=primary,
            validator=validator,
            rl_critic=rl_critic,
            metadata={
                "mode": "gguf" if primary.is_gguf else "transformers",
                "hf_cache": str(self.paths.hf_cache),
                "resumed_adapter": str(effective_adapter) if effective_adapter else None,
                "gguf_file": str(primary.gguf_file) if primary.gguf_file else None,
            },
        )
