"""Configurable open-weights model loader with quantization, LoRA, and Drive resume support."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.settings import AgentConfig, WorkspacePaths

logger = logging.getLogger(__name__)


class StubCausalModel:
    """Deterministic lightweight model stub for CPU testing and dry-run verification."""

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

    def score_text(self, prompt: str, candidate: str) -> float:
        digest = hashlib.sha256(f"{prompt}\n{candidate}".encode("utf-8")).hexdigest()
        # Deterministic score in [0.55, 0.95]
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
    """Wrapper holding a model, tokenizer, and metadata for one configured role."""

    role: str
    model_id: str
    model: Any
    tokenizer: Any = None
    is_peft: bool = False
    is_stub: bool = False
    quantization: str = "none"
    device: str = "cpu"
    adapter_path: Optional[Path] = None

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> str:
        """Generate text from either a Hugging Face causal LM or a stub model."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            return self.model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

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

    def embed(self, text: str) -> Optional[List[float]]:
        """Compute a pooled normalized embedding vector if supported by the model."""
        if self.is_stub or isinstance(self.model, StubCausalModel):
            return self.model.embed_text(text)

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
    """Loads configured primary, validator, and RL critic models with resume support."""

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
            quantization=effective_quant,
            device=device,
            adapter_path=loaded_adapter_path,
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

        primary = self._load_hf_causal_role(
            role="primary",
            model_id=self.config.models.primary_model_id,
            apply_lora=True,
            resume_adapter_path=effective_adapter,
        )

        validator = None
        if self.config.models.validator_model_id:
            validator = self._load_hf_causal_role(
                role="validator",
                model_id=self.config.models.validator_model_id,
                apply_lora=False,
            )

        rl_critic = None
        if self.config.models.rl_critic_model_id:
            rl_critic = self._load_hf_causal_role(
                role="rl_critic",
                model_id=self.config.models.rl_critic_model_id,
                apply_lora=False,
            )

        return LoadedModelBundle(
            primary=primary,
            validator=validator,
            rl_critic=rl_critic,
            metadata={
                "mode": "transformers",
                "hf_cache": str(self.paths.hf_cache),
                "resumed_adapter": str(effective_adapter) if effective_adapter else None,
            },
        )
