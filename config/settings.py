"""Centralized YAML + environment configuration loader and workspace path resolver."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.model_registry import (
    DEFAULT_MODEL_PRESET,
    DEFAULT_MODEL_REPO,
    MODEL_PRESETS,
    resolve_model_selection,
)

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback parser handles environments without PyYAML
    yaml = None


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar YAML token into a Python primitive."""
    val = raw.strip()
    if not val or val in {"null", "~", "None"}:
        return None
    if val in {"true", "True"}:
        return True
    if val in {"false", "False"}:
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        if "." in val or "e" in val.lower():
            return float(val)
        return int(val)
    except ValueError:
        return val


def _strip_inline_comment(line: str) -> str:
    """Strip # comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML subset parser used when PyYAML is absent."""
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Any]] = [(-1, root)]
    raw_lines = text.splitlines()

    cleaned: List[tuple[int, str]] = []
    for raw in raw_lines:
        stripped_comment = _strip_inline_comment(raw).rstrip()
        if not stripped_comment.strip():
            continue
        indent = len(stripped_comment) - len(stripped_comment.lstrip(" "))
        cleaned.append((indent, stripped_comment.strip()))

    for i, (indent, content) in enumerate(cleaned):
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item_val = _parse_scalar(content[2:])
            if isinstance(parent, list):
                parent.append(item_val)
            continue

        if ":" not in content:
            continue
        key, _, rest = content.partition(":")
        key = key.strip()
        rest = rest.strip()

        if rest == "":
            # Peek next line to decide whether nested container is a list or dict
            next_is_list = i + 1 < len(cleaned) and cleaned[i + 1][1].startswith("- ")
            container: Any = [] if next_is_list else {}
            if isinstance(parent, dict):
                parent[key] = container
            stack.append((indent, container))
        else:
            if isinstance(parent, dict):
                parent[key] = _parse_scalar(rest)

    return root


def _load_yaml_dict(path: Path) -> Dict[str, Any]:
    """Load YAML file as a dictionary using PyYAML or the fallback parser."""
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text) or {}
    else:
        loaded = _fallback_yaml_load(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(loaded).__name__}")
    return loaded


def _dump_yaml_dict(data: Dict[str, Any]) -> str:
    """Serialize configuration dictionary to YAML (or formatted YAML-compatible text)."""
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    lines: List[str] = []

    def _emit(obj: Any, indent: int = 0) -> None:
        pad = "  " * indent
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    if isinstance(v, list) and not v:
                        lines.append(f"{pad}{k}: []")
                    elif isinstance(v, dict) and not v:
                        lines.append(f"{pad}{k}: {{}}")
                    else:
                        lines.append(f"{pad}{k}:")
                        _emit(v, indent + 1)
                elif v is None:
                    lines.append(f"{pad}{k}: null")
                elif isinstance(v, bool):
                    lines.append(f"{pad}{k}: {'true' if v else 'false'}")
                elif isinstance(v, str):
                    lines.append(f"{pad}{k}: {json.dumps(v)}")
                else:
                    lines.append(f"{pad}{k}: {v}")
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, (dict, list)):
                    lines.append(f"{pad}-")
                    _emit(item, indent + 1)
                elif isinstance(item, str):
                    lines.append(f"{pad}- {json.dumps(item)}")
                else:
                    lines.append(f"{pad}- {item}")

    _emit(data)
    return "\n".join(lines) + "\n"


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class ModelConfig:
    primary_model_id: str = DEFAULT_MODEL_REPO
    model_preset: str = DEFAULT_MODEL_PRESET
    gguf_quant: str = "AUTO"
    gguf_filename: Optional[str] = None
    n_gpu_layers: int = -1
    active_profile: str = "combined"
    auto_tune_from_gpu: bool = True
    validator_model_id: Optional[str] = None
    rl_critic_model_id: Optional[str] = None
    quantization: str = "4bit"
    torch_dtype: str = "auto"
    device_map: str = "auto"
    trust_remote_code: bool = False
    max_seq_length: int = 8192
    max_new_tokens: int = 2048
    temperature: float = 0.2
    top_p: float = 0.95
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class DriveSubdirsConfig:
    checkpoints: str = "checkpoints"
    weights_and_adapters: str = "weights_and_adapters"
    datasets: str = "datasets"
    logs_and_audits: str = "logs_and_audits"
    snapshots: str = "snapshots"
    hf_cache: str = "weights_and_adapters/hf_cache"


@dataclass
class DriveConfig:
    mount_point: str = "/content/drive"
    project_root: str = "khwarizmi_agent"
    local_fallback_root: str = "./.khwarizmi_workspace"
    subdirs: DriveSubdirsConfig = field(default_factory=DriveSubdirsConfig)


@dataclass
class SandboxConfig:
    mode: str = "subprocess"
    timeout_seconds: float = 15.0
    max_memory_mb: int = 512
    max_cpu_seconds: int = 10
    max_file_size_mb: int = 16
    max_processes: int = 32
    network_disabled: bool = True
    docker_image: str = "python:3.11-slim"
    enforce_ast_boundaries: bool = True
    blocked_imports: List[str] = field(
        default_factory=lambda: [
            "ctypes",
            "socket",
            "http",
            "urllib",
            "requests",
            "subprocess",
            "shutil",
            "multiprocessing",
            "pty",
        ]
    )
    blocked_calls: List[str] = field(
        default_factory=lambda: [
            "eval",
            "exec",
            "compile",
            "__import__",
            "os.system",
            "os.popen",
            "os.fork",
            "os.kill",
        ]
    )


@dataclass
class ValidationWeightsConfig:
    sandbox_pass: float = 0.45
    test_ratio: float = 0.20
    static_quality: float = 0.15
    semantic_alignment: float = 0.10
    critic_reward: float = 0.10


@dataclass
class ValidationConfig:
    enable_static_analysis: bool = True
    enable_dynamic_tests: bool = True
    enable_semantic_model: bool = True
    max_cyclomatic_complexity: int = 15
    max_ast_depth: int = 25
    weights: ValidationWeightsConfig = field(default_factory=ValidationWeightsConfig)


@dataclass
class TrainingConfig:
    algorithm: str = "grpo"
    max_refinement_steps: int = 3
    num_generations_per_prompt: int = 4
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    kl_beta: float = 0.04
    clip_epsilon: float = 0.2
    anchor_l2_weight: float = 0.01
    replay_buffer_capacity: int = 2000
    replay_ratio: float = 0.3
    checkpoint_every_steps: int = 10
    max_checkpoints_to_keep: int = 5
    auto_resume: bool = True


@dataclass
class TrackingConfig:
    wandb_enabled: bool = True
    wandb_project: str = "khwarizmi-closed-loop"
    wandb_entity: Optional[str] = None
    wandb_mode: str = "auto"
    log_every_steps: int = 1


@dataclass
class SnapshotConfig:
    archive_format: str = "tar.gz"
    include_hf_cache: bool = False
    require_stable_tag: bool = False


@dataclass
class WorkspacePaths:
    """Resolved filesystem paths for the persistent workspace."""

    root: Path
    checkpoints: Path
    weights_and_adapters: Path
    datasets: Path
    logs_and_audits: Path
    snapshots: Path
    hf_cache: Path
    is_drive_mounted: bool = False

    def ensure_dirs(self) -> None:
        """Create all persistent workspace directories if they do not exist."""
        for path in (
            self.root,
            self.checkpoints,
            self.weights_and_adapters,
            self.datasets,
            self.logs_and_audits,
            self.snapshots,
            self.hf_cache,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class AgentConfig:
    project_name: str = "khwarizmi-agent"
    version: str = "0.1.0"
    stability_tag: str = "dev"
    seed: int = 42
    models: ModelConfig = field(default_factory=ModelConfig)
    drive: DriveConfig = field(default_factory=DriveConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    snapshot: SnapshotConfig = field(default_factory=SnapshotConfig)
    config_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("config_path", None)
        return payload

    def resolve_workspace_paths(self, prefer_drive: bool = True) -> WorkspacePaths:
        """Resolve persistent directories under mounted Google Drive or local fallback."""
        mount = Path(self.drive.mount_point)
        mydrive = mount / "MyDrive"
        drive_available = prefer_drive and mydrive.exists() and mydrive.is_dir()

        if drive_available:
            root = mydrive / self.drive.project_root
        else:
            root = Path(self.drive.local_fallback_root).expanduser().resolve() / self.drive.project_root

        sub = self.drive.subdirs
        return WorkspacePaths(
            root=root,
            checkpoints=root / sub.checkpoints,
            weights_and_adapters=root / sub.weights_and_adapters,
            datasets=root / sub.datasets,
            logs_and_audits=root / sub.logs_and_audits,
            snapshots=root / sub.snapshots,
            hf_cache=root / sub.hf_cache,
            is_drive_mounted=drive_available,
        )


def _apply_env_overrides(cfg: AgentConfig) -> None:
    """Apply KHWARIZMI_* environment variable overrides without mutating config.yaml."""
    env = os.environ
    str_overrides = {
        "KHWARIZMI_PROJECT_NAME": ("project_name",),
        "KHWARIZMI_VERSION": ("version",),
        "KHWARIZMI_STABILITY_TAG": ("stability_tag",),
        "KHWARIZMI_MODEL_PRESET": ("models", "model_preset"),
        "KHWARIZMI_GGUF_QUANT": ("models", "gguf_quant"),
        "KHWARIZMI_GGUF_FILENAME": ("models", "gguf_filename"),
        "KHWARIZMI_ACTIVE_PROFILE": ("models", "active_profile"),
        "KHWARIZMI_PRIMARY_MODEL_ID": ("models", "primary_model_id"),
        "KHWARIZMI_VALIDATOR_MODEL_ID": ("models", "validator_model_id"),
        "KHWARIZMI_RL_CRITIC_MODEL_ID": ("models", "rl_critic_model_id"),
        "KHWARIZMI_QUANTIZATION": ("models", "quantization"),
        "KHWARIZMI_TORCH_DTYPE": ("models", "torch_dtype"),
        "KHWARIZMI_DRIVE_MOUNT_POINT": ("drive", "mount_point"),
        "KHWARIZMI_DRIVE_PROJECT_ROOT": ("drive", "project_root"),
        "KHWARIZMI_LOCAL_FALLBACK_ROOT": ("drive", "local_fallback_root"),
        "KHWARIZMI_SANDBOX_MODE": ("sandbox", "mode"),
        "KHWARIZMI_ALGORITHM": ("training", "algorithm"),
        "KHWARIZMI_WANDB_PROJECT": ("tracking", "wandb_project"),
        "KHWARIZMI_WANDB_ENTITY": ("tracking", "wandb_entity"),
        "KHWARIZMI_WANDB_MODE": ("tracking", "wandb_mode"),
    }
    for env_key, attr_path in str_overrides.items():
        if env_key in env:
            raw_val = env[env_key].strip()
            parsed: Optional[str] = None if raw_val.lower() in {"", "null", "none"} else raw_val
            target: Any = cfg
            for part in attr_path[:-1]:
                target = getattr(target, part)
            setattr(target, attr_path[-1], parsed)

    # If a preset override was supplied without an explicit primary_model_id override, sync repo
    if "KHWARIZMI_MODEL_PRESET" in env and "KHWARIZMI_PRIMARY_MODEL_ID" not in env:
        preset = cfg.models.model_preset
        if preset in MODEL_PRESETS:
            resolved = resolve_model_selection(preset, quant_override=env.get("KHWARIZMI_GGUF_QUANT"))
            cfg.models.primary_model_id = resolved["repo"]
            if "KHWARIZMI_GGUF_QUANT" not in env:
                cfg.models.gguf_quant = MODEL_PRESETS[preset]["quant"]

    if "KHWARIZMI_N_GPU_LAYERS" in env:
        cfg.models.n_gpu_layers = int(env["KHWARIZMI_N_GPU_LAYERS"])

    if "KHWARIZMI_SANDBOX_TIMEOUT" in env:
        cfg.sandbox.timeout_seconds = float(env["KHWARIZMI_SANDBOX_TIMEOUT"])
    if "KHWARIZMI_LEARNING_RATE" in env:
        cfg.training.learning_rate = float(env["KHWARIZMI_LEARNING_RATE"])
    if "KHWARIZMI_SEED" in env:
        cfg.seed = int(env["KHWARIZMI_SEED"])
    if "KHWARIZMI_AUTO_RESUME" in env:
        cfg.training.auto_resume = env["KHWARIZMI_AUTO_RESUME"].strip().lower() in {"1", "true", "yes"}


def _build_dataclass(cls: type, data: Optional[Dict[str, Any]]) -> Any:
    """Recursively hydrate nested dataclasses from a dict."""
    if data is None:
        return cls()
    kwargs: Dict[str, Any] = {}
    nested_types = {
        "lora": LoRAConfig,
        "subdirs": DriveSubdirsConfig,
        "weights": ValidationWeightsConfig,
        "models": ModelConfig,
        "drive": DriveConfig,
        "sandbox": SandboxConfig,
        "validation": ValidationConfig,
        "training": TrainingConfig,
        "tracking": TrackingConfig,
        "snapshot": SnapshotConfig,
    }
    for field_name in cls.__dataclass_fields__:  # type: ignore[attr-defined]
        if field_name not in data:
            continue
        val = data[field_name]
        if field_name in nested_types and isinstance(val, dict):
            kwargs[field_name] = _build_dataclass(nested_types[field_name], val)
        else:
            kwargs[field_name] = val
    return cls(**kwargs)


def load_config(config_path: str | Path = "config.yaml") -> AgentConfig:
    """Load AgentConfig from a YAML file and overlay KHWARIZMI_* environment variables."""
    path = Path(config_path)
    raw_models: Dict[str, Any] = {}
    if path.exists():
        raw = _load_yaml_dict(path)
        raw_models = raw.get("models", {}) if isinstance(raw.get("models"), dict) else {}
        cfg = _build_dataclass(AgentConfig, raw)
        cfg.config_path = str(path.resolve())
    else:
        cfg = AgentConfig()

    # If YAML sets model_preset without primary_model_id, resolve repo & quant from preset
    if (
        "model_preset" in raw_models
        and "primary_model_id" not in raw_models
        and cfg.models.model_preset in MODEL_PRESETS
    ):
        preset = MODEL_PRESETS[cfg.models.model_preset]
        cfg.models.primary_model_id = preset["repo"]
        if "gguf_quant" not in raw_models:
            cfg.models.gguf_quant = preset["quant"]

    _apply_env_overrides(cfg)
    _validate_config(cfg)
    return cfg


def save_config(cfg: AgentConfig, output_path: str | Path) -> Path:
    """Persist an AgentConfig to disk as YAML."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_dump_yaml_dict(cfg.to_dict()), encoding="utf-8")
    return out


def _validate_config(cfg: AgentConfig) -> None:
    """Validate critical configuration invariants early."""
    if not cfg.models.primary_model_id:
        raise ValueError("models.primary_model_id must be a non-empty model identifier.")
    if cfg.models.quantization not in {"4bit", "8bit", "none"}:
        raise ValueError(f"Unsupported quantization '{cfg.models.quantization}'.")
    if cfg.training.algorithm not in {"grpo", "dpo", "sft"}:
        raise ValueError(f"Unsupported training.algorithm '{cfg.training.algorithm}'.")
    if cfg.sandbox.mode not in {"subprocess", "docker"}:
        raise ValueError(f"Unsupported sandbox.mode '{cfg.sandbox.mode}'.")
    if cfg.sandbox.timeout_seconds <= 0:
        raise ValueError("sandbox.timeout_seconds must be positive.")
    if not (0.0 <= cfg.training.replay_ratio <= 1.0):
        raise ValueError("training.replay_ratio must be between 0.0 and 1.0.")
