"""Selectable model presets, GPU detection, and hardware-aware profile recommendations."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODEL_PRESET = "cyberneurova27b"
DEFAULT_MODEL_REPO = "cyberneurova/cyberneurova-Qwen3.8-27B-GGUF"

MODEL_PRESETS: Dict[str, Dict[str, str]] = {
    "coder27b": {
        "label": "Qwen3.8-27B Coder EfficientThink (IQ3_S3, ~12GB)",
        "repo": "huihui-ai/Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-GGUF",
        "quant": "IQ3_S3",
    },
    "cyberstrike": {
        "label": "CyberStrike-OffSec-35B MoE (Q4_K_M, auto RAM offload on T4)",
        "repo": "huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF",
        "quant": "Q4_K_M",
    },
    "cyberneurova27b": {
        "label": "CyberNeurova-Qwen3.8-27B (Q2_K on T4 / Q4_K_M on 24GB+)",
        "repo": "cyberneurova/cyberneurova-Qwen3.8-27B-GGUF",
        "quant": "AUTO",
    },
}


def get_gpu_info() -> Dict[str, Any]:
    """Inspect attached NVIDIA GPUs and CUDA driver version via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {
            "ok": False,
            "summary": "No NVIDIA GPU detected",
            "vram_gb": 0.0,
            "used_gb": 0.0,
            "num_gpus": 0,
            "driver_cuda": (12, 4),
        }
    try:
        smi_out = subprocess.check_output(["nvidia-smi"], text=True)
        m_cuda = re.search(r"CUDA Version:\s+(\d+\.\d+)", smi_out)
        driver_cuda: Tuple[int, ...] = (
            tuple(map(int, m_cuda.group(1).split("."))) if m_cuda else (12, 4)
        )
        lines = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .splitlines()
        )
        gpus = []
        for ln in lines:
            if not ln.strip():
                continue
            name, used, total = [x.strip() for x in ln.split(",")]
            gpus.append((name, float(used) / 1024.0, float(total) / 1024.0))
        if not gpus:
            return {
                "ok": False,
                "summary": "No NVIDIA GPU detected",
                "vram_gb": 0.0,
                "used_gb": 0.0,
                "num_gpus": 0,
                "driver_cuda": driver_cuda,
            }
        used_gb = sum(g[1] for g in gpus)
        total_gb = sum(g[2] for g in gpus)
        return {
            "ok": True,
            "summary": f"{len(gpus)}x {gpus[0][0]} ({used_gb:.1f} / {total_gb:.1f} GB VRAM)",
            "vram_gb": total_gb,
            "used_gb": used_gb,
            "num_gpus": len(gpus),
            "driver_cuda": driver_cuda,
        }
    except Exception:
        return {
            "ok": False,
            "summary": "GPU inspection failed",
            "vram_gb": 0.0,
            "used_gb": 0.0,
            "num_gpus": 0,
            "driver_cuda": (12, 4),
        }


def get_best_profiles(vram_gb: float = 15.0) -> Dict[str, Dict[str, Any]]:
    """Return hardware-tuned assistant profiles for coding, cybersecurity, combined, and general chat."""
    high_vram = float(vram_gb or 0) >= 22.0
    best_ctx = 32768 if high_vram else 8192
    return {
        "coding": {
            "label": "Code",
            "description": "Best for software engineering, debugging, refactoring, and tests.",
            "model_preset": "coder27b",
            "ctx_size": best_ctx,
            "temperature": 0.15,
            "max_tokens": 4096,
            "enable_tools": True,
        },
        "cybersecurity": {
            "label": "CyberSec",
            "description": "Best for security audits, AppSec/OffSec analysis, and hardening.",
            "model_preset": "cyberstrike",
            "ctx_size": best_ctx,
            "temperature": 0.25,
            "max_tokens": 4096,
            "enable_tools": True,
        },
        "combined": {
            "label": "Combined",
            "description": "Balanced Coding + Cybersecurity assistant with workspace tools.",
            "model_preset": "cyberstrike" if high_vram else "coder27b",
            "ctx_size": best_ctx,
            "temperature": 0.20,
            "max_tokens": 4096,
            "enable_tools": True,
        },
        "general": {
            "label": "General",
            "description": "Fast conversational Q&A with higher creativity and tools off.",
            "model_preset": "coder27b",
            "ctx_size": best_ctx,
            "temperature": 0.60,
            "max_tokens": 2048,
            "enable_tools": False,
        },
    }


def resolve_model_selection(
    preset_or_repo: Optional[str] = None,
    quant_override: Optional[str] = None,
    vram_gb: Optional[float] = None,
) -> Dict[str, str]:
    """Resolve a preset key (or raw HuggingFace repo ID) and effective GGUF quantization."""
    effective_vram = vram_gb if vram_gb is not None else get_gpu_info()["vram_gb"]
    key = (preset_or_repo or DEFAULT_MODEL_PRESET).strip()

    if key in MODEL_PRESETS:
        entry = MODEL_PRESETS[key]
        repo = entry["repo"]
        quant = quant_override or entry["quant"]
        label = entry["label"]
        preset_key = key
    else:
        # Also allow matching by repo string
        matched_key = next(
            (k for k, v in MODEL_PRESETS.items() if v["repo"] == key),
            None,
        )
        if matched_key is not None:
            entry = MODEL_PRESETS[matched_key]
            repo = entry["repo"]
            quant = quant_override or entry["quant"]
            label = entry["label"]
            preset_key = matched_key
        else:
            repo = key
            quant = quant_override or "AUTO"
            label = key
            preset_key = "custom"

    if quant.upper() == "AUTO":
        quant = "Q4_K_M" if float(effective_vram or 0.0) >= 22.0 else "Q2_K"

    return {
        "preset_key": preset_key,
        "label": label,
        "repo": repo,
        "quant": quant,
    }


def is_gguf_model_id(model_id: str) -> bool:
    """Detect whether a model identifier refers to a GGUF repository or file."""
    lower = model_id.lower()
    return lower.endswith(".gguf") or "gguf" in lower


def select_gguf_filename(repo_files: List[str], preferred_quant: str) -> Optional[str]:
    """Select the best matching .gguf file from a Hugging Face repository file list."""
    gguf_files = [
        f
        for f in repo_files
        if f.lower().endswith(".gguf")
        and "mmproj" not in Path(f).name.lower()
        and "imatrix" not in Path(f).name.lower()
    ]
    if not gguf_files:
        return None

    # Prefer single-file GGUFs over split parts unless only split parts exist
    non_split = [f for f in gguf_files if "-00001-of-" not in f.lower() and "-of-" not in f.lower()]
    pool = non_split or gguf_files

    target = preferred_quant.lower().strip()
    exact_matches = [f for f in pool if target in f.lower()]
    if exact_matches:
        # Prefer shortest filename or first part if split
        return sorted(exact_matches, key=lambda name: (len(name), name))[0]

    # Fallback priority order for GGUF quants
    for fallback_q in ("q4_k_m", "iq3_s3", "iq3_m", "q3_k_m", "q2_k", "q4_k_s", "q5_k_m"):
        matches = [f for f in pool if fallback_q in f.lower()]
        if matches:
            return sorted(matches, key=lambda name: (len(name), name))[0]

    return sorted(pool)[0]
