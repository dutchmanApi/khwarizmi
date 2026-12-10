# Khwarizmi: Closed-Loop Autonomous Code Synthesis & Verification Agent

A modular, production-ready Python codebase for multi-step logical code synthesis, static/dynamic fault detection, isolated sandbox verification, and continual RL/RLAIF fine-tuning (GRPO, DPO, SFT) designed to run in **Google Colab** with persistent state in **Google Drive**.

## Architecture & Directory Layout

```text
khwarizmi/
├── config.yaml                 # Central model IDs, Drive paths, sandbox caps, training & tracking config
├── colab_bootstrap.py          # Mounts Google Drive, binds persistent directories, configures HF caches
├── colab_cells.py              # Copy-pasteable Google Colab cell entry points
├── main.py                     # CLI & orchestrator (verify, infer, train, snapshot)
├── config/settings.py          # Typed config loader with KHWARIZMI_* environment overrides
├── models/loader.py            # Configurable primary/validator/critic loader (4bit/8bit/LoRA/stub)
├── verification/
│   ├── sandbox_runner.py       # Isolated subprocess/docker runner with AST boundaries & rlimits
│   └── validator.py            # Static AST fault detection + dynamic tests + semantic scoring
├── training/
│   ├── checkpoint_manager.py   # Atomic checkpoints, optimizer/RNG state, auto-discovery & resume
│   ├── feedback_loop.py        # Iterative fault-driven refinement & composite RLAIF reward computation
│   └── continual_trainer.py    # GRPO / DPO / SFT updates with experience replay & L2 anchor regularization
├── tracking/logger.py          # Weights & Biases (auto offline/no-op fallback) + local JSONL audit logs
└── snapshot/packager.py        # Portable .tar.gz/.zip archive + deployment manifest & checksum generator
```

### Persistent Google Drive Layout

On startup, `colab_bootstrap.py` mounts `/content/drive` (or falls back to `./.khwarizmi_workspace/<project_root>` when running outside Colab) and provisions:

```text
/content/drive/MyDrive/<project_root>/
├── checkpoints/            # Step checkpoints, latest.json, best.json, RNG & optimizer state
├── weights_and_adapters/   # Saved LoRA adapters (primary_adapter/, best_adapter/) & HF model cache
├── datasets/               # Persistent experience replay buffer (replay_buffer.jsonl)
├── logs_and_audits/        # audit_events.jsonl, training_metrics.jsonl, verification_traces.jsonl
└── snapshots/              # Portable version-tagged archives (.tar.gz / .zip) + .manifest.json
```

## Model Configuration & Selectable Presets (Zero Code Changes)

Swap models per project in [`config.yaml`](config.yaml), via environment variables, or directly in the Colab dropdown / Chat UI:

| Preset Key | Repository | Quant | Notes |
|---|---|---|---|
| `cyberneurova27b` *(default)* | `cyberneurova/cyberneurova-Qwen3.8-27B-GGUF` | `AUTO` | `Q2_K` on T4 (15GB), `Q4_K_M` on 24GB+ |
| `coder27b` | `huihui-ai/Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-GGUF` | `IQ3_S3` | ~12GB coding & reasoning |
| `cyberstrike` | `huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF` | `Q4_K_M` | Auto RAM offload on T4 |

| Config Field | Environment Override | Role |
|---|---|---|
| `models.model_preset` | `KHWARIZMI_MODEL_PRESET` | Select preset (`cyberneurova27b`, `coder27b`, `cyberstrike`) |
| `models.primary_model_id` | `KHWARIZMI_PRIMARY_MODEL_ID` | Hugging Face repo or GGUF model ID |
| `models.active_profile` | `KHWARIZMI_ACTIVE_PROFILE` | `coding`, `cybersecurity`, `combined`, or `general` |
| `models.validator_model_id` | `KHWARIZMI_VALIDATOR_MODEL_ID` | Optional secondary / embedding semantic & structural validator |
| `models.rl_critic_model_id` | `KHWARIZMI_RL_CRITIC_MODEL_ID` | Optional AI-feedback reward critic model |

## Setup & Usage

For a ready-to-run Colab notebook with interactive AI Chat UI and beginner step-by-step instructions, start with [`COLAB_GUIDE.md`](COLAB_GUIDE.md) and [`Khwarizmi_Colab.ipynb`](Khwarizmi_Colab.ipynb).

### 1. Local Setup, Chat & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify workspace, checkpoint discovery, and sandbox isolation
python3 main.py --mode verify --stub

# Interactive terminal AI chat (use --ui for Gradio web chat, omit --stub for real model)
python3 main.py --mode chat --stub
python3 main.py --mode chat --ui --stub

# Run closed-loop continual training dry-run
python3 main.py --mode train --stub

# Export a portable stable snapshot
python3 -m snapshot.packager --config config.yaml --version 0.1.0 --mark-stable
```

### 2. Google Colab Cell Entry Points

Run these four cells sequentially in a Google Colab notebook:

```python
# Cell 1: Install dependencies
from colab_cells import cell_1_install_dependencies
cell_1_install_dependencies("requirements.txt")
```

```python
# Cell 2: Mount Google Drive & initialize persistent cache/workspace
from colab_cells import cell_2_bootstrap_drive
cell_2_bootstrap_drive("config.yaml")
```

```python
# Cell 3: Resume latest checkpoint & run closed-loop GRPO/DPO refinement
from colab_cells import cell_3_run_closed_loop
cell_3_run_closed_loop("config.yaml", tasks_jsonl=None, use_stub=False)
```

```python
# Cell 4: Package stable weights, checkpoints, logs, and manifest to Drive
from colab_cells import cell_4_export_snapshot
cell_4_export_snapshot("config.yaml", version="0.1.0", mark_stable=True)
```

## Isolated Execution Boundaries

`verification/sandbox_runner.py` enforces layered isolation before and during execution:
1. **AST Target Boundary Pre-Check**: Rejects blocked imports (`ctypes`, `socket`, `subprocess`, `http`, etc.) and dangerous calls (`eval`, `exec`, `os.system`, etc.) before spawning a child process.
2. **Scrubbed Subprocess Environment**: Executes in a dedicated temporary directory with `python -I` (isolated mode), `PYTHONNOUSERSITE=1`, and stripped environment variables so host secrets (`WANDB_API_KEY`, `HF_TOKEN`) never leak into synthesized code.
3. **OS Resource Caps & Timeouts**: Applies `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_AS`/`RLIMIT_DATA`, `RLIMIT_NPROC`, and strict wall-clock timeouts. Supports optional `--network none --read-only` Docker container mode (`sandbox.mode: "docker"`).

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
