Gemini

Here is the revised code-generation prompt and point-by-point project structure stripped of domain labels like "cybersecurity" or "hacking," keeping purely technical system and verification terminology.
Revised Technical Code-Generation Prompt
Generate a modular, production-ready Python codebase for a closed-loop autonomous code synthesis and verification agent designed to run in Google Colab with persistent state in Google Drive, prioritizing multi-step logical reasoning, static/dynamic fault detection, and semantic accuracy over raw inference throughput.
Make all model identifiers configurable via a central `config.yaml` / environment config so I can swap models per project without changing core code, including:
- `primary_model_id` (a configurable open-weights base or fine-tuned model identifier for unconstrained code synthesis and program analysis)
- `validator_model_id` (an optional secondary or joint-embedding semantic/structural reasoning validator model)
- `rl_critic_model_id` (an optional critic/evaluator model for AI-feedback reward scoring)
Implement the system across clean, well-documented modules covering:
1. Configuration & Drive Persistence: Mount Google Drive, bind a configurable project workspace root, and store model weights, adapters, optimizer states, calibration metadata, dataset checkpoints, and execution audit logs under dedicated subdirectories.
2. Configurable Model Loader & Resume Checkpointing: Load `primary_model_id` (and optional validator/critic models) with quantization options, automatically detect the latest checkpoint in Google Drive, and resume training, evaluation, or inference runs seamlessly without re-downloading or restarting from scratch when possible.
3. Sandboxed Verification & Execution Pipeline: Run generated code or diagnostic scripts inside an isolated execution environment (restricted subprocess, container, or isolated harness with timeouts, resource caps, and controlled target boundaries) and capture structured pass/fail status, exit codes, stdout/stderr, and telemetry metrics.
4. Closed-Loop Refinement & RLAIF/RL Fine-Tuning: Combine semantic/structural validation and sandbox verification outcomes into a reward signal, refine outputs iteratively, and run incremental parameter updates (such as LoRA, DPO, or GRPO-style updates) with replay or regularization to reduce catastrophic forgetting.
5. Experiment Tracking & Audit Logging: Integrate Weights & Biases (with a safe offline/no-op fallback if no API key is set) to log hyperparameters, reward scores, gradient/step metrics, and verification results alongside structured local JSONL audit logs.
6. Project Snapshot & Portable Export Protocol: Provide a snapshot command/module that, when a version is marked stable, packages current weights/adapters, active dataset checkpoints, inference/agent scripts, experiment logs, and environment/config files into a version-tagged archive (e.g., `.tar.gz` or `.zip`) plus a timestamped deployment manifest (hardware specs, setup steps, and pinned dependencies) for easy setup on another machine or server.
Include clear setup instructions, isolated execution boundaries, and runnable Colab cell entry points.
Project Structure (In Points)
Root & Config (config.yaml, colab_bootstrap.py): Defines project_name, version, primary_model_id, validator_model_id, rl_critic_model_id, sandbox resource limits, and Google Drive paths; mounts Drive and initializes persistent directories on startup.
Persistent Drive Layout (/content/drive/MyDrive/<project_root>/): Separates checkpoints/, weights_and_adapters/, datasets/, logs_and_audits/, and snapshots/ so sessions resume cleanly and avoid repeated downloads.
Model & Checkpoint Engine (models/loader.py, training/checkpoint_manager.py): Loads whichever model IDs are configured for the current project, restores the latest training/optimizer/generation state, and saves periodic checkpoints.
Sandbox & Verification Harness (verification/sandbox_runner.py, verification/validator.py): Executes generated scripts in an isolated, time- and resource-bounded runtime, evaluates structural and semantic constraints, and emits structured verification metrics.
Feedback & Continual Learning Loop (training/feedback_loop.py, training/continual_trainer.py): Converts validator and sandbox telemetry into reward signals, drives iterative output refinement, and applies incremental weight updates while mitigating catastrophic forgetting.
Telemetry & Audit Logger (tracking/logger.py): Logs hyperparameters, training steps, and verification metrics to Weights & Biases (when configured) and writes structured local JSONL audit records.
Snapshot & Deployment Bundler (snapshot/packager.py): Bundles stable weights/adapters, checkpoints, code, configs, logs, and a timestamped deployment manifest plus dependency lockfile into a version-tagged archive ready to move to another machine or server.
Ready whenever you want the starter config.yaml and colab_bootstrap.py files.



++++++++++++++++++++   DeepSeek. ++++++++++++++++++++++

Here is the refined prompt, restructured as an executable specification. Model identifiers are fully configurable via a single registry, and every architectural point maps directly to a code module you can generate.

---

### Refined Project Prompt: Closed-Loop Cybersecurity Automation Agent (Google Colab)

#### 1. Objective & Guiding Constraints

- Build a **closed-loop RLHF agent** for cybersecurity automation inside Google Colab.
- **Priority**: logical reasoning depth, vulnerability analysis accuracy, and semantic correctness — **not** inference speed.
- **Base model**: any uncensored/abliterated checkpoint selectable from a configurable registry; no hardcoded model IDs.
- **All generated code** must be executed and scored inside a **true sandbox** before any gradient update is applied.
- **Every artifact** (weights, optimizer state, calibration metadata, audit logs) must survive Colab disconnects via persistent Drive storage.
- **Safety rail**: sandbox isolation is non-negotiable; never execute generated exploit code on the host runtime.

---

#### 2. Configurable Model Registry

- Define a single dictionary at the top of the notebook:

  ```python
  MODEL_REGISTRY = {
      "primary":   "cyberneurova/CyberNeurova-Qwen4-35B-A3B-abliterated",
      "fallback":  "aabbabba/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
      "lightweight": "philbert440/Hy4-Flash-Uncensored"
  }
  ACTIVE_MODEL_KEY = "primary"   # switch per project without touching code below
  MODEL_ID = MODEL_REGISTRY[ACTIVE_MODEL_KEY]
  ```

- All downstream modules (loader, trainer, evaluator, snapshot manifest) reference `MODEL_ID` — never a literal string.
- Validation rule: refuse to proceed if `ACTIVE_MODEL_KEY` is not in the registry.

---

#### 3. Sandboxed Execution Layer (Verification Pipeline)

- **Choose one isolation backend** based on the project’s threat model:
  - **gVisor** (preferred for GPU workloads): user-space kernel, `runsc` runtime, GPU passthrough via `nvproxy`, checkpoint/restore support.
  - **nsjail** (preferred for CPU-only, tight syscall control): namespaces + seccomp-bpf + rlimits + cgroups, suited to running untrusted programs with bounded CPU/memory/syscalls.
- **Mandatory sandbox wrapper** for every generated exploit/PoC:
  - Bounded execution wall-clock (e.g., 30–120 s).
  - Disposable filesystem view (read-only host paths, tmpfs scratch).
  - Network egress **disabled by default**; allowlist only the target under test.
- **Result collector**: capture stdout, stderr, exit code, syscall violations, and resource violations into a structured dict returned to the RLHF loop.

---

#### 4. Closed-Loop RLHF Engine

- **Algorithm**: Group Relative Policy Optimization (GRPO) or an equivalent verifiable-reward RL method. GRPO is the de facto standard for self-improvement without distillation data.
- **Reward sources** (weighted combination):
  1. Sandbox pass/fail (exploit actually works).
  2. Semantic correctness of vulnerability reasoning (LLM-judge rubric or exact-match against ground-truth CVE descriptions).
  3. Severity estimation calibration (predicted CVSS vs. actual).
  4. Policy-compliance penalty for unsafe code generation (host escape, resource abuse).
- **Catastrophic forgetting mitigation** (must be explicitly implemented):
  - **Elastic Weight Consolidation (EWC)** or **memory replay** — both are established mitigations for sequential fine-tuning.
  - **Reinforcement fine-tuning (RFT)** itself provides inherent forgetting mitigation compared with pure SFT; leverage this property by preferring RL updates over SFT updates when both are possible.
- **Gradient update gate**: only apply optimizer step **after** sandbox scoring completes and the reward tensor is fully materialized. No “fire-and-forget” generation.

---

#### 5. Persistent Checkpointing & Resume (Google Drive)

- Mount Drive at `/content/drive` and define a project-scoped root:

  ```python
  CHECKPOINT_ROOT = "/content/drive/MyDrive/cyber_agent/{ACTIVE_MODEL_KEY}/"
  ```

- **Checkpoint payload** must include **all** of the following in a single `torch.save` dict:
  - `model_state_dict`
  - `optimizer_state_dict`
  - `scheduler_state_dict` (if applicable)
  - `global_step`, `epoch`
  - `calibration_metadata` (reward baselines, threshold history)
  - `rng_states` (Python, NumPy, Torch) for bit-exact resume
- **Auto-resume logic** at notebook start:
  - Scan `CHECKPOINT_ROOT` for the latest checkpoint file.
  - If found: load model, optimizer, scheduler, and step counters, then continue from `global_step + 1`.
  - If not found: initialize from `MODEL_ID` and start at step 0.
- **Checkpoint frequency**: save on every N gradient updates (configurable) **and** on a wall-clock timer (e.g., every 10 minutes) to survive unexpected Colab preemption.
- **Drive quota guard**: retain only the latest K checkpoints (configurable, default 3); delete older ones after a successful save to avoid filling the Drive quota.

---

#### 6. Experiment Tracking (Weights & Biases)

- Initialize W&B with `WANDB_PROJECT` and `report_to="wandb"` in `TrainingArguments`.
- **Log per gradient update**:
  - Loss, reward components, gradient norm, learning rate.
  - Sandbox execution metrics: pass rate, mean runtime, syscall violations.
  - Calibration metrics: reward baseline, policy entropy.
- **Log per evaluation cycle**: vulnerability assessment metrics (precision/recall on CVE-style test set, semantic similarity scores).
- **Artifact logging**: push checkpoint files as W&B Artifacts so they are version-linked to the run that produced them.

---

#### 7. Project Snapshot Protocol (Deployment Archive)

- **Trigger**: a version is marked `STABLE` when the rolling evaluation metric exceeds a configured threshold for K consecutive cycles.
- **Snapshot action** — bundle the following into a single `.tar.gz`:
  - Current model weights (safetensors or `.pt`).
  - Latest dataset checkpoint / replay buffer state.
  - Inference script (`inference.py`) with the exact prompt template and generation config.
  - Experiment logs (W&B run IDs + local JSONL fallback).
  - Environment manifest: `pip freeze`, CUDA version, Colab GPU type, Python version.
- **Deployment manifest** (`manifest.json`) must contain:
  - `model_id` (the registry key), `commit_hash`, `snapshot_timestamp`.
  - SHA-256 checksums for every bundled file.
  - Reproduction command (`python inference.py --manifest manifest.json`).
- **Storage**: archive written to `CHECKPOINT_ROOT/snapshots/` and mirrored to W&B Artifacts.

---

#### 8. Security Audit Logging

- Every sandbox invocation produces an append-only JSONL record:
  - `timestamp`, `generated_code_hash`, `sandbox_backend`, `violations`, `reward_components`.
- Logs persist under `CHECKPOINT_ROOT/audit/` and are included in every snapshot archive.
- **Never log raw exploit payloads to W&B** — log only hashes and outcome metadata to avoid leaking sensitive test artifacts.

---

#### 9. Code-Generation Structure (What the Notebook Must Contain)

Generate the notebook in this exact cell order:

1. **Config cell**: `MODEL_REGISTRY`, `ACTIVE_MODEL_KEY`, paths, hyperparameters.
2. **Drive mount + resume scan**.
3. **Sandbox backend setup** (install/configure gVisor or nsjail wrapper).
4. **Model + tokenizer loader** (from `MODEL_ID`, with 4-bit/8-bit quantization option for Colab T4/L4).
5. **Reward function definitions** (sandbox scorer + semantic scorer + severity calibrator).
6. **RLHF training loop** (GRPO + EWC/replay + gradient gating).
7. **Checkpoint save/load utilities**.
8. **W&B logging hooks**.
9. **Project Snapshot module**.
10. **Audit logger**.
11. **Main orchestrator** that ties resume → generate → sandbox → score → update → checkpoint → log → snapshot.

---

#### 10. Explicit Non-Goals

- Do **not** optimize for tokens-per-second.
- Do **not** hardcode model names anywhere except `MODEL_REGISTRY`.
- Do **not** execute generated code outside the sandbox, even for "quick tests".
- Do **not** assume Colab runtime persists — every stateful object must be recoverable from Drive.

---

This structure gives the code generator a precise module map while keeping the model layer swappable per project. If you want, I can now turn **Section 9** into the actual notebook skeleton with placeholder function signatures.