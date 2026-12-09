# Beginner Step-by-Step Guide: Setup, Start, and Stop Khwarizmi on Google Colab

This guide walks you through running **Khwarizmi** on Google Colab from start to finish, one step at a time, with persistent checkpoints and model caches saved in your Google Drive (`MyDrive/khwarizmi_agent/`).

---

## Part 1: One-Time Setup (Colab + GPU + Google Drive)

1. **Open Google Colab**
   - Go to [https://colab.research.google.com/](https://colab.research.google.com/) in your browser and sign in with your Google account.

2. **Open the Notebook**
   - **Option A (From GitHub — easiest):**
     - In Colab, click **File -> Open notebook -> GitHub**.
     - Paste `https://github.com/dutchmanApi/khwarizmi` and select `Khwarizmi_Colab.ipynb`.
   - **Option B (Upload from your computer):**
     - In Colab, click **File -> Upload notebook** and choose [`Khwarizmi_Colab.ipynb`](Khwarizmi_Colab.ipynb) from your project folder.

3. **Turn On the GPU Runtime**
   - In the top menu, click **Runtime -> Change runtime type**.
   - Under **Hardware accelerator**, select **T4 GPU** (or L4 / A100 if available on Colab Pro).
   - Click **Save**.

4. **Check the GPU (Cell 1)**
   - Click the Play button (`▶`) on **Section 1 ("Check Colab GPU Runtime")**.
   - Confirm the output prints `GPU available: True` and shows your GPU name (for example, `Tesla T4`).

5. **Download/Load the Project Code (Cell 2)**
   - Run **Section 2 ("Get Project Code")**.
   - By default it clones the repository from GitHub into `/content/khwarizmi` and verifies [`config.colab.yaml`](config.colab.yaml) is present.
   - *(Optional offline upload method)*: If your repo is private or you want to test unpushed local changes, upload `khwarizmi_colab_source.zip` using the left **Files** sidebar before running Cell 2, and it will extract the zip automatically instead.

6. **Install Python Dependencies (Cell 3)**
   - Run **Section 3 ("Install Dependencies")**.
   - It installs `PyYAML`, `transformers`, `accelerate`, `peft`, `bitsandbytes`, and `wandb` while **keeping Colab's pre-installed CUDA PyTorch** intact.
   - Confirm the final line prints `GPU still available: True`.

7. **Connect Google Drive (Cell 4)**
   - Run **Section 4 ("Mount Google Drive & Initialize Persistent Workspace")**.
   - When Google shows a popup asking to permit Drive access, click **Connect to Google Drive** -> choose your Google account -> **Allow**.
   - Confirm the output shows `Workspace: /content/drive/MyDrive/khwarizmi_agent`.
   - This creates persistent folders in your Drive:
     - `checkpoints/` (saved training states & `latest.json`)
     - `weights_and_adapters/` (LoRA adapters & `hf_cache/` so models do not re-download)
     - `datasets/` (experience replay buffer)
     - `logs_and_audits/` (structured JSONL telemetry & audit logs)
     - `snapshots/` (portable `.tar.gz` / `.zip` export bundles)

8. **Verify Setup & Run Unit Tests (Cell 5)**
   - Run **Section 5 ("Run Verification & Sandbox Smoke Test")**.
   - This runs `main.py --config config.colab.yaml --mode verify --stub` and the 12-test `unittest` suite (`python3 -m unittest discover -s tests -v`).
   - Confirm `"sandbox_self_test_passed": true` and `OK` from all 12 tests.

---

## Part 2: How to Start Running & Training

9. **Do a Quick Stub End-to-End Test First (Cell 6)**
   - In **Section 6 ("Start Closed-Loop Training")**, `USE_STUB_TEST = True` is enabled by default.
   - Run Cell 6. Within a couple of seconds it runs the full closed-loop synthesis -> sandbox verification -> GRPO update -> Drive checkpoint pipeline using the lightweight stub model.
   - Confirm it writes a checkpoint into `MyDrive/khwarizmi_agent/checkpoints/step_000001/`.

10. **Start Real 7B Model Training on GPU (Cell 6)**
    - In Cell 6, change:
      ```python
      USE_STUB_TEST = False
      ```
    - Click Play (`▶`) on Cell 6.
    - **What happens on the first run:**
      - `Qwen/Qwen2.5-Coder-7B-Instruct` (~14 GB weights) downloads once into `MyDrive/khwarizmi_agent/weights_and_adapters/hf_cache/` and loads in 4-bit quantization (`bitsandbytes`).
      - Each task goes through closed-loop code generation -> AST/sandbox verification -> GRPO reward update -> checkpoint saved to Drive (`checkpoint_every_steps: 1` in `config.colab.yaml`).
    - **If a free T4 GPU runs out of memory (OOM):**
      - Open `/content/khwarizmi/config.colab.yaml` in Colab's file editor and lower `max_seq_length` from `2048` to `1024` and `max_new_tokens` from `512` to `256`, then re-run Cell 6.

11. **Optional — Test Inference or Export a Snapshot (Cells 7 & 8)**
    - **Cell 7**: Edit the prompt and `tests` assertion string, set `USE_STUB_INFER = False` (or keep `True` for stub test), and run to see verified generated code.
    - **Cell 8**: Run to bundle your adapters, checkpoints, datasets, logs, code, and `deployment_manifest.json` into a portable `.tar.gz` archive inside `MyDrive/khwarizmi_agent/snapshots/`.

---

## Part 3: How to Stop Safely & Resume Later

12. **Stop a Running Job Safely**
    - If possible, wait for the current task/step to finish printing its JSON output (because `config.colab.yaml` saves a checkpoint after every step).
    - To interrupt immediately, click the **square Stop (`■`) button** on the left side of the running cell, or click **Runtime -> Interrupt execution**.

13. **Release the Colab GPU Runtime (Disconnect)**
    - When you are done for the day, click **Runtime -> Disconnect and delete runtime** in the top menu.
    - *Why?* Colab deletes temporary files in `/content`, **but everything inside `MyDrive/khwarizmi_agent/` stays safe in Google Drive**. Do **not** delete `MyDrive/khwarizmi_agent/`.

14. **How to Resume Next Time**
    - Reopen `Khwarizmi_Colab.ipynb` in Colab.
    - Choose **Runtime -> Change runtime type -> T4 GPU -> Save**.
    - Run Cells **1 -> 2 -> 3 -> 4** (mount Drive), then set `USE_STUB_TEST = False` in **Cell 6** and run it.
    - Khwarizmi automatically detects `latest.json` in `MyDrive/khwarizmi_agent/checkpoints/`, loads your saved LoRA adapter and `global_step`, reuses the cached model weights in `hf_cache/`, and continues from where you stopped.

---

## Troubleshooting

- **`GPU available: False`**: Click **Runtime -> Change runtime type -> T4 GPU -> Save**, then re-run from Cell 1.
- **Google Drive fails to mount**: Re-run Cell 4 and accept the Google OAuth permission prompt. If stuck, choose **Runtime -> Disconnect and delete runtime**, reconnect, and run Cells 1–4 again.
- **`CUDA out of memory`**: Lower `models.max_seq_length` to `1024`, `models.max_new_tokens` to `256`, and `training.num_generations_per_prompt` to `1` in `config.colab.yaml`, then click **Runtime -> Restart session** and re-run Cells 4 and 6.
- **Session disconnected by Colab idle timeout**: Reconnect to GPU and run Cells 2, 3, 4, and 6 — your latest Drive checkpoint resumes automatically.
