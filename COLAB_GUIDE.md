# Beginner Step-by-Step Guide: Setup, Select Models, Chat, Start & Stop on Google Colab

This guide explains step-by-step how a beginner can set up **Khwarizmi** on Google Colab, choose between the configured AI models and profiles, chat with the AI, and stop safely without losing downloaded models or history.

---

## Available Models (Selectable in Colab & Chat UI)

| Key | Model | Quantization | Repo |
|---|---|---|---|
| **`cyberneurova27b`** *(Default)* | CyberNeurova-Qwen3.8-27B | `AUTO` (`Q2_K` on 15GB T4, `Q4_K_M` on 24GB+) | `cyberneurova/cyberneurova-Qwen3.8-27B-GGUF` |
| **`coder27b`** | Qwen3.8-27B Coder EfficientThink | `IQ3_S3` (~12GB) | `huihui-ai/Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-GGUF` |
| **`cyberstrike`** | CyberStrike-OffSec-35B MoE | `Q4_K_M` (auto RAM offload on T4) | `huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF` |

## Available Profiles (Auto-Tuned to Your GPU VRAM)

- **`combined`** *(Default)*: Balanced Coding + Cybersecurity assistant with sandbox tools enabled (`8192` ctx on T4, `32768` on 24GB+ VRAM).
- **`coding`**: Software engineering, debugging, refactoring, and tests (`temp=0.15`, tools enabled).
- **`cybersecurity`**: Security audits, AppSec/OffSec analysis, and hardening (`temp=0.25`, tools enabled).
- **`general`**: Conversational Q&A with higher creativity (`temp=0.60`, tools disabled).

---

## Part 1: One-Time Setup

1. **Open Google Colab**
   - Go to [https://colab.research.google.com/](https://colab.research.google.com/) and sign in with your Google account.

2. **Load the Notebook**
   - **Option A (GitHub)**: Click **File -> Open notebook -> GitHub**, enter `https://github.com/dutchmanApi/khwarizmi`, and open `Khwarizmi_Colab.ipynb`.
   - **Option B (Upload from computer)**: Click **File -> Upload notebook** and choose [`Khwarizmi_Colab.ipynb`](Khwarizmi_Colab.ipynb).

3. **Turn On a GPU Runtime**
   - Click **Runtime -> Change runtime type**.
   - Select **T4 GPU** (or L4 / A100 on Colab Pro) and click **Save**.

4. **Check GPU (Cell 1)**
   - Run **Cell 1**. Confirm it prints `GPU available: True` and your GPU name (e.g., `Tesla T4`).

5. **Download Project Files (Cell 2)**
   - Run **Cell 2**. It clones the project into `/content/khwarizmi` (or extracts `khwarizmi_colab_source.zip` if you uploaded it in the left **Files** sidebar).

6. **Install Packages + CUDA GGUF Engine (Cell 3)**
   - Run **Cell 3**. It installs dependencies including Gradio and `llama-cpp-python` (using a CUDA wheel matching your GPU driver) while keeping Colab's CUDA PyTorch intact.

7. **Pick Your Model & Profile (Cell 4)**
   - In **Cell 4**, use the dropdowns to choose:
     - `MODEL_PRESET`: `cyberneurova27b` *(default)*, `coder27b`, or `cyberstrike`
     - `PROFILE`: `combined` *(default)*, `coding`, `cybersecurity`, or `general`
   - Run **Cell 4**. It inspects your GPU VRAM with `get_gpu_info()` and tunes `ctx_size` and GGUF quant automatically.

8. **Connect Google Drive (Cell 5)**
   - Run **Cell 5** and approve Google's Drive popup.
   - This creates `MyDrive/khwarizmi_agent/` so downloaded multi-GB GGUF models (`weights_and_adapters/hf_cache/`), chat histories (`logs_and_audits/`), and checkpoints (`checkpoints/`) survive Colab disconnects.

9. **Run Quick Setup Check (Cell 6)**
   - Run **Cell 6**. Confirm `"sandbox_self_test_passed": true` and that all `unittest` tests pass (`OK`).

---

## Part 2: How to Start Chatting With the AI

10. **Launch the Interactive AI Chat UI (Cell 7)**
    - In **Cell 7**:
      - Keep `LAUNCH_WEB_UI = True` to open the **Gradio Chat Interface** right inside Colab (plus a shareable link).
      - Set `USE_STUB_CHAT = False` to load your selected GGUF model (`cyberneurova/cyberneurova-Qwen3.8-27B-GGUF` by default). *(Tip: leave `USE_STUB_CHAT = True` for 5 seconds first if you just want to preview the UI before downloading the GGUF model.)*
    - Run **Cell 7**. On the first run, the GGUF file downloads into Google Drive (`hf_cache/`).
    - Once the chat window appears:
      - Type your question in **Message** and click **Send** (or press Enter).
      - Use the **Select Model** dropdown inside the UI anytime to switch between `cyberneurova27b`, `coder27b`, and `cyberstrike`.
      - Use **Select Profile** to switch between `Code`, `CyberSec`, `Combined`, and `General`.
      - Click **Verify Last Code in Sandbox** (or leave **Auto-verify Python blocks** checked) to test generated Python code safely in the isolated sandbox.

11. **Alternative: Terminal / CLI Chat (Local or Colab Terminal)**
    - Run:
      ```bash
      python3 main.py --config config.colab.yaml --mode chat
      ```
    - Or launch the web UI directly from CLI:
      ```bash
      python3 main.py --config config.colab.yaml --mode chat --ui
      ```
    - Available CLI slash commands: `/models`, `/model <key>`, `/profiles`, `/profile <key>`, `/verify`, `/gpu`, `/clear`, `/exit`.

---

## Part 3: Optional Training & Snapshots (Cells 8 & 9)

12. **Closed-Loop Verification & Training (Cell 8)**
    - Set `RUN_TRAINING = True` in **Cell 8** to run the closed-loop synthesis -> sandbox verification -> checkpoint pipeline.
13. **Export a Portable Snapshot (Cell 9)**
    - Run **Cell 9** to save a `.tar.gz` archive + `deployment_manifest.json` inside `MyDrive/khwarizmi_agent/snapshots/`.

---

## Part 4: How to Stop Safely & Restart Later

14. **Stop Chat or Training**
    - Click the **square Stop (`■`) button** on the left side of **Cell 7** (Chat) or **Cell 8** (Training), or choose **Runtime -> Interrupt execution**.
    - In CLI chat, type `/exit` or press `Ctrl+C`.

15. **Disconnect & Release the GPU**
    - Click **Runtime -> Disconnect and delete runtime** in the top menu when finished.
    - Your GGUF model cache, chat logs (`chat_*.jsonl`), and checkpoints remain safe in `MyDrive/khwarizmi_agent/`.

16. **Start Again Next Session**
    - Reopen `Khwarizmi_Colab.ipynb`, attach **T4 GPU**, and run Cells **2 -> 3 -> 4 -> 5 -> 7**. Because the model is already cached in `MyDrive/khwarizmi_agent/weights_and_adapters/hf_cache/`, it loads directly from Google Drive without re-downloading.

---

## Troubleshooting

- **`GPU available: False`**: Go to **Runtime -> Change runtime type -> T4 GPU -> Save** and re-run from Cell 1.
- **Out of GPU memory when loading 27B/35B GGUF**: Keep `MODEL_PRESET = 'cyberneurova27b'` (`AUTO` selects `Q2_K` on T4) and lower `n_gpu_layers` in `config.colab.yaml` (e.g., `20` instead of `-1`) so more layers offload to system RAM.
- **Drive mount fails**: Re-run Cell 5 and accept the Google Drive OAuth prompt.
- **Gradio UI doesn't appear inline**: Click the printed `https://...gradio.live` link in Cell 7's output to open the chat in a new browser tab.
