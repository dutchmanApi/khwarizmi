"""Prebuilt llama.cpp llama-server CUDA backend for GGUF inference."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union


def is_valid_gguf(path: Union[str, Path]) -> bool:
    """Return True if path resolves to a non-trivial file starting with the GGUF magic header."""
    try:
        p = Path(path)
        if not p.exists():
            return False
        resolved = p.resolve(strict=True)
        if not resolved.is_file() or resolved.stat().st_size <= 1_048_576:
            return False
        with open(resolved, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except Exception:
        return False


def detect_driver_cuda() -> Tuple[int, int]:
    """Read driver CUDA major/minor version from nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        )
        match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
        if match:
            return int(match.group(1)), int(match.group(2))
    except Exception:
        pass
    return (12, 4)


def detect_vram_gb() -> float:
    """Return max single-GPU VRAM in GiB reported by nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        )
        vals = [float(x.strip()) for x in out.strip().splitlines() if x.strip()]
        if vals:
            return max(vals) / 1024.0
    except Exception:
        pass
    return 0.0


def _collect_ld_library_path(bin_dir: Path) -> str:
    so_dirs = set()
    for root, _, files in os.walk(bin_dir):
        if any(".so" in fn for fn in files):
            so_dirs.add(root)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    parts = sorted(so_dirs) + ([existing] if existing else [])
    return ":".join(p for p in parts if p)


def _find_llama_server_bin(bin_dir: Path) -> Optional[Path]:
    for p in bin_dir.rglob("llama-server"):
        if p.is_file():
            os.chmod(p, 0o755)
            return p
    return None


def _parse_cuda_ver_from_name(name: str) -> Optional[Tuple[int, int]]:
    match = re.search(r"cuda-(\d+)(?:\.(\d+))?", name)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def ensure_llama_server_binary(
    work_dir: Union[str, Path] = "/tmp/llama_server",
    driver_cuda: Optional[Tuple[int, int]] = None,
) -> Tuple[Path, str]:
    """Download and extract the latest compatible CUDA llama-server binary if absent."""
    work_path = Path(work_dir)
    bin_dir = work_path / "llama-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    existing_bin = _find_llama_server_bin(bin_dir)
    if existing_bin is not None:
        return existing_bin, _collect_ld_library_path(bin_dir)

    if driver_cuda is None:
        driver_cuda = detect_driver_cuda()

    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "khwarizmi-llama-server"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    llama_asset = None
    cudart_asset = None
    for rel in releases:
        assets = rel.get("assets", [])
        candidates = []
        for asset in assets:
            name = asset.get("name", "")
            if re.match(r"llama-.*-bin-ubuntu-cuda-.*-x64\.tar\.gz$", name):
                cver = _parse_cuda_ver_from_name(name)
                if cver and cver <= driver_cuda:
                    candidates.append((cver, asset))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_cver, best_llama = candidates[0]
        cudart_pat = f"cuda-{best_cver[0]}.{best_cver[1]}"
        matching_cudart = None
        for asset in assets:
            name = asset.get("name", "")
            if (
                name.startswith("cudart-llama-")
                and "bin-ubuntu-" in name
                and cudart_pat in name
                and name.endswith("-x64.tar.gz")
            ):
                matching_cudart = asset
                break
        if matching_cudart is None:
            for asset in assets:
                name = asset.get("name", "")
                if (
                    name.startswith("cudart-llama-")
                    and "bin-ubuntu-cuda-" in name
                    and name.endswith("-x64.tar.gz")
                ):
                    cver = _parse_cuda_ver_from_name(name)
                    if cver and cver <= driver_cuda:
                        matching_cudart = asset
                        break
        llama_asset = best_llama
        cudart_asset = matching_cudart
        break

    if llama_asset is None:
        raise RuntimeError(f"No compatible llama-server CUDA release found for driver CUDA {driver_cuda}")

    for asset in [a for a in (llama_asset, cudart_asset) if a is not None]:
        tgz_path = work_path / asset["name"]
        if not tgz_path.exists():
            print(f"Downloading {asset['name']}...", flush=True)
            dl_req = urllib.request.Request(
                asset["browser_download_url"],
                headers={"User-Agent": "khwarizmi-llama-server"},
            )
            with urllib.request.urlopen(dl_req, timeout=180) as r, open(tgz_path, "wb") as fh:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(bin_dir)

    server_bin = _find_llama_server_bin(bin_dir)
    if server_bin is None:
        raise RuntimeError(f"llama-server binary not found after extracting into {bin_dir}")
    return server_bin, _collect_ld_library_path(bin_dir)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _check_health(port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


class LlamaServerClient:
    """Manages an OpenAI-compatible local llama-server process for CUDA GGUF inference."""

    def __init__(
        self,
        model_path: Union[str, Path],
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        model_id: str = "",
        work_dir: Union[str, Path] = "/tmp/llama_server",
        vram_gb: Optional[float] = None,
        port: Optional[int] = None,
        startup_timeout: int = 180,
        verbose: bool = False,
    ) -> None:
        self.model_path = str(Path(model_path).resolve())
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.model_id = model_id or Path(self.model_path).name
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.work_dir / "active_server.json"
        self.log_file = self.work_dir / "llama_server.log"
        self.proc: Optional[subprocess.Popen[str]] = None
        self._owns_process = False

        # Reuse an already-running healthy server only if model & config match
        if self.state_file.exists():
            try:
                state = json.loads(self.state_file.read_text(encoding="utf-8"))
                saved_port = int(state.get("port", 0))
                if (
                    state.get("model_path") == self.model_path
                    and int(state.get("n_ctx", self.n_ctx)) == self.n_ctx
                    and int(state.get("n_gpu_layers", self.n_gpu_layers)) == self.n_gpu_layers
                    and saved_port > 0
                    and _check_health(saved_port)
                ):
                    self.port = saved_port
                    self.base_url = f"http://127.0.0.1:{self.port}"
                    return
                # Terminate stale server with mismatched model/options before launching replacement
                old_pid = int(state.get("pid", 0))
                if old_pid > 0:
                    try:
                        os.kill(old_pid, 15)
                        time.sleep(1.0)
                    except OSError:
                        pass
            except Exception:
                pass

        server_bin, ld_path = ensure_llama_server_binary(work_dir=self.work_dir)
        self.port = int(port) if port else _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"

        ngl_arg = "99" if self.n_gpu_layers < 0 else str(self.n_gpu_layers)
        # Use q8_0 for both K and V so CUDA FlashAttention vector kernels stay active (q8_0-q4_0 falls back to slow f16 conversion)
        cmd: List[str] = [
            str(server_bin),
            "--model", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--jinja",
            "-fa", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "-c", str(self.n_ctx),
            "-ngl", ngl_arg,
            "--parallel", "1",
        ]
        detected_vram = detect_vram_gb() if vram_gb is None else float(vram_gb)
        if "cyberstrike" in self.model_id.lower() and detected_vram < 24.0:
            cmd.extend(["-ot", r"\.ffn_.*_exps\.=CPU"])

        env = os.environ.copy()
        if ld_path:
            env["LD_LIBRARY_PATH"] = ld_path

        log_fh = open(self.log_file, "w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        finally:
            log_fh.close()
        self._owns_process = True

        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = ""
                try:
                    tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
                except Exception:
                    pass
                raise RuntimeError(f"llama-server exited early (code={self.proc.returncode}):\n{tail}")
            if _check_health(self.port):
                try:
                    self.state_file.write_text(
                        json.dumps(
                            {
                                "port": self.port,
                                "pid": self.proc.pid,
                                "model_path": self.model_path,
                                "n_ctx": self.n_ctx,
                                "n_gpu_layers": self.n_gpu_layers,
                            }
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                return
            time.sleep(0.5)

        self.close()
        raise TimeoutError(f"llama-server did not become healthy within {startup_timeout}s")

    def _post_json(self, endpoint: str, payload: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code} on {endpoint}: {body}") from exc

    def create_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }
        for k, v in kwargs.items():
            if v is not None and k not in payload:
                payload[k] = v
        return self._post_json("/v1/chat/completions", payload)

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        timeout: int = 300,
        **kwargs: Any,
    ) -> Iterator[Dict[str, str]]:
        """Stream SSE chunks from /v1/chat/completions yielding reasoning and content deltas."""
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": True,
        }
        for k, v in kwargs.items():
            if v is not None and k not in payload:
                payload[k] = v

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except ValueError:
                        continue
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}) or {}
                    reasoning_delta = delta.get("reasoning_content") or ""
                    content_delta = delta.get("content") or ""
                    if reasoning_delta or content_delta:
                        yield {
                            "reasoning_delta": str(reasoning_delta),
                            "content_delta": str(content_delta),
                        }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code} on stream /v1/chat/completions: {err_body}") from exc

    def create_completion(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }
        for k, v in kwargs.items():
            if v is not None and k not in payload:
                payload[k] = v
        return self._post_json("/v1/completions", payload)

    def close(self) -> None:
        if self.proc is not None and self._owns_process:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            except Exception:
                pass
            finally:
                self.proc = None
        if self.state_file.exists():
            try:
                state = json.loads(self.state_file.read_text(encoding="utf-8"))
                if int(state.get("port", 0)) == self.port and not _check_health(self.port):
                    self.state_file.unlink(missing_ok=True)
            except Exception:
                pass
