"""Standalone ThreadingHTTPServer + SSE browser UI for Khwarizmi (Colab iframe & local web)."""

from __future__ import annotations

import datetime
import io
import json
import re
import secrets
import socket
import threading
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.model_registry import MODEL_PRESETS, get_gpu_info


_ACTIVE_HTTP_SERVER: Optional[ThreadingHTTPServer] = None
_CHAT_FILE_LOCK = threading.Lock()


def _safe_chat_id(chat_id: Optional[str]) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(chat_id or ""))
    if not cleaned:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        cleaned = f"chat-{ts}-{secrets.token_hex(2)}"
    return cleaned[:64]


def render_chat_markdown(chat_obj: Dict[str, Any]) -> str:
    """Export a saved chat JSON record to clean Markdown."""
    cfg = chat_obj.get("config") or {}
    lines = [
        f"# {chat_obj.get('title') or chat_obj.get('id')}",
        "",
        f"- **Chat ID:** `{chat_obj.get('id')}`",
        f"- **Mode:** `{chat_obj.get('mode', 'combined')}`",
        f"- **Model:** `{chat_obj.get('model', 'unknown')}`",
        f"- **Config:** `ctx={cfg.get('ctx_size', '?')}`, `temp={cfg.get('temperature', '?')}`, `max_tokens={cfg.get('max_tokens', '?')}`, `tools={cfg.get('enable_tools', '?')}`",
        f"- **Updated:** `{chat_obj.get('updated_at', '')}`",
        "",
        "---",
        "",
    ]
    for msg in chat_obj.get("messages") or []:
        role = str(msg.get("role", "user")).upper()
        lines.append(f"## {role}")
        lines.append("")
        if msg.get("thinking"):
            lines.append("<details><summary>Reasoning / Thinking</summary>\n")
            lines.append(str(msg["thinking"]))
            lines.append("\n</details>\n")
        if msg.get("activity_log"):
            lines.append("<details><summary>Activity Log</summary>\n\n```text")
            lines.append(str(msg["activity_log"]))
            lines.append("```\n</details>\n")
        lines.append(str(msg.get("content") or ""))
        lines.append("\n---\n")
    return "\n".join(lines)


class SavedChatsStore:
    """Thread-safe JSON chat persistence under logs_and_audits/saved_chats/."""

    def __init__(self, chats_dir: Path) -> None:
        self.chats_dir = chats_dir
        self.chats_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, chat_id: str) -> Path:
        return self.chats_dir / f"{_safe_chat_id(chat_id)}.json"

    def list_chats(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        with _CHAT_FILE_LOCK:
            for p in self.chats_dir.glob("*.json"):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    msgs = data.get("messages") or []
                    items.append(
                        {
                            "id": data.get("id") or p.stem,
                            "title": data.get("title") or p.stem,
                            "mode": data.get("mode") or "combined",
                            "model": data.get("model") or "",
                            "updated_at": data.get("updated_at") or "",
                            "message_count": len(msgs),
                        }
                    )
                except Exception:
                    continue
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def load(self, chat_id: str) -> Optional[Dict[str, Any]]:
        p = self._path(chat_id)
        if not p.exists():
            return None
        with _CHAT_FILE_LOCK:
            return json.loads(p.read_text(encoding="utf-8"))

    def save(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cid = _safe_chat_id(payload.get("id"))
        p = self._path(cid)
        existing: Dict[str, Any] = {}
        with _CHAT_FILE_LOCK:
            if p.exists():
                try:
                    existing = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            msgs = payload.get("messages") or []
            title = (payload.get("title") or "").strip()
            if not title:
                first_user = next(
                    (m.get("content", "") for m in msgs if m.get("role") == "user" and m.get("content")),
                    "",
                )
                title = first_user.replace("\n", " ").strip()[:56] or f"Chat {cid}"
            record = {
                "id": cid,
                "title": title,
                "created_at": existing.get("created_at") or now,
                "updated_at": now,
                "mode": payload.get("mode") or existing.get("mode") or "combined",
                "model": payload.get("model") or existing.get("model") or "",
                "config": payload.get("config") or existing.get("config") or {},
                "messages": msgs,
            }
            p.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    def delete(self, chat_id: str) -> bool:
        p = self._path(chat_id)
        with _CHAT_FILE_LOCK:
            if p.exists():
                p.unlink()
                return True
        return False

    def build_zip(self) -> bytes:
        buf = io.BytesIO()
        with _CHAT_FILE_LOCK, zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.chats_dir.glob("*.json")):
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    cid = obj.get("id") or p.stem
                    zf.writestr(f"json/{cid}.json", json.dumps(obj, indent=2))
                    zf.writestr(f"markdown/{cid}.md", render_chat_markdown(obj))
                except Exception:
                    continue
        return buf.getvalue()


HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Khwarizmi AI Chat & Verification Console</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --panel2:#11161d; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --warn:#d29922; --red:#f85149; --purple:#a371f7; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  header { background:var(--panel); border-bottom:1px solid var(--border); padding:8px 12px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; }
  .mode-bar { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
  .mode-btn { background:#0d1117; border:1px solid var(--border); color:var(--muted); border-radius:999px; padding:5px 12px; font-size:12px; font-weight:700; cursor:pointer; }
  .mode-btn:hover { border-color:var(--accent); color:var(--text); }
  .mode-btn.active { background:#1f6feb; border-color:#388bfd; color:#fff; }
  .mode-btn.active[data-mode="cybersecurity"] { background:#8957e5; border-color:#a371f7; }
  .mode-btn.active[data-mode="coding"] { background:#238636; border-color:#3fb950; }
  .config-strip { background:var(--panel2); border-bottom:1px solid var(--border); padding:6px 12px; display:flex; flex-wrap:wrap; gap:6px; align-items:center; font-size:11.5px; }
  .pill { background:#0d1117; border:1px solid var(--border); border-radius:999px; padding:2px 9px; color:var(--muted); white-space:nowrap; }
  .pill strong { color:var(--text); font-weight:600; }
  .pill.ok { border-color:var(--green); color:var(--green); }
  .pill.warn { border-color:var(--warn); color:var(--warn); }
  .pill.info { border-color:#388bfd66; color:#9ecbff; }
  .layout { flex:1; display:flex; min-height:0; }
  aside { width:315px; background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; min-height:0; }
  aside.hidden { display:none; }
  .tabs { display:flex; border-bottom:1px solid var(--border); }
  .tab-btn { flex:1; background:transparent; border:0; border-bottom:2px solid transparent; border-radius:0; padding:9px 6px; color:var(--muted); font-size:12px; font-weight:700; cursor:pointer; }
  .tab-btn.active { color:var(--text); border-bottom-color:var(--accent); background:#0d111755; }
  .tab-pane { flex:1; overflow-y:auto; padding:12px; display:none; flex-direction:column; gap:10px; }
  .tab-pane.active { display:flex; }
  label { font-size:11.5px; color:var(--muted); display:block; margin-bottom:4px; }
  select, input[type=text], input[type=number] { width:100%; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:12.5px; }
  button { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; cursor:pointer; font-size:12px; font-weight:600; }
  button:hover { border-color:var(--accent); }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  button.primary { background:#1f6feb; border-color:#388bfd; }
  button.danger { background:#3a1619; border-color:var(--red); color:#ff7b72; }
  button.sm { padding:3px 7px; font-size:11px; }
  .card { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:9px 10px; font-size:12px; }
  .card-title { font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin-bottom:6px; font-weight:700; }
  .kv { display:flex; justify-content:space-between; gap:8px; padding:2px 0; font-size:12px; border-bottom:1px solid #21262d; }
  .kv:last-child { border-bottom:0; }
  .kv span:first-child { color:var(--muted); }
  .kv span:last-child { color:var(--text); font-family:ui-monospace,monospace; text-align:right; word-break:break-all; }
  .chat-item { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 9px; cursor:pointer; display:flex; flex-direction:column; gap:5px; }
  .chat-item:hover { border-color:var(--accent); }
  .chat-item.active { border-color:var(--accent); background:#132033; }
  .chat-title { font-weight:600; font-size:12.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .chat-meta { font-size:11px; color:var(--muted); display:flex; justify-content:space-between; gap:6px; }
  .chat-actions { display:flex; gap:5px; flex-wrap:wrap; }
  main { flex:1; display:flex; flex-direction:column; min-width:0; }
  #chat { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:12px; }
  .empty-state { margin:auto; text-align:center; color:var(--muted); max-width:460px; font-size:13px; }
  .msg { max-width:94%; padding:10px 14px; border-radius:10px; border:1px solid var(--border); white-space:pre-wrap; word-break:break-word; }
  .msg.user { align-self:flex-end; background:#1c2d42; border-color:#2b4c73; }
  .msg.assistant { align-self:flex-start; background:var(--panel); width:100%; max-width:100%; }
  .think { background:#0d1117; border:1px dashed var(--border); border-radius:6px; padding:6px 10px; margin-bottom:8px; font-size:12px; color:var(--muted); }
  .think summary { cursor:pointer; color:var(--accent); font-weight:600; }
  .activity-card { background:#0f1622; border-left:3px solid var(--accent); padding:6px 10px; margin-bottom:8px; border-radius:4px; font-family:ui-monospace,monospace; font-size:11.5px; color:#b8d4ff; white-space:pre-wrap; }
  .verify-card { background:#111722; border-left:3px solid var(--purple); padding:6px 10px; margin-top:8px; border-radius:4px; font-family:ui-monospace,monospace; font-size:11.5px; color:#c9d1d9; white-space:pre-wrap; }
  .verify-card.ok { border-left-color:var(--green); }
  .verify-card.fail { border-left-color:var(--red); }
  .code-wrap { position:relative; margin:8px 0; }
  .copy-btn { position:absolute; top:6px; right:6px; padding:3px 7px; font-size:11px; opacity:0.85; }
  pre { background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:10px; overflow-x:auto; font-family:ui-monospace,monospace; font-size:12.5px; margin:0; }
  code { font-family:ui-monospace,monospace; font-size:12.5px; }
  #activityPanel { background:#0d1117; border-top:1px solid var(--border); padding:6px 12px; font-family:ui-monospace,monospace; font-size:11.5px; color:#9ecbff; max-height:110px; overflow-y:auto; white-space:pre-wrap; }
  #switchLog, #verifyBox { font-family:ui-monospace,monospace; font-size:11px; color:var(--muted); background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:8px; max-height:220px; overflow-y:auto; white-space:pre-wrap; }
  #switchLog { display:none; }
  footer { background:var(--panel); border-top:1px solid var(--border); padding:10px 14px; display:flex; gap:8px; align-items:flex-end; }
  textarea { flex:1; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px 11px; font:inherit; resize:none; min-height:44px; max-height:160px; }
  .row { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
</style>
</head>
<body>
<header>
  <div class="mode-bar">
    <button onclick="document.getElementById('sidebar').classList.toggle('hidden')" title="Toggle sidebar">☰ Panel</button>
    <button class="mode-btn" data-mode="coding" onclick="selectMode('coding')">💻 Code</button>
    <button class="mode-btn" data-mode="cybersecurity" onclick="selectMode('cybersecurity')">🛡️ CyberSec</button>
    <button class="mode-btn active" data-mode="combined" onclick="selectMode('combined')">⚡ Combined</button>
    <button class="mode-btn" data-mode="general" onclick="selectMode('general')">💬 General</button>
  </div>
  <div class="row">
    <button class="sm" onclick="startNewChat()">+ New Chat</button>
    <button class="sm" onclick="verifyLastCode()">✓ Verify Last Code</button>
    <button class="sm" onclick="downloadCurrentChat('md')">↓ .md</button>
    <button class="sm" onclick="downloadCurrentChat('json')">↓ .json</button>
    <button class="sm" onclick="refreshStatus()">↻</button>
  </div>
</header>

<div class="config-strip" id="activeConfigStrip">
  <span id="modeBadge" class="pill warn">Checking...</span>
  <span id="modelPill" class="pill info">Model: ...</span>
  <span id="gpuPill" class="pill">GPU: ...</span>
  <span id="modePill" class="pill info">Profile: <strong>Combined</strong></span>
  <span id="ctxPill" class="pill">Ctx: <strong>8192</strong></span>
  <span id="tempPill" class="pill">Temp: <strong>0.2</strong></span>
  <span id="tokPill" class="pill">MaxTok: <strong>4096</strong></span>
  <span id="toolsPill" class="pill">Sandbox: <strong>ON</strong></span>
</div>

<div class="layout">
  <aside id="sidebar">
    <div class="tabs">
      <button class="tab-btn active" data-tab="chats" onclick="openTab('chats')">💬 Chats (<span id="chatCount">0</span>)</button>
      <button class="tab-btn" data-tab="config" onclick="openTab('config')">⚙ Config</button>
      <button class="tab-btn" data-tab="sandbox" onclick="openTab('sandbox')">🧪 Sandbox</button>
    </div>

    <div id="tab-chats" class="tab-pane active">
      <div class="row" style="justify-content:space-between;">
        <button class="primary sm" style="flex:1" onclick="startNewChat()">+ New Chat</button>
        <button class="sm" onclick="downloadAllChats()">↓ All (.zip)</button>
      </div>
      <div id="chatList" style="display:flex;flex-direction:column;gap:7px;"></div>
    </div>

    <div id="tab-config" class="tab-pane">
      <div class="card">
        <div class="card-title">Current Active Configuration</div>
        <div class="kv"><span>Runtime Mode</span><span id="cfgModeBadge">...</span></div>
        <div class="kv"><span>Active Profile</span><span id="cfgMode">combined</span></div>
        <div class="kv"><span>Loaded Model</span><span id="cfgModel">...</span></div>
        <div class="kv"><span>Quantization</span><span id="cfgQuant">...</span></div>
        <div class="kv"><span>Context Size</span><span id="cfgCtx">8192</span></div>
        <div class="kv"><span>Temperature</span><span id="cfgTemp">0.2</span></div>
        <div class="kv"><span>Max Tokens</span><span id="cfgTok">4096</span></div>
        <div class="kv"><span>GPU</span><span id="cfgGpu">...</span></div>
      </div>

      <div class="card" style="display:flex;flex-direction:column;gap:8px;">
        <div class="card-title">Generation & Verification</div>
        <div class="row">
          <input type="checkbox" id="enableTools" checked onchange="syncConfigBadges()" />
          <label for="enableTools" style="margin:0;color:var(--text);">Enable Sandbox Tools</label>
        </div>
        <div class="row">
          <input type="checkbox" id="autoVerify" checked />
          <label for="autoVerify" style="margin:0;color:var(--text);">Auto-verify Python blocks</label>
        </div>
        <div class="row">
          <div style="flex:1"><label>Temp</label><input type="number" id="temp" value="0.2" step="0.05" min="0" max="1.5" onchange="syncConfigBadges()" /></div>
          <div style="flex:1"><label>Max Tokens</label><input type="number" id="maxTokens" value="4096" step="256" min="256" max="8192" onchange="syncConfigBadges()" /></div>
        </div>
      </div>

      <div class="card" style="display:flex;flex-direction:column;gap:8px;">
        <div class="card-title">Selectable Models</div>
        <div>
          <label>Model Preset</label>
          <select id="preset" onchange="document.getElementById('customBox').style.display=this.value==='custom'?'block':'none'">
            <option value="cyberneurova27b">cyberneurova27b — CyberNeurova-Qwen3.8-27B (Default)</option>
            <option value="coder27b">coder27b — Qwen3.8-27B Coder EfficientThink</option>
            <option value="cyberstrike">cyberstrike — CyberStrike-OffSec-35B MoE</option>
            <option value="custom">Custom Hugging Face Repo / GGUF...</option>
          </select>
        </div>
        <div id="customBox" style="display:none;">
          <label>HF Repo ID</label>
          <input type="text" id="customRepo" placeholder="user/repo-GGUF" />
          <label style="margin-top:6px;">Quant Tag</label>
          <input type="text" id="customQuant" value="AUTO" />
        </div>
        <button id="switchBtn" class="primary" onclick="switchModel()">Apply & Load / Switch Model</button>
        <button class="danger" onclick="stopModel()">Unload Model & Free VRAM</button>
        <div id="switchLog"></div>
      </div>
    </div>

    <div id="tab-sandbox" class="tab-pane">
      <div class="card" style="display:flex;flex-direction:column;gap:8px;">
        <div class="card-title">Isolated Sandbox Verification</div>
        <button class="primary" onclick="verifyLastCode()">Verify Last Code in Sandbox</button>
        <div id="verifyBox">No verification run yet.</div>
      </div>
    </div>
  </aside>

  <main>
    <div id="chat"></div>
    <div id="activityPanel">Ready. Send a message to see live AI planning, thinking, and sandbox logs.</div>
    <footer>
      <textarea id="prompt" placeholder="Ask a coding, cybersecurity, or general question (Shift+Enter for newline, Enter to send)..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg();}"></textarea>
      <button id="sendBtn" class="primary" onclick="sendMsg()">Send</button>
      <button id="stopBtn" class="danger" style="display:none" onclick="abortStream()">Stop</button>
    </footer>
  </main>
</div>

<script>
let currentMode = "combined";
let currentChatId = null;
let messages = [];
let serverProfiles = {};
let lastStatus = null;
let controller = null;
let initialSyncDone = false;

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function openTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === "tab-" + tabName));
}

function setActivity(text) {
  const el = document.getElementById("activityPanel");
  el.textContent = text || "Ready.";
  el.scrollTop = el.scrollHeight;
}

function copyCode(btn) {
  const code = btn.parentElement.querySelector("code").textContent;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = "Copied!";
    setTimeout(() => btn.textContent = "Copy", 1200);
  });
}

function renderMarkdownLite(text) {
  const parts = String(text || "").split(/```/);
  return parts.map((part, idx) => {
    if (idx % 2 === 1) {
      const nl = part.indexOf("\n");
      const code = nl >= 0 ? part.slice(nl + 1) : part;
      return `<div class="code-wrap"><button class="copy-btn" onclick="copyCode(this)">Copy</button><pre><code>${esc(code)}</code></pre></div>`;
    }
    return esc(part).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }).join("");
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function syncConfigBadges() {
  const temp = document.getElementById("temp").value;
  const maxTok = document.getElementById("maxTokens").value;
  const toolsOn = document.getElementById("enableTools").checked;
  const prof = serverProfiles[currentMode] || {label: currentMode};
  const ctx = (lastStatus && lastStatus.ctx_size) || 8192;

  document.getElementById("modePill").innerHTML = `Profile: <strong>${esc(prof.label || currentMode)}</strong>`;
  document.getElementById("ctxPill").innerHTML = `Ctx: <strong>${esc(ctx)}</strong>`;
  document.getElementById("tempPill").innerHTML = `Temp: <strong>${esc(temp)}</strong>`;
  document.getElementById("tokPill").innerHTML = `MaxTok: <strong>${esc(maxTok)}</strong>`;
  document.getElementById("toolsPill").innerHTML = `Sandbox: <strong>${toolsOn ? "ON" : "OFF"}</strong>`;

  document.getElementById("cfgMode").textContent = `${prof.label || currentMode} (${currentMode})`;
  document.getElementById("cfgCtx").textContent = String(ctx);
  document.getElementById("cfgTemp").textContent = String(temp);
  document.getElementById("cfgTok").textContent = String(maxTok);
}

async function selectMode(mode) {
  currentMode = mode;
  document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  const r = await fetch("./api/profile", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({profile: mode}),
  });
  if (r.ok) {
    const d = await r.json();
    document.getElementById("temp").value = d.temperature;
    document.getElementById("maxTokens").value = d.max_tokens;
    document.getElementById("enableTools").checked = Boolean(d.enable_tools);
    setActivity(`[Profile] Switched to '${mode}' (ctx=${d.ctx_size}, temp=${d.temperature}, tools=${d.enable_tools})`);
  }
  await refreshStatus();
}

function renderAllMessages() {
  const chat = document.getElementById("chat");
  chat.innerHTML = "";
  if (messages.length === 0) {
    chat.innerHTML = `<div class="empty-state"><h3>Khwarizmi AI Chat Ready</h3><p>Live AI planning, reasoning, and isolated sandbox verification stream directly in real time. Switch models or profiles anytime from the top bar or <strong>⚙ Config</strong> tab.</p></div>`;
    return;
  }
  for (const m of messages) {
    if (m.role === "user") {
      const uDiv = document.createElement("div");
      uDiv.className = "msg user";
      uDiv.textContent = m.content || "";
      chat.appendChild(uDiv);
    } else {
      const aDiv = document.createElement("div");
      aDiv.className = "msg assistant";
      if (m.activity_log) {
        const act = document.createElement("details");
        act.className = "think";
        act.innerHTML = `<summary>📋 AI Activity & Planning Log</summary><div class="activity-card">${esc(m.activity_log)}</div>`;
        aDiv.appendChild(act);
      }
      if (m.thinking) {
        const th = document.createElement("details");
        th.className = "think";
        th.innerHTML = `<summary>💭 AI Planning / Reasoning (${m.thinking.length} chars)</summary><div>${esc(m.thinking)}</div>`;
        aDiv.appendChild(th);
      }
      const bDiv = document.createElement("div");
      bDiv.innerHTML = renderMarkdownLite(m.content || "");
      aDiv.appendChild(bDiv);
      if (m.verification) {
        const vDiv = document.createElement("div");
        vDiv.className = "verify-card " + (m.verification.passed ? "ok" : "fail");
        vDiv.textContent = `Sandbox: passed=${m.verification.passed} | score=${m.verification.overall_score} | ${JSON.stringify(m.verification.diagnostics || [])}`;
        aDiv.appendChild(vDiv);
      }
      chat.appendChild(aDiv);
    }
  }
  chat.scrollTop = chat.scrollHeight;
}

async function refreshChatList() {
  const r = await fetch("./api/chats");
  const d = await r.json();
  const chats = d.chats || [];
  document.getElementById("chatCount").textContent = String(chats.length);
  const list = document.getElementById("chatList");
  list.innerHTML = "";
  if (chats.length === 0) {
    list.innerHTML = `<div style="font-size:12px;color:var(--muted);padding:6px;">No saved chats yet.</div>`;
    return;
  }
  for (const c of chats) {
    const el = document.createElement("div");
    el.className = "chat-item" + (c.id === currentChatId ? " active" : "");
    el.onclick = () => openSavedChat(c.id);
    const shortDate = (c.updated_at || "").replace("T", " ").slice(5, 16);
    el.innerHTML = `
      <div class="chat-title" title="${esc(c.title)}">${esc(c.title)}</div>
      <div class="chat-meta"><span>${esc(c.mode)} · ${c.message_count} msgs</span><span>${esc(shortDate)}</span></div>
      <div class="chat-actions">
        <button class="sm" onclick="event.stopPropagation();downloadChatById('${esc(c.id)}','md')">↓ .md</button>
        <button class="sm" onclick="event.stopPropagation();downloadChatById('${esc(c.id)}','json')">↓ .json</button>
        <button class="sm danger" onclick="event.stopPropagation();deleteChatById('${esc(c.id)}')">✕</button>
      </div>`;
    list.appendChild(el);
  }
}

async function openSavedChat(chatId) {
  const r = await fetch(`./api/chats/${encodeURIComponent(chatId)}`);
  if (!r.ok) return;
  const c = await r.json();
  currentChatId = c.id;
  messages = c.messages || [];
  renderAllMessages();
  await refreshChatList();
}

async function saveCurrentChat() {
  if (messages.length === 0) return;
  const r = await fetch("./api/chats/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      id: currentChatId,
      mode: currentMode,
      model: (lastStatus && lastStatus.model_id) || "",
      config: {
        ctx_size: (lastStatus && lastStatus.ctx_size) || 8192,
        temperature: Number(document.getElementById("temp").value),
        max_tokens: Number(document.getElementById("maxTokens").value),
        enable_tools: document.getElementById("enableTools").checked,
      },
      messages,
    }),
  });
  if (r.ok) {
    const saved = await r.json();
    currentChatId = saved.id;
    await refreshChatList();
  }
}

function startNewChat() {
  currentChatId = null;
  messages = [];
  renderAllMessages();
  refreshChatList();
}

async function deleteChatById(chatId) {
  await fetch("./api/chats/delete", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({id: chatId}),
  });
  if (currentChatId === chatId) startNewChat();
  else await refreshChatList();
}

async function downloadChatById(chatId, fmt) {
  const r = await fetch(`./api/chats/${encodeURIComponent(chatId)}/download?format=${fmt}`);
  if (!r.ok) return;
  triggerBlobDownload(await r.blob(), `${chatId}.${fmt}`);
}

async function downloadCurrentChat(fmt) {
  if (currentChatId) {
    await saveCurrentChat();
    return downloadChatById(currentChatId, fmt);
  }
}

async function downloadAllChats() {
  const r = await fetch("./api/chats/export_all.zip");
  if (r.ok) triggerBlobDownload(await r.blob(), "khwarizmi-all-chats.zip");
}

async function refreshStatus() {
  const r = await fetch("./api/status");
  const d = await r.json();
  lastStatus = d.status;
  serverProfiles = d.profiles || serverProfiles;

  const badge = document.getElementById("modeBadge");
  if (lastStatus.is_stub) {
    badge.className = "pill warn";
    badge.textContent = "⚠️ STUB (Dummy Replies — set USE_STUB_CHAT = False for real AI)";
    document.getElementById("cfgModeBadge").textContent = "STUB";
  } else {
    badge.className = "pill ok";
    badge.textContent = "✅ LIVE MODEL";
    document.getElementById("cfgModeBadge").textContent = lastStatus.is_gguf ? "LIVE GGUF" : "LIVE HF";
  }

  document.getElementById("modelPill").textContent = `Model: ${lastStatus.model_id} (${lastStatus.quantization})`;
  document.getElementById("gpuPill").textContent = `GPU: ${lastStatus.gpu.summary}`;
  document.getElementById("cfgModel").textContent = lastStatus.model_id;
  document.getElementById("cfgQuant").textContent = lastStatus.quantization;
  document.getElementById("cfgGpu").textContent = lastStatus.gpu.summary;

  if (!initialSyncDone) {
    initialSyncDone = true;
    currentMode = lastStatus.profile || "combined";
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === currentMode));
    if (document.querySelector(`#preset option[value="${lastStatus.model_preset}"]`)) {
      document.getElementById("preset").value = lastStatus.model_preset;
    }
    document.getElementById("temp").value = lastStatus.temperature;
    document.getElementById("maxTokens").value = lastStatus.max_tokens;
    document.getElementById("enableTools").checked = Boolean(lastStatus.enable_tools);
  }
  syncConfigBadges();
}

async function switchModel() {
  const btn = document.getElementById("switchBtn");
  const logBox = document.getElementById("switchLog");
  btn.disabled = true;
  logBox.style.display = "block";
  logBox.textContent = "Switching model...\n";
  setActivity("Switching active AI model...");
  try {
    const preset = document.getElementById("preset").value;
    const target = preset === "custom" ? document.getElementById("customRepo").value : preset;
    const quant = preset === "custom" ? document.getElementById("customQuant").value : null;
    const r = await fetch("./api/switch_model", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({preset: target, quant}),
    });
    const d = await r.json();
    if (d.ok) {
      logBox.textContent += `Loaded: ${d.resolved.repo} (${d.resolved.quant})\n`;
      setActivity(`[Model] Switched to ${d.resolved.repo} (${d.resolved.quant})`);
    } else {
      logBox.textContent += `ERROR: ${d.error}\n`;
      setActivity(`[Model Error] ${d.error}`);
    }
  } finally {
    btn.disabled = false;
    await refreshStatus();
  }
}

async function stopModel() {
  const r = await fetch("./api/stop_model", {method: "POST"});
  const d = await r.json();
  setActivity(d.message || "Model unloaded.");
  await refreshStatus();
}

async function verifyLastCode() {
  const r = await fetch("./api/verify", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
  const d = await r.json();
  document.getElementById("verifyBox").textContent = JSON.stringify(d, null, 2);
  openTab("sandbox");
  setActivity(`[Sandbox] passed=${d.passed} | score=${d.overall_score}`);
}

function abortStream() {
  if (controller) controller.abort();
}

async function sendMsg() {
  const input = document.getElementById("prompt");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";

  const chat = document.getElementById("chat");
  if (messages.length === 0) chat.innerHTML = "";

  messages.push({role: "user", content: text});
  const uDiv = document.createElement("div");
  uDiv.className = "msg user";
  uDiv.textContent = text;
  chat.appendChild(uDiv);

  const aDiv = document.createElement("div");
  aDiv.className = "msg assistant";
  const actEl = document.createElement("div");
  actEl.className = "activity-card";
  actEl.textContent = "⏳ [1/4] Planning response...";
  const thinkEl = document.createElement("details");
  thinkEl.className = "think";
  thinkEl.open = true;
  thinkEl.style.display = "none";
  thinkEl.innerHTML = "<summary>💭 AI Planning / Thinking...</summary><div class='tBody'></div>";
  const bodyEl = document.createElement("div");
  const verifEl = document.createElement("div");
  verifEl.style.display = "none";
  aDiv.append(actEl, thinkEl, bodyEl, verifEl);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  controller = new AbortController();
  document.getElementById("sendBtn").style.display = "none";
  document.getElementById("stopBtn").style.display = "inline-block";
  setActivity("⏳ [1/4] Sending prompt and starting AI reasoning...");

  let finalEvent = null;
  try {
    const res = await fetch("./api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      signal: controller.signal,
      body: JSON.stringify({
        message: text,
        temperature: Number(document.getElementById("temp").value),
        max_tokens: Number(document.getElementById("maxTokens").value),
        enable_tools: document.getElementById("enableTools").checked,
        auto_verify: document.getElementById("autoVerify").checked,
      }),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith("data:")) continue;
        const ev = JSON.parse(ln.slice(5));
        if (ev.error) {
          bodyEl.innerHTML += `<div style="color:#f85149;">Error: ${esc(ev.error)}</div>`;
          setActivity("Error: " + ev.error);
          continue;
        }
        if (ev.activity_log) {
          actEl.textContent = ev.activity_log;
          setActivity(ev.activity_log);
        }
        if (ev.thinking) {
          thinkEl.style.display = "block";
          thinkEl.querySelector(".tBody").textContent = ev.thinking;
          thinkEl.querySelector("summary").textContent = `💭 AI Planning / Reasoning (${ev.thinking.length} chars)`;
        }
        if (ev.partial_reply || ev.reply) {
          bodyEl.innerHTML = renderMarkdownLite(ev.reply || ev.partial_reply);
        }
        if (ev.verification) {
          verifEl.style.display = "block";
          verifEl.className = "verify-card " + (ev.verification.passed ? "ok" : "fail");
          verifEl.textContent = `Sandbox: passed=${ev.verification.passed} | score=${ev.verification.overall_score}`;
          document.getElementById("verifyBox").textContent = JSON.stringify(ev.verification, null, 2);
        }
        if (ev.done) {
          finalEvent = ev;
          thinkEl.open = false;
        }
        chat.scrollTop = chat.scrollHeight;
      }
    }
    if (finalEvent) {
      messages.push({
        role: "assistant",
        content: finalEvent.reply || "",
        thinking: finalEvent.thinking || "",
        activity_log: finalEvent.activity_log || "",
        verification: finalEvent.verification || null,
      });
      await saveCurrentChat();
    }
  } catch (e) {
    if (e.name === "AbortError") {
      actEl.textContent += "\n[Stopped by user]";
      setActivity("[Stopped by user]");
    } else {
      bodyEl.innerHTML += `<div style="color:#f85149;">${esc(e.message)}</div>`;
      setActivity("Error: " + e.message);
    }
  } finally {
    controller = null;
    document.getElementById("sendBtn").style.display = "inline-block";
    document.getElementById("stopBtn").style.display = "none";
    await refreshStatus();
  }
}

(async () => {
  await refreshStatus();
  await refreshChatList();
  renderAllMessages();
})();
</script>
</body>
</html>
"""


def find_free_port(preferred_port: int = 7860, max_tries: int = 100) -> int:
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


def stop_standalone_ui() -> None:
    """Shut down any active standalone HTTP UI server cleanly."""
    global _ACTIVE_HTTP_SERVER
    if _ACTIVE_HTTP_SERVER is not None:
        try:
            _ACTIVE_HTTP_SERVER.shutdown()
            _ACTIVE_HTTP_SERVER.server_close()
        except Exception:
            pass
        _ACTIVE_HTTP_SERVER = None


def launch_standalone_ui(
    session: Any,
    server_port: Optional[int] = None,
    ui_height: int = 840,
    show_popout_link: bool = True,
    block: Optional[bool] = None,
) -> Dict[str, Any]:
    """Launch the SSE-streaming standalone web UI (Colab iframe or local browser)."""
    global _ACTIVE_HTTP_SERVER
    stop_standalone_ui()

    chats_store = SavedChatsStore(session.paths.logs_and_audits / "saved_chats")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _parsed(self) -> urllib.parse.ParseResult:
            return urllib.parse.urlparse(self.path)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            code: int = 200,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, code: int = 200) -> None:
            self._send_bytes(json.dumps(obj, default=str).encode("utf-8"), "application/json", code=code)

        def _sse_headers(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

        def _sse_send(self, obj: Any) -> None:
            self.wfile.write(("data: " + json.dumps(obj, default=str) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def do_GET(self) -> None:
            parsed = self._parsed()
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in {"/", ""}:
                self._send_bytes(HTML_UI.encode("utf-8"), "text/html; charset=utf-8")
                return

            if route == "/api/status":
                self._send_json(
                    {
                        "status": session.status_summary(),
                        "profiles": session.profiles,
                        "presets": MODEL_PRESETS,
                        "gpu": get_gpu_info(),
                    }
                )
                return

            if route == "/api/chats":
                self._send_json({"chats": chats_store.list_chats()})
                return

            if route == "/api/chats/export_all.zip":
                zbytes = chats_store.build_zip()
                self._send_bytes(
                    zbytes,
                    "application/zip",
                    extra_headers={"Content-Disposition": 'attachment; filename="khwarizmi-all-chats.zip"'},
                )
                return

            m_dl = re.match(r"^/api/chats/([^/]+)/download$", route)
            if m_dl:
                cid = urllib.parse.unquote(m_dl.group(1))
                chat = chats_store.load(cid)
                if not chat:
                    self.send_error(404)
                    return
                fmt = (qs.get("format") or ["md"])[0].lower()
                if fmt == "json":
                    self._send_bytes(
                        json.dumps(chat, indent=2).encode("utf-8"),
                        "application/json; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="{chat["id"]}.json"'},
                    )
                else:
                    self._send_bytes(
                        render_chat_markdown(chat).encode("utf-8"),
                        "text/markdown; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="{chat["id"]}.md"'},
                    )
                return

            m_get = re.match(r"^/api/chats/([^/]+)$", route)
            if m_get:
                cid = urllib.parse.unquote(m_get.group(1))
                chat = chats_store.load(cid)
                if not chat:
                    self.send_error(404)
                    return
                self._send_json(chat)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            route = self._parsed().path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if route == "/api/profile":
                try:
                    cfg = session.set_profile(body.get("profile", "combined"))
                    self._send_json(cfg)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, code=400)
                return

            if route == "/api/switch_model":
                try:
                    res = session.switch_model(
                        body.get("preset", "cyberneurova27b"),
                        quant_override=body.get("quant"),
                    )
                    self._send_json({"ok": True, "resolved": res})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, code=500)
                return

            if route == "/api/stop_model":
                if hasattr(session.primary_model, "unload"):
                    session.primary_model.unload()
                self._send_json({"ok": True, "message": "Model unloaded and VRAM freed."})
                return

            if route == "/api/verify":
                if not session.last_generated_code:
                    self._send_json({"passed": False, "overall_score": 0.0, "diagnostics": ["No generated Python code yet."]})
                    return
                self._send_json(session.verify_code(session.last_generated_code))
                return

            if route == "/api/chats/save":
                try:
                    self._send_json(chats_store.save(body))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, code=400)
                return

            if route == "/api/chats/delete":
                self._send_json({"ok": chats_store.delete(body.get("id", ""))})
                return

            if route == "/api/chat":
                self._sse_headers()
                try:
                    msg = str(body.get("message", "")).strip()
                    if not msg:
                        self._sse_send({"error": "Message cannot be empty."})
                        return
                    if "temperature" in body:
                        session.temperature = float(body["temperature"])
                    if "max_tokens" in body:
                        session.max_tokens = int(body["max_tokens"])
                    if "enable_tools" in body:
                        session.enable_tools = bool(body["enable_tools"])
                    auto_verify = bool(body.get("auto_verify", True))

                    for ev in session.stream_message(msg, auto_verify_code=auto_verify):
                        self._sse_send(ev)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        self._sse_send({"error": str(exc)})
                    except Exception:
                        pass
                return

            self.send_error(404)

    chosen_port = find_free_port(server_port or 7860)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", chosen_port), _Handler)
    _ACTIVE_HTTP_SERVER = server
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{chosen_port}/"
    print(f"Khwarizmi Standalone Web UI running at {url}", flush=True)

    from colab_bootstrap import is_colab_runtime

    in_colab = is_colab_runtime()
    if in_colab:
        try:
            from google.colab import output  # type: ignore

            if show_popout_link:
                output.serve_kernel_port_as_window(chosen_port, anchor_text="Open Khwarizmi Chat UI in New Tab")
            output.serve_kernel_port_as_iframe(chosen_port, height=ui_height)
        except Exception as exc:
            print(f"Colab iframe display unavailable ({exc}); open {url}", flush=True)
    elif block is True:
        try:
            thread.join()
        except KeyboardInterrupt:
            stop_standalone_ui()

    return {"port": chosen_port, "url": url, "server": server}
