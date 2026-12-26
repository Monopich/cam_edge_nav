#!/usr/bin/env python3
"""Deploy to Hugging Face Spaces (free static SDK by default, optional Docker).

Fixes Windows cmd/terminal Ctrl+V paste issues by supporting:
  1. HF_TOKEN in environment or local `.env` file (gitignored, never uploaded)
  2. Topmost Windows Tkinter GUI popup with normal Ctrl+V & 1-click "Paste from Clipboard & Deploy"
  3. Automatic token sanitization (strips hidden Windows console ^V / whitespace)
  4. Writes non-sensitive progress logs to `runs/deploy_cloud.log` (never logs the token!).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "runs" / "deploy_cloud.log"

SPACE_README_HEADER = """---
title: Cambodia Edge-Nav
emoji: 🦯
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Camera-GPS safe route optimization + AR Live Navigation
---

"""

INCLUDE_DIRS = ("configs", "src", "scripts", "web")
INCLUDE_FILES = ("Dockerfile", "requirements.txt", "yolo11n.pt", ".dockerignore")
IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
HF_TOKEN_RE = re.compile(r"(hf_[A-Za-z0-9]{20,})")


def log(msg: str) -> None:
    print(msg, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


def clean_hf_token(raw: str) -> str:
    """Extract clean `hf_...` token even if Windows console prepended ^V (\x16) or quotes/spaces."""
    m = HF_TOKEN_RE.search(raw or "")
    if m:
        return m.group(1)
    cleaned = re.sub(r"[\x00-\x1f\x7f\s\"']+", "", raw or "")
    return cleaned


def read_local_env_key(name: str) -> str:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == name:
            return v.strip().strip('"').strip("'")
    return ""


def prompt_token_gui() -> str:
    """Pop a topmost Windows dialog where Ctrl+V and 1-click Clipboard Paste always work reliably."""
    try:
        import tkinter as tk
    except Exception:
        return ""

    result = {"token": ""}
    root = tk.Tk()
    root.title("Deploy Cambodia Edge-Nav to Free Cloud (Hugging Face)")
    root.geometry("540x250")
    root.configure(bg="#0f172a")
    root.attributes("-topmost", True)
    root.lift()
    root.focus_force()

    lbl_title = tk.Label(
        root,
        text="🚀 Deploy Cambodia Edge-Nav to Hugging Face Cloud",
        font=("Segoe UI", 12, "bold"),
        fg="#38bdf8",
        bg="#0f172a",
    )
    lbl_title.pack(pady=(16, 6))

    lbl_sub = tk.Label(
        root,
        text="Paste your Hugging Face WRITE token (starts with hf_...):",
        font=("Segoe UI", 10),
        fg="#e2e8f0",
        bg="#0f172a",
    )
    lbl_sub.pack(pady=(0, 8))

    token_var = tk.StringVar()
    # Auto-prefill if clipboard already holds an hf_... token!
    try:
        clip = root.clipboard_get()
        m = HF_TOKEN_RE.search(clip or "")
        if m:
            token_var.set(m.group(1))
    except Exception:
        pass

    entry = tk.Entry(
        root,
        textvariable=token_var,
        font=("Consolas", 11),
        width=48,
        show="•",
        bg="#1e293b",
        fg="#f8fafc",
        insertbackground="#f8fafc",
        relief="flat",
    )
    entry.pack(pady=6, ipady=6)
    entry.focus_set()

    status_var = tk.StringVar(
        value="Token auto-detected from clipboard! Click Deploy below."
        if token_var.get()
        else "Tip: Press Ctrl+V or click 'Paste from Clipboard', then click Deploy."
    )
    lbl_status = tk.Label(root, textvariable=status_var, font=("Segoe UI", 9), fg="#86efac", bg="#0f172a")
    lbl_status.pack(pady=(4, 10))

    btn_frame = tk.Frame(root, bg="#0f172a")
    btn_frame.pack(pady=6)

    def do_paste() -> None:
        try:
            clip = root.clipboard_get()
            tok = clean_hf_token(clip)
            if tok:
                token_var.set(tok)
                status_var.set("✓ Token pasted from clipboard! Click 'Deploy to Cloud Now'.")
            else:
                status_var.set("Clipboard is empty — copy your hf_... token from browser first.")
        except Exception:
            status_var.set("Could not read clipboard — click inside the box and press Ctrl+V.")

    def do_submit(_event=None) -> None:
        tok = clean_hf_token(token_var.get())
        if not tok.startswith("hf_"):
            status_var.set("⚠ Token should start with 'hf_'. Please copy your Write token again.")
            return
        result["token"] = tok
        root.destroy()

    btn_paste = tk.Button(
        btn_frame,
        text="📋 Paste from Clipboard",
        command=do_paste,
        font=("Segoe UI", 10),
        bg="#334155",
        fg="#ffffff",
        padx=12,
        pady=6,
        relief="flat",
    )
    btn_paste.pack(side="left", padx=6)

    btn_deploy = tk.Button(
        btn_frame,
        text="🚀 Deploy to Cloud Now",
        command=do_submit,
        font=("Segoe UI", 10, "bold"),
        bg="#0284c7",
        fg="#ffffff",
        padx=16,
        pady=6,
        relief="flat",
    )
    btn_deploy.pack(side="left", padx=6)

    root.bind("<Return>", do_submit)
    root.mainloop()
    return result["token"]


def build_staging_dir(tmp: Path, sdk: str = "docker") -> Path:
    stage = tmp / "space"
    stage.mkdir(parents=True)
    if sdk == "static":
        shutil.copytree(ROOT / "web", stage / "static", ignore=IGNORE_PATTERNS)
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        html = html.replace(
            '  <script src="/static/ar_view.js',
            '  <script src="/static/cloud_edge.js?v=16"></script>\n  <script src="/static/ar_view.js',
        )
        (stage / "index.html").write_text(html, encoding="utf-8")
        cache = ROOT / "data" / "tts_cache_km"
        if cache.exists():
            (stage / "tts_cache_km").mkdir()
            for audio in cache.glob("*.mp3"):
                shutil.copy2(audio, stage / "tts_cache_km" / audio.name)
        header = SPACE_README_HEADER.replace("sdk: docker\napp_port: 7860", "sdk: static\napp_file: index.html")
        (stage / "README.md").write_text(
            header + "# Cambodia Edge-Nav\n\n"
            "Browser-based object detection and OpenStreetMap walking routes. "
            "Camera frames are processed on your device. The first launch downloads the detector.\n\n"
            "This static version runs quantized D-FINE Nano ONNX object detection in a Web Worker "
            "(plus asynchronous Depth-Anything-V2-Small on desktop browsers; mobile browsers disable "
            "depth AI by default to stay within browser memory limits). "
            "Performance depends on your device. Khmer speech uses cached audio where available "
            "and browser voices otherwise.\n",
            encoding="utf-8",
        )
        return stage
    for d in INCLUDE_DIRS:
        shutil.copytree(ROOT / d, stage / d, ignore=IGNORE_PATTERNS)
    for f in INCLUDE_FILES:
        src = ROOT / f
        if not src.exists():
            raise FileNotFoundError(f"Required file missing: {src}")
        shutil.copy2(src, stage / f)
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    (stage / "README.md").write_text(SPACE_README_HEADER + readme, encoding="utf-8")
    return stage


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy Cambodia Edge-Nav to Hugging Face Spaces")
    ap.add_argument("--space", default="cambodia-edge-nav", help="Space name (created under your HF username)")
    ap.add_argument("--sdk", choices=("static", "docker"), default="static", help="Static runs on your device; Docker requires eligible hosting")
    ap.add_argument("--private", action="store_true", help="Create the Space as private")
    ap.add_argument("--skip-secret", action="store_true", help="Do not copy GOOGLE_MAPS_API_KEY to Space secrets")
    ap.add_argument("--no-gui", action="store_true", help="Disable Tkinter popup prompt")
    args = ap.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("=== Cambodia Edge-Nav Cloud Deployment Log ===\n", encoding="utf-8")

    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        log("ERROR: huggingface_hub is missing. Run: .venv\\Scripts\\pip install -U huggingface_hub")
        sys.exit(1)

    raw_tok = os.getenv("HF_TOKEN", "").strip() or read_local_env_key("HF_TOKEN") or get_token() or ""
    token = clean_hf_token(raw_tok)
    if not token and not args.no_gui:
        token = prompt_token_gui()
    if not token and sys.stdin and sys.stdin.isatty():
        print("Paste your Hugging Face WRITE token (starts with hf_...) and press Enter: ", end="", flush=True)
        token = clean_hf_token(sys.stdin.readline())

    if not token:
        log("ERROR: No Hugging Face token provided. Create a Write token at https://huggingface.co/settings/tokens")
        sys.exit(1)

    try:
        api = HfApi(token=token)
        who = api.whoami()
        user = who["name"]
        log(f"[OK] Authenticated as Hugging Face user: {user}")
    except Exception as exc:
        log(f"ERROR authenticating token: {type(exc).__name__}: {exc}")
        log("Make sure you selected 'Write' permission at https://huggingface.co/settings/tokens and verified your HF email.")
        sys.exit(1)

    repo_id = f"{user}/{args.space}"
    try:
        log(f"[1/4] Creating / reusing Space: {repo_id} ({args.sdk} SDK)")
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk=args.sdk, private=args.private, exist_ok=True)

        tmp = ROOT / "runs" / f"deploy-{uuid4().hex}"
        try:
            log("[2/4] Preparing clean upload folder...")
            stage = build_staging_dir(tmp, args.sdk)
            log("[3/4] Uploading project files to Hugging Face Spaces...")
            api.upload_folder(
                repo_id=repo_id,
                repo_type="space",
                folder_path=str(stage),
                commit_message="Deploy Cambodia Edge-Nav (mobile memory safeguards + instant split camera-map)",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        gkey = "" if args.skip_secret or args.sdk == "static" else read_local_env_key("GOOGLE_MAPS_API_KEY")
        if gkey:
            log("[4/4] Copying GOOGLE_MAPS_API_KEY from .env into Space Secrets...")
            api.add_space_secret(repo_id=repo_id, key="GOOGLE_MAPS_API_KEY", value=gkey)
        else:
            log("[4/4] Using free OpenStreetMap + Safe A* Graph Router (no Google API key required).")

        info = api.space_info(repo_id)
        app_url = info.host
        log("\nSUCCESS! Your project is uploaded and building on Hugging Face Cloud!")
        log(f"  Build Status Page : https://huggingface.co/spaces/{repo_id}")
        log(f"  Direct App URL    : {app_url}")
    except Exception as exc:
        log(f"ERROR during Space upload: {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
