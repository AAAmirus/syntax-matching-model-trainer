"""Cross-platform launcher for syntax-matching-model-trainer."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "src" / "trainer" / "ui" / "app.py"
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements.txt"
HASH_FILE = VENV_DIR / ".requirements.sha256"
MIN_PYTHON = (3, 10)


def check_python_version() -> None:
    """Ensure the host Python meets the minimum version requirement."""
    if sys.version_info < MIN_PYTHON:
        req = ".".join(map(str, MIN_PYTHON))
        cur = f"{sys.version_info.major}.{sys.version_info.minor}"
        sys.exit(f"[ERROR] Python {req}+ is required (found {cur}).")


def build_env() -> dict[str, str]:
    """Return environment variables with src/ added to PYTHONPATH."""
    env = os.environ.copy()
    src_dir = str(ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


def get_venv_python() -> Path:
    """Return the platform-specific Python executable inside .venv."""
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_prod_venv() -> Path:
    """Create .venv and sync requirements.txt only when needed."""
    venv_python = get_venv_python()

    if not venv_python.is_file():
        print("[1/2] Creating virtual environment (.venv)...")
        try:
            subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
        except subprocess.CalledProcessError:
            hint = " (on Debian/Ubuntu run: sudo apt install python3-venv)" if os.name != "nt" else ""
            sys.exit(f"[ERROR] Failed to create .venv{hint}")

    if REQ_FILE.is_file():
        current_hash = file_sha256(REQ_FILE)
        saved_hash = HASH_FILE.read_text(encoding="utf-8").strip() if HASH_FILE.is_file() else ""

        if current_hash != saved_hash:
            print("[2/2] Installing dependencies from requirements.txt...")
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "--quiet"],
                check=True,
            )
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", "-r", str(REQ_FILE), "--quiet"],
                check=True,
            )
            HASH_FILE.write_text(current_hash, encoding="utf-8")

    return venv_python


def run_dev(extra_args: list[str], env: dict[str, str]) -> int:
    """Launch Streamlit in development mode via Poetry."""
    poetry = shutil.which("poetry")
    if not poetry:
        sys.exit("[ERROR] Poetry not found in PATH. Install Poetry or run without --dev.")

    cmd = [poetry, "run", "streamlit", "run", str(APP_PATH), *extra_args]
    print("Launching trainer [DEV]...")
    return subprocess.call(cmd, cwd=ROOT, env=env)


def run_prod(extra_args: list[str], env: dict[str, str]) -> int:
    """Launch Streamlit in production mode using an isolated .venv."""
    venv_python = ensure_prod_venv()
    cmd = [
        str(venv_python),
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--client.toolbarMode",
        "viewer",
        "--server.fileWatcherType",
        "none",
        *extra_args,
    ]
    print("Launching trainer [PROD]...")
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main() -> int:
    check_python_version()

    parser = argparse.ArgumentParser(description="Launch syntax-matching-model-trainer UI.")
    parser.add_argument("--dev", action="store_true", help="Run via Poetry in development mode.")
    args, extra_args = parser.parse_known_args()

    env = build_env()
    try:
        return run_dev(extra_args, env) if args.dev else run_prod(extra_args, env)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())