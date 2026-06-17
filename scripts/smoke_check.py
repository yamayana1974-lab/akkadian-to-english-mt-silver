"""Lightweight repository smoke checks for the open-source release.

This script intentionally avoids ML dependencies. It verifies that the repository
is safe to publish and that Python files are syntactically valid.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md",
    "README_CN.md",
    "LICENSE",
    ".gitignore",
    "requirements.txt",
    "data/README.md",
    "training/README.md",
    "inference/README.md",
]

FORBIDDEN_SUFFIXES = {
    ".csv",
    ".xlsx",
    ".xls",
    ".tsv",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".env",
    ".key",
    ".pyc",
}

FORBIDDEN_PATH_PARTS = {
    "__pycache__",
    "deep-past-initiative-machine-translation",
    ".ipynb_checkpoints",
}

SECRET_PATTERNS = [
    ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("OpenAI/DeepSeek-style key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("private key block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
]

MAX_TRACKED_FILE_BYTES = 2 * 1024 * 1024


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return [ROOT / line.strip() for line in result.stdout.splitlines() if line.strip()]

    ignored_dirs = {".git", ".venv", "venv", "env"}
    paths: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ignored_dirs.intersection(path.relative_to(ROOT).parts):
            continue
        paths.append(path)
    return paths


def fail(message: str) -> None:
    raise SystemExit(f"smoke check failed: {message}")


def check_required_files(files: set[Path]) -> None:
    for rel in REQUIRED_FILES:
        if ROOT / rel not in files:
            fail(f"missing required file: {rel}")


def check_release_hygiene(files: list[Path]) -> None:
    for path in files:
        rel = path.relative_to(ROOT)
        rel_text = rel.as_posix()

        if any(part in FORBIDDEN_PATH_PARTS for part in rel.parts):
            fail(f"forbidden path in tracked files: {rel_text}")

        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            fail(f"forbidden artifact type in tracked files: {rel_text}")

        if path.stat().st_size > MAX_TRACKED_FILE_BYTES:
            fail(f"tracked file is unexpectedly large: {rel_text}")


def check_python_syntax(files: list[Path]) -> None:
    for path in files:
        if path.suffix != ".py":
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            fail(f"syntax error in {path.relative_to(ROOT).as_posix()}: {exc}")


def check_secrets(files: list[Path]) -> None:
    text_suffixes = {".md", ".py", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".gitignore"}
    for path in files:
        if path.suffix.lower() not in text_suffixes and path.name != ".gitignore":
            continue
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                fail(f"possible {name} in {rel}")


def main() -> None:
    files = tracked_files()
    file_set = set(files)
    check_required_files(file_set)
    check_release_hygiene(files)
    check_python_syntax(files)
    check_secrets(files)
    print(f"Smoke check passed ({len(files)} repository files checked).")


if __name__ == "__main__":
    main()
