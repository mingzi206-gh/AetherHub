"""Dual-mode path resolution: read-only bundled assets vs writable user data directory (~/.aetherhub).

- Source checkout / Windows portable ZIP: data stays beside the code (portable mode).
- PyPI / uvx / pip install (site-packages) or explicit --home / AETHERHUB_HOME:
  read-only assets come from the installed package (`aetherhub_assets/bundle`), while
  writable state (`config.json`, `private/`, `logs/`) persists cleanly under `~/.aetherhub`.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_VERSION = '0.2.3'
CODE_ROOT = Path(__file__).resolve().parent


def is_site_packages_install(code_root: Path | None = None) -> bool:
    root = Path(code_root or CODE_ROOT).resolve()
    parts = {p.lower() for p in root.parts}
    if 'site-packages' in parts or 'dist-packages' in parts:
        return True
    # Editable/source repo or portable ZIP keeps model-manifests.json right next to desktop.py
    if (root / '.git').exists() or (root / 'model-manifests.json').is_file():
        return False
    return (root / 'aetherhub_assets' / 'bundle').is_dir()


def asset_root(code_root: Path | None = None) -> Path:
    root = Path(code_root or CODE_ROOT).resolve()
    if (root / 'model-manifests.json').is_file() or (root / 'web' / 'index.html').is_file():
        return root
    bundled = root / 'aetherhub_assets' / 'bundle'
    if bundled.is_dir():
        return bundled
    return root


def asset_path(*parts: str, code_root: Path | None = None) -> Path:
    root = Path(code_root or CODE_ROOT).resolve()
    direct = root.joinpath(*parts)
    if direct.exists():
        return direct
    bundled = root / 'aetherhub_assets' / 'bundle'
    candidate = bundled.joinpath(*parts)
    if candidate.exists():
        return candidate
    return direct


def default_data_root(explicit_home: str | Path | None = None, *, code_root: Path | None = None) -> Path:
    raw = str(explicit_home or os.environ.get('AETHERHUB_HOME') or '').strip()
    if raw:
        target = Path(raw).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target
    root = Path(code_root or CODE_ROOT).resolve()
    if is_site_packages_install(root):
        target = (Path.home() / '.aetherhub').resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target
    return root


def web_dir(code_root: Path | None = None) -> Path:
    return asset_path('web', code_root=code_root)
