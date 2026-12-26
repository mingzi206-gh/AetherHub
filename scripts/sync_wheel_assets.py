#!/usr/bin/env python3
"""Sync compiled web UI, manifests, recipes, and worker templates into aetherhub_assets/bundle before building a PyPI wheel."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / 'aetherhub_assets' / 'bundle'

ROOT_ASSET_FILES = (
    'model-manifests.json',
    'config.example.json',
    'catalog-amd-worker.py',
    'modelscope-nvidia-worker.py',
    'radeon-amd-worker.py',
    'image-download.py',
    'image-setup.py',
)
ROOT_ASSET_DIRS = (
    'web',
    'recipes',
)


def sync(clean_only: bool = False) -> Path:
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    if clean_only:
        print(f'[sync_wheel_assets] Cleaned {BUNDLE}')
        return BUNDLE

    web_index = ROOT / 'web' / 'index.html'
    if not web_index.is_file():
        raise FileNotFoundError(f'Missing compiled frontend at {web_index}. Run frontend build first.')

    BUNDLE.mkdir(parents=True, exist_ok=True)
    copied_files = 0
    for name in ROOT_ASSET_FILES:
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, BUNDLE / name)
            copied_files += 1

    for dirname in ROOT_ASSET_DIRS:
        src_dir = ROOT / dirname
        if src_dir.is_dir():
            dst_dir = BUNDLE / dirname
            shutil.copytree(
                src_dir,
                dst_dir,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'),
            )
            copied_files += sum(1 for p in dst_dir.rglob('*') if p.is_file())

    # Also bundle the cross-agent SKILL.md inside bundle/skill/ for uniform asset_path lookup
    skill_src = ROOT / 'aetherhub_assets' / 'skill' / 'SKILL.md'
    if skill_src.is_file():
        skill_dst = BUNDLE / 'skill' / 'SKILL.md'
        skill_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(skill_src, skill_dst)
        copied_files += 1

    # Safety check: never bundle secrets or local runtime state
    for forbidden in ('private', 'logs', 'config.json', '.env'):
        if (BUNDLE / forbidden).exists():
            raise RuntimeError(f'Refusing to bundle forbidden path: {forbidden}')

    print(f'[sync_wheel_assets] Synced {copied_files} files into {BUNDLE}')
    return BUNDLE


if __name__ == '__main__':
    sync(clean_only='--clean' in sys.argv[1:])
