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
FORBIDDEN_BUNDLE_PATHS = ('private', 'logs', 'config.json', '.env')


def _is_ignored_rel(rel: Path) -> bool:
    parts = rel.parts
    if '__pycache__' in parts:
        return True
    name = rel.name
    return name.endswith(('.pyc', '.pyo'))


def _iter_tree_files(base: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not base.is_dir():
        return out
    for p in base.rglob('*'):
        if not p.is_file():
            continue
        rel = p.relative_to(base)
        if _is_ignored_rel(rel):
            continue
        out[rel.as_posix()] = p
    return out


def check_sync(
    root: Path = ROOT,
    bundle: Path = BUNDLE,
    *,
    skill_only: bool = False,
) -> tuple[bool, list[str]]:
    """Verify bundle assets match their source-of-truth files byte-for-byte without mutating disk."""
    root = Path(root)
    bundle = Path(bundle)
    issues: list[str] = []

    if not bundle.is_dir():
        return False, [f'missing bundle directory: {bundle}']

    for forbidden in FORBIDDEN_BUNDLE_PATHS:
        if (bundle / forbidden).exists():
            issues.append(f'forbidden path present in bundle: {forbidden}')

    skill_src = root / 'aetherhub_assets' / 'skill' / 'SKILL.md'
    skill_dst = bundle / 'skill' / 'SKILL.md'
    if not skill_src.is_file():
        issues.append(f'missing source skill: {skill_src}')
    elif not skill_dst.is_file():
        issues.append('missing bundled skill: skill/SKILL.md')
    elif skill_src.read_bytes() != skill_dst.read_bytes():
        issues.append('drifted asset: skill/SKILL.md')

    if skill_only:
        return len(issues) == 0, issues

    for name in ROOT_ASSET_FILES:
        src = root / name
        dst = bundle / name
        if not src.is_file():
            continue
        if not dst.is_file():
            issues.append(f'missing bundled asset: {name}')
        elif src.read_bytes() != dst.read_bytes():
            issues.append(f'drifted asset: {name}')

    for dirname in ROOT_ASSET_DIRS:
        src_dir = root / dirname
        dst_dir = bundle / dirname
        if not src_dir.is_dir():
            issues.append(f'missing source directory: {dirname}')
            continue
        src_files = _iter_tree_files(src_dir)
        dst_files = _iter_tree_files(dst_dir)
        for rel in sorted(set(src_files) - set(dst_files)):
            issues.append(f'missing bundled asset: {dirname}/{rel}')
        for rel in sorted(set(dst_files) - set(src_files)):
            issues.append(f'extra stale bundled asset: {dirname}/{rel}')
        for rel in sorted(set(src_files) & set(dst_files)):
            if src_files[rel].read_bytes() != dst_files[rel].read_bytes():
                issues.append(f'drifted asset: {dirname}/{rel}')

    return len(issues) == 0, issues


def sync(clean_only: bool = False, *, root: Path = ROOT, bundle: Path = BUNDLE, skill_only: bool = False) -> Path:
    root = Path(root)
    bundle = Path(bundle)
    if skill_only:
        skill_src = root / 'aetherhub_assets' / 'skill' / 'SKILL.md'
        if not skill_src.is_file():
            raise FileNotFoundError(f'Missing source SKILL.md at {skill_src}')
        skill_dst = bundle / 'skill' / 'SKILL.md'
        skill_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(skill_src, skill_dst)
        print(f'[sync_wheel_assets] Synced skill/SKILL.md into {skill_dst}')
        return bundle

    if bundle.exists():
        shutil.rmtree(bundle)
    if clean_only:
        print(f'[sync_wheel_assets] Cleaned {bundle}')
        return bundle

    web_index = root / 'web' / 'index.html'
    if not web_index.is_file():
        raise FileNotFoundError(f'Missing compiled frontend at {web_index}. Run frontend build first.')

    bundle.mkdir(parents=True, exist_ok=True)
    copied_files = 0
    for name in ROOT_ASSET_FILES:
        src = root / name
        if src.is_file():
            shutil.copy2(src, bundle / name)
            copied_files += 1

    for dirname in ROOT_ASSET_DIRS:
        src_dir = root / dirname
        if src_dir.is_dir():
            dst_dir = bundle / dirname
            shutil.copytree(
                src_dir,
                dst_dir,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'),
            )
            copied_files += sum(1 for p in dst_dir.rglob('*') if p.is_file())

    # Also bundle the cross-agent SKILL.md inside bundle/skill/ for uniform asset_path lookup
    skill_src = root / 'aetherhub_assets' / 'skill' / 'SKILL.md'
    if skill_src.is_file():
        skill_dst = bundle / 'skill' / 'SKILL.md'
        skill_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(skill_src, skill_dst)
        copied_files += 1

    # Safety check: never bundle secrets or local runtime state
    for forbidden in FORBIDDEN_BUNDLE_PATHS:
        if (bundle / forbidden).exists():
            raise RuntimeError(f'Refusing to bundle forbidden path: {forbidden}')

    print(f'[sync_wheel_assets] Synced {copied_files} files into {bundle}')
    return bundle


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    skill_only = '--skill-only' in args
    if '--check' in args:
        ok, issues = check_sync(skill_only=skill_only)
        if ok:
            scope = 'skill/SKILL.md' if skill_only else 'all wheel assets'
            print(f'[sync_wheel_assets] OK: {scope} match source byte-for-byte.')
            return 0
        print(f'[sync_wheel_assets] DRIFT DETECTED ({len(issues)} issue(s)):', file=sys.stderr)
        for item in issues[:50]:
            print(f'  - {item}', file=sys.stderr)
        if len(issues) > 50:
            print(f'  ... and {len(issues) - 50} more', file=sys.stderr)
        return 1
    sync(clean_only='--clean' in args, skill_only=skill_only)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
