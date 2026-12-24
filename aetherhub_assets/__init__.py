"""Bundled read-only runtime assets (compiled web UI, model manifests, recipes, worker templates) for PyPI wheels."""
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent / 'bundle'
