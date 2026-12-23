# Contributing to AetherHub

Thank you for your interest in contributing to **AetherHub**!

## Development Setup

1. Python 3.11+ and Node.js 20+ (or Bun) are required.
2. Create a virtual environment and install in editable mode:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\pip install -e ".[desktop]"
   # Linux/macOS: .venv/bin/pip install -e .
   ```
3. Build the frontend whenever you modify files under `frontend/`:
   ```bash
   cd frontend
   npm ci
   npm run build
   ```

## Mandatory Verification Before Opening a PR

Run the full verification suite from the repository root:

```bash
python -B -X utf8 verify.py
```

This checks:
- Python syntax compilation across all modules
- Frontend TypeScript (`tsc --noEmit`), Vite production build, and `web/` bundle freshness
- All unit and integration tests under `tests/`

## Guidelines

- **Never commit secrets or local state**: `private/`, `logs/`, `config.json`, `.env*`, and token files must remain untracked.
- **No synthetic secret literals in tests**: Construct dummy tokens dynamically in test code to avoid triggering secret scanners.
- **Respect platform compliance**: Never submit scripts that bypass CAPTCHAs, anti-bot checks, or platform Terms of Service.
- **Cross-platform hygiene**: Guard Windows-only APIs (`ctypes.windll`, `msvcrt`, `pywebview`) so Linux headless environments (VPS, Docker, Meta Muse containers) remain first-class citizens.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
