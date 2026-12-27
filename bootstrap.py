"""Create only the current installation's local data on first launch."""

import json
import os
from pathlib import Path
import socket
import tempfile


import aetherhub_paths

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18090
DEFAULT_PORT_FALLBACK_SPAN = 10
RECIPE_TEMPLATE_FILES = (
    ("modelscope", ("recovery_core.py", "cloud_recovery.py", "bridge.py", "periodic-image.py")),
    ("qwen-image", ("deployment-manifest.json", "workflow-api.json", "workflow-ui.json")),
)


def pick_runtime_port(
    host: str = DEFAULT_HOST,
    preferred_port: int = DEFAULT_PORT,
    *,
    fallback_span: int = DEFAULT_PORT_FALLBACK_SPAN,
) -> int:
    """Resolve an available loopback port for the current session without mutating config.json.

    Tries `preferred_port` first, then `preferred_port + 1 .. preferred_port + fallback_span - 1`,
    falling back to an ephemeral OS port only when the entire preferred range is busy.
    """
    bind_host = DEFAULT_HOST if host in {"0.0.0.0", "::", ""} else str(host or DEFAULT_HOST)
    start_port = int(preferred_port or DEFAULT_PORT)
    span = max(1, int(fallback_span or 1))
    for offset in range(span):
        candidate = start_port + offset
        if not (1 <= candidate <= 65535):
            break
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((bind_host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def sync_recipe_templates(image_dir: Path, *, code_root: Path | None = None) -> list[str]:
    """Keep packaged ModelScope/Qwen-Image template files in sync across upgrades without touching private/ state."""
    target_dir = Path(image_dir)
    updated: list[str] = []
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return updated

    for recipe, names in RECIPE_TEMPLATE_FILES:
        for name in names:
            src = aetherhub_paths.asset_path("recipes", recipe, name, code_root=code_root)
            if not src.is_file():
                continue
            dst = target_dir / name
            try:
                src_bytes = src.read_bytes()
            except OSError:
                continue
            try:
                if dst.is_file() and dst.read_bytes() == src_bytes:
                    continue
            except OSError:
                pass
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=target_dir, prefix=f".{name}.", suffix=".tmp", delete=False) as tf:
                    tf.write(src_bytes)
                    tmp_path = Path(tf.name)
                os.replace(tmp_path, dst)
                tmp_path = None
                updated.append(name)
            except OSError:
                pass
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
    return updated


def configuration(root=None):
    root = Path(root) if root is not None else aetherhub_paths.default_data_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf8"))
        cfg.setdefault("host", DEFAULT_HOST)
        cfg.setdefault("port", DEFAULT_PORT)
        cfg.setdefault("workbench_root", str(root))
        cfg.setdefault("local_runtime", {
            "ollama_url": "http://127.0.0.1:11434",
            "llama_url": "",
            "llama_server_path": "",
            "engine": "auto",
        })
        if cfg.get("image_root"):
            sync_recipe_templates(Path(cfg["image_root"]))
        return cfg

    private = root / "private"
    image = private / "modelscope-image"
    (image / "private").mkdir(parents=True, exist_ok=True)
    sync_recipe_templates(image)
    connection = {
        "local_port": 18189,
        "remote_port": 8188,
        "gateway_session": str(image / "private/gateway-session.json"),
        "token_entry": str(image / "private/private-token-entry.json"),
    }
    create_once(image / "private/connection.json", connection)
    value = {
        "host": DEFAULT_HOST,
        "port": DEFAULT_PORT,
        "portable": True,
        "image_root": str(image),
        "browser_discovery": "",
        "radeon_auth": str(private / "radeon/connection.json"),
        "kaggle_root": str(private / "kaggle"),
        "colab_root": str(private / "colab"),
        "colab_replica_root": str(private / "colab-replica"),
        "local_runtime": {
            "ollama_url": "http://127.0.0.1:11434",
            "llama_url": "",
            "llama_server_path": "",
            "engine": "auto",
        },
    }
    create_once(path, value)
    loaded = json.loads(path.read_text(encoding="utf8"))
    loaded.setdefault("workbench_root", str(root))
    return loaded


def create_once(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as temp:
        json.dump(value, temp, ensure_ascii=False, indent=2)
    try:
        try:
            if os.name == "nt":
                os.rename(temp.name, path)
            else:
                os.link(temp.name, path)
        except FileExistsError:
            pass
    finally:
        Path(temp.name).unlink(missing_ok=True)
