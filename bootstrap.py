"""Create only the current installation's local data on first launch."""

import json
import os
from pathlib import Path
import shutil
import socket
import tempfile


import aetherhub_paths


def configuration(root=None):
    root = Path(root) if root is not None else aetherhub_paths.default_data_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf8"))
        cfg.setdefault("host", "127.0.0.1")
        cfg.setdefault("port", 18090)
        cfg.setdefault("workbench_root", str(root))
        cfg.setdefault("local_runtime", {
            "ollama_url": "http://127.0.0.1:11434",
            "llama_url": "",
            "llama_server_path": "",
            "engine": "auto",
        })
        return cfg

    private = root / "private"
    image = private / "modelscope-image"
    (image / "private").mkdir(parents=True, exist_ok=True)
    for recipe, names in [
        ("modelscope", ["recovery_core.py", "cloud_recovery.py", "bridge.py", "periodic-image.py"]),
        ("qwen-image", ["deployment-manifest.json", "workflow-api.json", "workflow-ui.json"]),
    ]:
        for name in names:
            src = aetherhub_paths.asset_path("recipes", recipe, name)
            if src.is_file():
                shutil.copyfile(src, image / name)
    connection = {
        "local_port": 18189,
        "remote_port": 8188,
        "gateway_session": str(image / "private/gateway-session.json"),
        "token_entry": str(image / "private/private-token-entry.json"),
    }
    create_once(image / "private/connection.json", connection)
    port = 18090
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    value = {
        "host": "127.0.0.1",
        "port": port,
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
