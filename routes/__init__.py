"""Modular route registration for AetherHub v2 HTTP control plane."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class AppContext:
    root: Path
    config: dict
    token: str
    manager: Any
    delivery: Any
    compute: Any
    probe_state: dict
    health: dict
    http_client_key: Any
    refresh_local: Callable
    broadcast: Callable
    save_config: Callable
    metrics: Any = None
    guardian: Any = None
    colab_registry: Any = None
    colab_queue: Any = None
    cloud_tasks: Any = None
    auth_concierge: Any = None
    reconciler: Any = None


def register_all_routes(app, ctx: AppContext):
    from routes import catalog, chat_history, cloud_tasks, compute, deployments, gateway_v1

    compute.register(app, ctx)
    catalog.register(app, ctx)
    deployments.register(app, ctx)
    gateway_v1.register(app, ctx)
    chat_history.register(app, ctx)
    cloud_tasks.register(app, ctx)
