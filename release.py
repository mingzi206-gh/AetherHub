"""Unified deployment orchestrator, service registry, and built-in OpenAI gateway auth."""

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from PIL import Image, ImageStat

import client_model_ids as client_ids
from compute import colab_apps
from compute import deploy_scheduler
from compute import local as local_compute
from compute import radeon_apps
from gateway import Attention, Stopped, atomic_json, session
import language_options
import model_catalog as catalog
import providers
from services.image import recovery as image_recovery
import ssh_compute

ROOT = Path(__file__).resolve().parent
IMAGE = "qwen-image-21-turbo"
IMAGE_NAME = "Qwen-Image 2.1 Turbo · ComfyUI"
IMAGE_PROVIDER = "modelscope-nvidia"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def _resolve_service_local_port(svc):
    if not isinstance(svc, dict):
        return None
    raw_port = svc.get("local_port")
    if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535:
        return raw_port
    for key in ("bridge_base", "base_url", "ui_url"):
        raw_url = str(svc.get(key) or "").strip()
        if raw_url:
            try:
                parsed = urlsplit(raw_url)
                if parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port:
                    return int(parsed.port)
            except ValueError:
                pass
    conn_file = svc.get("connection_file")
    if isinstance(conn_file, str) and conn_file:
        try:
            path = Path(conn_file)
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf8"))
                if isinstance(data, dict):
                    cp = data.get("local_port")
                    if isinstance(cp, int) and not isinstance(cp, bool) and 1 <= cp <= 65535:
                        return cp
                    bu = str(data.get("base_url") or "").strip()
                    if bu:
                        parsed = urlsplit(bu)
                        if parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port:
                            return int(parsed.port)
        except (OSError, ValueError):
            pass
    return None


def _stop_active_bridge_for_service(svc, *, service_id=None):
    try:
        from compute import bridge_manager
        mgr = bridge_manager.get_active_bridge_manager()
        if mgr is not None:
            local_port = _resolve_service_local_port(svc)
            sid = service_id or (svc.get("id") if isinstance(svc, dict) else None)
            if sid or local_port is not None:
                return bool(mgr.stop_bridge(service_id=sid, local_port=local_port))
    except Exception:
        pass
    return False


class Release:
    def __init__(self, manager):
        self.manager = manager
        self.path = manager.root / "private/deployments.json"
        self.lock = threading.RLock()
        self.data = (
            json.loads(self.path.read_text("utf8"))
            if self.path.exists()
            else {"machines": {}, "batches": {}, "services": {}}
        )
        self.data.setdefault("machines", {})
        self.data.setdefault("batches", {})
        self.data.setdefault("services", {})
        self.data.setdefault("aliases", {})
        self.data.setdefault("handover_policies", {})
        dirty = False
        if not isinstance(self.data.get("gateway_key"), str) or not self.data["gateway_key"].startswith("sk-"):
            self.data["gateway_key"] = "sk-ah-" + secrets.token_urlsafe(32)
            dirty = True
        self.config = manager.config
        self.inflight = {}
        self.last_manual_stop_at = 0.0
        self.race_coordinator = deploy_scheduler.RaceCoordinator()
        self._platforms_provider = None
        self._colab_registry = None
        self._disk_stamp = self._file_stamp()
        self._last_saved = copy.deepcopy(self.data)
        for batch in self.data["batches"].values():
            for row in batch["rows"]:
                if row["state"] in {"running", "queued"}:
                    row.update(state="interrupted", message="本机等待已中断，可继续连接已有任务。")
                    dirty = True
                elif row["state"] == "withdrawing":
                    self.finish_withdrawal(row)
                    dirty = True
        migrated = client_ids.migrate(self.data["services"], self.data["batches"], self.client_metadata)
        if dirty or migrated:
            self.save()
        manager.release = self
        manager.handlers["release_deploy"] = self.deploy
        manager.handlers["release_stop"] = self.stop_service

    def _file_stamp(self):
        try:
            st = self.path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _read_disk_data(self):
        if not self.path.exists():
            return None
        try:
            parsed = json.loads(self.path.read_text("utf8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        parsed.setdefault("machines", {})
        parsed.setdefault("batches", {})
        parsed.setdefault("services", {})
        parsed.setdefault("aliases", {})
        parsed.setdefault("handover_policies", {})
        return parsed

    def _merge_from_disk_locked(self):
        """3-way merge external disk updates into self.data without losing local edits."""
        stamp_now = self._file_stamp()
        if stamp_now is None or stamp_now == self._disk_stamp:
            return False
        remote = self._read_disk_data()
        if remote is None:
            return False
        base = self._last_saved or {"machines": {}, "batches": {}, "services": {}}
        changed = False
        for section in ("machines", "batches", "services", "aliases", "handover_policies", "gateway_settings"):
            base_map = base.get(section) or {}
            local_map = self.data.setdefault(section, {})
            remote_map = remote.get(section) or {}
            if not isinstance(remote_map, dict):
                continue
            for key, remote_val in remote_map.items():
                if key not in local_map:
                    if key not in base_map:
                        local_map[key] = copy.deepcopy(remote_val)
                        changed = True
                elif local_map[key] == base_map.get(key) and remote_val != base_map.get(key):
                    local_map[key] = copy.deepcopy(remote_val)
                    changed = True
            for key in list(local_map.keys()):
                if key not in remote_map and key in base_map and local_map[key] == base_map.get(key):
                    del local_map[key]
                    changed = True
        remote_key = remote.get("gateway_key")
        if (
            isinstance(remote_key, str)
            and remote_key.startswith("sk-")
            and self.data.get("gateway_key") == base.get("gateway_key")
            and remote_key != self.data.get("gateway_key")
        ):
            self.data["gateway_key"] = remote_key
            changed = True
        self._disk_stamp = stamp_now
        self._last_saved = copy.deepcopy(remote)
        return changed

    def sync_from_disk(self, *, notify=False):
        with self.lock:
            changed = self._merge_from_disk_locked()
        if changed and notify:
            self.manager.notify("release")
        return changed

    def services_snapshot(self):
        with self.lock:
            self._merge_from_disk_locked()
            return copy.deepcopy(self.data.get("services") or {})

    def save(self):
        with self.lock:
            self._merge_from_disk_locked()
            atomic_json(self.path, self.data)
            self._disk_stamp = self._file_stamp()
            self._last_saved = copy.deepcopy(self.data)
        self.manager.notify("release")

    def client_metadata(self):
        try:
            return {m["id"]: m for m in catalog._runtime_catalog(self.config)[0]}
        except (Attention, ValueError, OSError, KeyError, TypeError):
            return {}

    @property
    def base(self):
        return f"http://127.0.0.1:{self.config['port']}/v1"

    def snapshot(self):
        with self.lock:
            self._merge_from_disk_locked()
            batches = sorted(self.data["batches"].values(), key=lambda b: b["created"], reverse=True)
            services = [
                {
                    k: s[k]
                    for k in (
                        "id", "kind", "title", "machine", "status", "verified_at",
                        "ui_url", "bridge_base", "health_path", "entry_links", "space_id",
                        client_ids.FIELD, "context", "draining",
                        "estimated_vram_gib", "colab_accelerator", "colab_account", "colab_endpoint",
                    )
                    if k in s
                }
                for s in self.data["services"].values()
                if s.get("status") != "verifying"
            ]
            return copy.deepcopy(
                {
                    "machines": list(self.data["machines"].values()),
                    "batches": batches,
                    "services": services,
                    "portable": bool(self.config.get("portable")),
                }
            )

    @staticmethod
    def _is_unreachable(service_id, health_services):
        if not isinstance(health_services, dict):
            return False
        info = health_services.get(service_id)
        if not isinstance(info, dict):
            return False
        if info.get("ready") is False and (
            info.get("unreachable") is True or info.get("status_code") in {502, 530}
        ):
            return True
        return False

    @staticmethod
    def _service_model_id(service):
        if not isinstance(service, dict):
            return ""
        mid = service.get(client_ids.FIELD)
        if isinstance(mid, str) and mid:
            return mid
        if service.get("kind") in {"webapp", "image"}:
            for k in ("preset_id", "slug", "space_id"):
                val = service.get(k)
                if isinstance(val, str) and val:
                    return val
            if service.get("kind") == "image":
                return "qwen-image"
        return service.get("id", "")

    @staticmethod
    def _supports_vision(service):
        if not isinstance(service, dict):
            return False
        cap = service.get("capabilities")
        if isinstance(cap, dict) and isinstance(cap.get("vision"), bool):
            return cap["vision"]
        import model_capabilities
        return model_capabilities.resolve_capabilities(service).get("vision", False)

    def gateway_summary(self, health_services=None, metrics_snapshot=None):
        with self.lock:
            self._merge_from_disk_locked()
            ready = []
            visual_ready = []
            for s in self.data["services"].values():
                if s.get("status") != "ready":
                    continue
                if s.get("kind") == "language":
                    unreachable = self._is_unreachable(s["id"], health_services)
                    ready.append(
                        {
                            "id": s["id"],
                            "model": self._service_model_id(s),
                            "title": s.get("title", ""),
                            "machine": s.get("machine", ""),
                            "context": s.get("context"),
                            "healthy": not unreachable,
                        }
                    )
                elif s.get("kind") in {"webapp", "image"}:
                    unreachable = self._is_unreachable(s["id"], health_services)
                    visual_ready.append(
                        {
                            "id": s["id"],
                            "model": self._service_model_id(s),
                            "title": s.get("title", ""),
                            "machine": s.get("machine", ""),
                            "kind": s.get("kind"),
                            "healthy": not unreachable,
                        }
                    )
            aliases = dict(self.data.get("aliases") or {})
            healthy_count = sum(1 for item in ready if item["healthy"])
            summary = {
                "base_url": self.base,
                "active_count": len(ready),
                "healthy_count": healthy_count,
                "models": ready,
                "visual_count": len(visual_ready),
                "visual_models": visual_ready,
                "aliases": aliases,
                "settings": self._gateway_settings_locked(),
            }
            if metrics_snapshot is not None:
                summary["metrics"] = metrics_snapshot
            return summary

    def set_alias(self, alias, target):
        if not isinstance(alias, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", alias):
            raise Attention("别名仅支持 1-64 位字母、数字、点、下划线或连字符。")
        if isinstance(target, list):
            raw_parts = [str(item).strip() for item in target if isinstance(item, str) and item.strip()]
        elif isinstance(target, str):
            raw_parts = [part.strip() for part in target.split(",") if part.strip()]
        else:
            raw_parts = []
        dedup_parts = []
        for part in raw_parts:
            if any(ord(ch) < 32 for ch in part):
                raise Attention("别名目标包含无效控制字符。")
            if part not in dedup_parts:
                dedup_parts.append(part)
        if not dedup_parts:
            raise Attention("请指定别名绑定的目标模型或服务。")
        if len(dedup_parts) > 8:
            raise Attention("单个别名最多绑定 8 个优先级回退目标。")
        clean_target = ", ".join(dedup_parts)[:256]
        with self.lock:
            self._merge_from_disk_locked()
            aliases = self.data.setdefault("aliases", {})
            if len(aliases) >= 64 and alias not in aliases:
                raise Attention("最多支持 64 个网关别名。")
            aliases[alias] = clean_target
            self.save()
            return {"alias": alias, "target": clean_target, "aliases": dict(aliases)}

    def delete_alias(self, alias):
        if not isinstance(alias, str) or not alias:
            raise Attention("请提供要删除的别名。")
        with self.lock:
            self._merge_from_disk_locked()
            aliases = self.data.setdefault("aliases", {})
            removed = aliases.pop(alias, None) is not None
            if removed:
                self.save()
            return {"deleted": removed, "alias": alias, "aliases": dict(aliases)}

    def _gateway_settings_locked(self):
        from routes import context_guard
        return context_guard.normalize_gateway_settings(self.data.get("gateway_settings"))

    def get_gateway_settings(self):
        with self.lock:
            self._merge_from_disk_locked()
            return self._gateway_settings_locked()

    def gateway_settings_snapshot(self):
        return self.get_gateway_settings()

    def set_gateway_settings(self, patch):
        if not isinstance(patch, dict):
            raise Attention("网关配置格式无效。")
        from routes import context_guard
        with self.lock:
            self._merge_from_disk_locked()
            merged = dict(self._gateway_settings_locked())
            merged.update(patch)
            clean = context_guard.normalize_gateway_settings(merged)
            self.data["gateway_settings"] = clean
            self.save()
            return dict(clean)

    def get_handover_policies(self):
        with self.lock:
            self._merge_from_disk_locked()
            return copy.deepcopy(self.data.get("handover_policies") or {})

    def set_handover_policy(self, alias, policy):
        with self.lock:
            self._merge_from_disk_locked()
            policies = self.data.setdefault("handover_policies", {})
            if len(policies) >= 64 and alias not in policies:
                raise Attention("最多支持 64 条热备接力策略。")
            policies[alias] = copy.deepcopy(policy)
            self.save()
            return copy.deepcopy(policies)

    def delete_handover_policy(self, alias):
        if not isinstance(alias, str) or not alias:
            raise Attention("请提供要删除热备策略的别名。")
        with self.lock:
            self._merge_from_disk_locked()
            policies = self.data.setdefault("handover_policies", {})
            removed = policies.pop(alias, None) is not None
            if removed:
                self.save()
            return removed

    def mark_service_draining(self, identity, *, draining=True, since=None, max_drain_sec=180, alias=""):
        with self.lock:
            self._merge_from_disk_locked()
            svc = self.data["services"].get(identity)
            if not svc:
                return False
            svc["draining"] = bool(draining)
            if draining:
                svc["draining_since"] = round(float(since if since is not None else time.time()), 2)
                svc["max_drain_sec"] = int(max_drain_sec)
                if alias:
                    svc["drain_alias"] = alias
            else:
                svc.pop("draining_since", None)
                svc.pop("max_drain_sec", None)
                svc.pop("drain_alias", None)
                svc.pop("drain_stop_triggered", None)
            self.save()
            return True

    def _master_grant_snapshot(self):
        with self.lock:
            self._merge_from_disk_locked()
            services = [
                dict(s)
                for s in self.data["services"].values()
                if s.get("kind") == "language" and s.get("status") == "ready"
            ]
            visual_services = [
                dict(s)
                for s in self.data["services"].values()
                if s.get("kind") in {"webapp", "image"} and s.get("status") == "ready"
            ]
            return {"scope": "master", "services": services, "visual_services": visual_services}

    def update_service_endpoint(self, identity, new_base_url):
        """Hot-swap a ready service's upstream base_url (e.g. after Cloudflare quick-tunnel recovery)."""
        if not isinstance(identity, str) or not isinstance(new_base_url, str) or not new_base_url:
            return False
        with self.lock:
            self._merge_from_disk_locked()
            svc = self.data["services"].get(identity)
            if not svc or svc.get("status") != "ready":
                return False
            if svc.get("base_url") == new_base_url:
                return False
            svc["base_url"] = new_base_url
            svc["verified_at"] = stamp()
            self.save()
            return True

    def dismiss_service(self, identity, *, manual=True):
        """Force-clear a stale/unreachable ready service locally without calling remote stop."""
        if not isinstance(identity, str) or not identity:
            raise Attention("请提供有效的服务 ID。")
        with self.lock:
            self._merge_from_disk_locked()
            svc = self.data["services"].get(identity)
            if not svc:
                raise Attention("未找到该服务记录。")
            if manual:
                self.last_manual_stop_at = time.time()
            svc_copy = dict(svc)
            svc["status"] = "stopped"
            for batch in self.data["batches"].values():
                for item in batch["rows"]:
                    if item.get("service") == identity and item.get("state") in {"success", "running", "attention", "interrupted"}:
                        item.update(state="stopped", message="已清理失联本地记录（未操作远端）")
            self.save()
        _stop_active_bridge_for_service(svc_copy, service_id=identity)
        # Keep legacy managed-services.json synchronized so shutdown_all never trips on dismissed ghosts.
        try:
            import managed_services
            managed_services.mark_stopped_by_service(self.config, svc_copy)
        except Exception:
            pass
        return {"dismissed": True, "id": identity}

    def resolve_gateway_candidates(
        self,
        grant,
        requested_model,
        health_services=None,
        *,
        modality="language",
        min_context=None,
        require_vision=False,
        metrics_services=None,
    ):
        """Resolve a requested model or priority-chain alias into ordered candidate services."""
        if not isinstance(requested_model, str) or not requested_model:
            return []
        if grant["scope"] != "master":
            s = grant.get("service")
            if not isinstance(s, dict):
                return []
            if modality == "language" and s.get("kind") not in {"language", "audio", "media", "embedding", "rerank"}:
                return []
            if modality == "visual" and s.get("kind") not in {"webapp", "image"}:
                return []
            allowed = {self._service_model_id(s), s["id"]}
            for extra in (s.get("preset_id"), s.get("slug"), s.get("space_id")):
                if isinstance(extra, str) and extra:
                    allowed.add(extra)
            return [s] if requested_model in allowed else []

        services = grant.get("visual_services", []) if modality == "visual" else grant.get("services", [])
        with self.lock:
            aliases = dict(self.data.get("aliases") or {})
            gw_settings = self._gateway_settings_locked()

        def _collect_targets(raw_expr):
            targets = [t.strip() for t in str(raw_expr or "").split(",") if t.strip()]
            seen_ids = set()
            out = []
            for tier_idx, target in enumerate(targets):
                exact = [
                    s for s in services
                    if target in {
                        self._service_model_id(s),
                        s["id"],
                        s.get("preset_id") or "",
                        s.get("slug") or "",
                        s.get("space_id") or "",
                    }
                ]
                matched = exact or [
                    s for s in services
                    if (self._service_model_id(s) or "").startswith(target + "-")
                    or s.get("title") == target
                ]
                for s in matched:
                    if s["id"] not in seen_ids:
                        seen_ids.add(s["id"])
                        out.append((tier_idx, s))
            return out

        raw_target = aliases.get(requested_model, requested_model)
        tiered = _collect_targets(raw_target)

        # Optional Agent compatibility fallback: map unknown model IDs (e.g. Claude Code haiku/sonnet
        # or Codex default IDs) to user-configured fast/main model or best available ready service.
        if not tiered and modality == "language" and gw_settings.get("fallback_enabled") and services:
            from routes import context_guard
            preferred_exprs = []
            if context_guard.is_lightweight_model_name(requested_model) and gw_settings.get("fallback_fast"):
                preferred_exprs.append(aliases.get(gw_settings["fallback_fast"], gw_settings["fallback_fast"]))
            if gw_settings.get("fallback_main"):
                preferred_exprs.append(aliases.get(gw_settings["fallback_main"], gw_settings["fallback_main"]))
            for expr in preferred_exprs:
                tiered = _collect_targets(expr)
                if tiered:
                    break
            if not tiered:
                tiered = [(0, s) for s in services]

        if not tiered:
            return []

        has_vision_candidate = (
            modality == "language"
            and require_vision
            and any(self._supports_vision(s) and not self._is_unreachable(s["id"], health_services) for _, s in tiered)
        )

        def _sort_key(item):
            tier_idx, s = item
            sid = s["id"]
            unreachable_rank = 1 if self._is_unreachable(sid, health_services) else 0
            draining_rank = 1 if s.get("draining") else 0
            vision_rank = (
                (0 if self._supports_vision(s) else 1)
                if has_vision_candidate
                else 0
            )
            ctx_val = s.get("context")
            if modality == "language" and isinstance(min_context, int) and min_context > 0 and isinstance(ctx_val, int):
                context_rank = 0 if ctx_val >= min_context else 1
            else:
                context_rank = 0
            m = (metrics_services or {}).get(sid) if isinstance(metrics_services, dict) else None
            avg_tps = float(m.get("avg_tps") or 0.0) if isinstance(m, dict) else 0.0
            last_ttft = float(m.get("last_ttft_ms") or 1e9) if isinstance(m, dict) else 1e9
            return (unreachable_rank, draining_rank, vision_rank, context_rank, tier_idx, -avg_tps, last_ttft)

        tiered.sort(key=_sort_key)
        return [s for _, s in tiered]

    def gateway_credentials(self):
        with self.lock:
            summary = self.gateway_summary()
            return dict(summary, api_key=self.data["gateway_key"])

    def rotate_gateway_key(self):
        with self.lock:
            self.data["gateway_key"] = "sk-ah-" + secrets.token_urlsafe(32)
            self.save()
            return self.gateway_credentials()

    def describe_history(self, jobs):
        legacy = {job["id"]: job for job in jobs if job.get("action") == "release_deploy" and not job.get("deployment")}
        if not legacy:
            return jobs
        matches = {}
        with self.lock:
            for batch in self.data["batches"].values():
                for row in batch["rows"]:
                    job_id = row.get("job")
                    if job_id in legacy:
                        matches.setdefault(job_id, []).append(row)
            for job_id, rows in matches.items():
                if len(rows) != 1:
                    continue
                row, job = rows[0], legacy[job_id]
                if row["state"] in {"attention", "failed"} and not any(
                    stage.get("state") in {"attention", "failed"} and stage.get("message") == row.get("message")
                    for stage in job.get("stages", ())
                ):
                    continue
                job["deployment"] = {"model": row["title"], "platform": row["machine_name"]}
        return jobs

    def add_machine(self, alias):
        value = ssh_compute.inspect(alias)
        identity = "ssh-" + value.pop("machine")
        with self.lock:
            self.data["machines"][identity] = dict(value, id=identity, alias=alias)
            self.save()
        return {"id": identity, "machine": copy.deepcopy(self.data["machines"][identity])}

    def remove_machine(self, identity):
        with self.lock:
            if identity not in self.data["machines"]:
                raise Attention("未找到该 SSH 机器。")
            active = [
                s["title"]
                for s in self.data["services"].values()
                if s.get("machine") == identity and s.get("status") == "ready"
            ]
            if active:
                raise Attention("该机器上仍有运行中的服务（" + "、".join(active) + "），请先停止服务。")
            del self.data["machines"][identity]
            self.save()
        return {"removed": identity}

    def end_wait(self, task):
        with self.lock:
            batch = self.data["batches"].get(task["batch"])
            if not batch or not 0 <= task["index"] < len(batch["rows"]):
                return
            row = batch["rows"][task["index"]]
            if row["state"] == "withdrawing":
                self.finish_withdrawal(row)
                self.save()
            elif row["state"] in {"queued", "running"}:
                row.update(state="cancelled", message="已结束本机等待，可继续连接云端任务。")
                self.save()

    @staticmethod
    def finish_withdrawal(row):
        message = "已撤销这项部署。"
        if row.get("job"):
            message += "如已提交到云端，任务可能继续运行。"
        row.update(state="withdrawn", message=message)

    def withdraw(self, token, index):
        with self.manager.lock, self.lock:
            batch = self.data["batches"].get(token) if isinstance(token, str) else None
            if not batch or type(index) is not int or not 0 <= index < len(batch["rows"]):
                raise Attention("未找到这项部署。")
            row = batch["rows"][index]
            state = row["state"]
            if state == "running":
                run = self.manager.runs.get(row.get("job"))
                if run and run.value["state"] in {"running", "cancelling"}:
                    self.manager.stop(row["job"])
                    row.update(state="withdrawing", message="正在结束本机部署等待。")
                else:
                    self.finish_withdrawal(row)
            elif state in {"attention", "invalid", "queued", "cancelled", "interrupted", "failed"}:
                self.finish_withdrawal(row)
            elif state not in {"withdrawn", "withdrawing"}:
                raise Attention("这项部署已经完成，请直接停止服务。")
            self.save()
            return {"state": row["state"]}

    def dismiss(self, token, index):
        """Remove a non-active, non-ready deployment row from the console list."""
        with self.lock:
            batch = self.data["batches"].get(token) if isinstance(token, str) else None
            if not batch or type(index) is not int or not 0 <= index < len(batch["rows"]):
                raise Attention("未找到该记录。")
            row = batch["rows"][index]
            if row["state"] in {"running", "queued", "withdrawing", "success"}:
                raise Attention("运行中或已部署的服务不能直接移除。")
            batch["rows"].pop(index)
            if not batch["rows"]:
                del self.data["batches"][token]
            self.save()
            return {"dismissed": True}

    def spec(self, row):
        model, target = row.get("model"), row.get("machine")
        public = catalog.public(self.config)
        if not isinstance(target, str) or not isinstance(model, str):
            raise Attention("请先选择模型与算力节点。")
        machine = self.data["machines"].get(target)
        platform = next((p for p in public["providers"] if p["id"] == target), None)
        if not machine and not platform:
            raise Attention("未找到目标算力节点。")
        image = model == IMAGE
        is_webapp = model in radeon_apps.PRESETS or model.startswith(("space:", "hf-image:"))
        devices = []
        space_id = None
        model_task = None
        model_engine = None
        if image:
            if not machine and target != IMAGE_PROVIDER:
                raise Attention("文生图 ComfyUI 需要魔搭 NVIDIA 或自有 SSH NVIDIA 机器。")
            title, min_mib = IMAGE_NAME, 22 * 1024
            client_stem = None
            context = None
        elif is_webapp:
            wspec = radeon_apps.webapp_spec(model, existing_services=self.data["services"])
            expected_provider = wspec.get("provider", "radeon")
            if machine or target != expected_provider:
                raise Attention(f"该 WebApp 仅支持部署到「{wspec.get('platform', expected_provider)}」。")
            title, min_mib = wspec["title"], wspec["min_vram_gib"] * 1024
            space_id = wspec["space_id"]
            client_stem = None
            context = None
        elif model.startswith("ollama:"):
            if target != "local-gpu":
                raise Attention("本机 Ollama 模型仅支持部署到「本机 GPU」。")
            tag = model.removeprefix("ollama:").strip()
            if not tag or any(ord(c) < 32 for c in tag):
                raise Attention("Ollama 模型名称无效。")
            context = row.get("context", 8192)
            if isinstance(context, bool) or type(context) is not int or not (1024 <= context <= 1048576):
                raise Attention("上下文长度需为 1024 至 1048576 之间的整数。")
            title = f"{tag} · 本机 Ollama"
            min_mib = 0
            client_stem = client_ids.model_stem(tag)
        else:
            info = next((m for m in public["models"] if m["id"] == model), None)
            if not info or info.get("deployment_issue"):
                raise Attention("当前模型缺少文字推理适配。")
            context = row.get("context", info["default_context"])
            if isinstance(context, bool) or type(context) is not int or not (1024 <= context <= 1048576):
                raise Attention("上下文长度需为 1024 至 1048576 之间的整数。")
            title, min_mib = info["name"], int(info["min_vram_gib"] * 1024)
            client_stem = client_ids.model_stem(title, info)
            model_task = info.get("task")
            model_engine = info.get("engine")
            if not machine:
                catalog.validate(
                    dict(provider=target, model=model, context=context), self.config, for_deployment=True
                )
            elif model not in (catalog._runtime_catalog(self.config)[2] or catalog.validate_catalog()):
                raise Attention("SSH 机器部署需要带固定 SHA256 清单的 GGUF 模型。")
        if machine:
            devices = row.get("devices")
            actual = {g["uuid"]: g for g in machine["devices"]}
            if (
                not isinstance(devices, list)
                or not devices
                or not all(isinstance(d, str) and d in actual for d in devices)
                or len(set(devices)) != len(devices)
            ):
                raise Attention("请选择这台机器上的有效显卡。")
            if image and len(devices) != 1:
                raise Attention("ComfyUI 文生图仅支持单卡部署。")
            if sum(actual[d]["total"] for d in devices) < min_mib:
                raise Attention("所选显卡总显存不足，请更换机器或更小的量化。")
        colab_account = None
        if target in {"colab-a100", "colab-t4"} and row.get("colab_account"):
            raw_acc = str(row.get("colab_account")).strip()
            from compute import colab as _colab
            try:
                colab_account, _ = _colab.normalize_colab_account(raw_acc)
            except Attention:
                raise Attention("指定的 Colab 账号标识无效（请填写槽位名如 account1 或文件名 token.account1.json）。") from None
        colab_gpu_order = None
        if target == "colab-a100" and row.get("colab_gpu_order"):
            raw_order = row.get("colab_gpu_order")
            if not isinstance(raw_order, list) or not raw_order:
                raise Attention("指定的 Colab GPU 列表格式无效。")
            cleaned_order = []
            for item in raw_order[:8]:
                gname = str(item or "").strip().upper()
                if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,15}", gname):
                    raise Attention(f"不支持的 Colab GPU 名称：{gname or '(空)'}。")
                if gname not in cleaned_order:
                    cleaned_order.append(gname)
            if cleaned_order:
                colab_gpu_order = cleaned_order
        placement_mode = str(row.get("placement_mode") or "auto").strip().lower()
        if placement_mode not in deploy_scheduler.VALID_PLACEMENT_MODES:
            raise Attention(f"不支持的节点调度模式：{placement_mode}（可选 auto / cohost / swap / strict）。")
        replace_services = None
        if row.get("replace_services") is not None:
            raw_rep = row.get("replace_services")
            if not isinstance(raw_rep, list) or not all(isinstance(x, str) and x.strip() for x in raw_rep):
                raise Attention("replace_services 必须为非空服务 ID 列表。")
            replace_services = [x.strip() for x in raw_rep]
        target_colab_endpoint = str(row.get("target_colab_endpoint") or "").strip() or None
        return dict(
            model=model,
            title=title,
            **({"client_model_stem": client_stem} if client_stem else {}),
            **({"space_id": space_id} if space_id else {}),
            **({"task": model_task} if model_task else {}),
            **({"engine": model_engine} if model_engine else {}),
            **({"colab_account": colab_account} if colab_account else {}),
            **({"colab_gpu_order": colab_gpu_order} if colab_gpu_order else {}),
            **({"placement_mode": placement_mode} if placement_mode != "auto" else {}),
            **({"replace_services": replace_services} if replace_services else {}),
            **({"target_colab_endpoint": target_colab_endpoint} if target_colab_endpoint else {}),
            machine=target,
            machine_name=machine["alias"] if machine else platform["name"],
            context=context,
            devices=sorted(devices),
            min_mib=min_mib,
            kind="image" if image else ("webapp" if is_webapp else "language"),
        )

    def _live_platforms(self, platforms=None):
        if isinstance(platforms, dict):
            return platforms
        if callable(self._platforms_provider):
            try:
                snap = self._platforms_provider()
                if isinstance(snap, dict):
                    return snap
            except Exception:
                pass
        return {}

    def assess_placement(self, raw_row, *, platforms=None):
        """Return live per-card VRAM occupancy & co-host/swap recommendation for a candidate deployment row."""
        row_spec = self.spec(raw_row)
        target_sid = self.service_id(row_spec)
        with self.lock:
            self._merge_from_disk_locked()
            return deploy_scheduler.assess_node_placement(
                row_spec,
                services=self.data["services"],
                batches=self.data["batches"],
                machines=self.data["machines"],
                config=self.config,
                platforms=self._live_platforms(platforms),
                ignore_service_id=target_sid,
            )

    def submit_race(self, body):
        """Submit 2..6 candidate compute nodes to race concurrently for a single model deployment."""
        if not isinstance(body, dict):
            raise Attention("竞速部署请求格式无效。")
        model = body.get("model")
        if not isinstance(model, str) or not model.strip():
            raise Attention("请先选择要竞速部署的模型。")
        raw_candidates = body.get("candidates")
        if not isinstance(raw_candidates, list) or not (2 <= len(raw_candidates) <= 6):
            raise Attention("多卡并发竞速需提供 2 至 6 个候选算力节点。")
        win_on = str(body.get("win_on") or "gpu_acquired").strip().lower()
        if win_on not in deploy_scheduler.VALID_RACE_WIN_STAGES:
            raise Attention(f"不支持的竞速判定阶段：{win_on}（可选 gpu_acquired / service_ready）。")
        auto_fallback = body.get("auto_fallback", True) is not False
        default_placement = str(body.get("placement_mode") or "auto").strip().lower()
        if default_placement not in deploy_scheduler.VALID_PLACEMENT_MODES:
            raise Attention(f"不支持的节点调度模式：{default_placement}。")

        token = body.get("request_id") or secrets.token_hex(16)
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise Attention("提交编号格式无效。")

        rows_input = []
        seen_keys = set()
        for cand in raw_candidates:
            if not isinstance(cand, dict) or not isinstance(cand.get("machine"), str):
                raise Attention("候选算力节点格式无效。")
            merged = dict(cand)
            merged.setdefault("model", model)
            if "context" in body and "context" not in merged and body["context"] is not None:
                merged["context"] = body["context"]
            merged.setdefault("placement_mode", default_placement)
            dedup_key = (
                merged["machine"],
                tuple(sorted(merged.get("devices") or [])),
                str(merged.get("colab_account") or ""),
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            rows_input.append(merged)

        if len(rows_input) < 2:
            raise Attention("多卡竞速至少需要 2 个互不相同的候选算力节点。")

        digest = hashlib.sha256(
            json.dumps({"race": True, "win_on": win_on, "rows": rows_input}, sort_keys=True).encode()
        ).hexdigest()
        with self.lock:
            previous = self.data["batches"].get(token)
            if previous:
                if previous["digest"] != digest:
                    raise Attention("提交编号冲突，请刷新后重试。")
                return {"id": token, "race": previous.get("race")}
            values = []
            valid_indices = []
            for idx, raw in enumerate(rows_input):
                try:
                    row = dict(self.spec(raw), state="queued", message="等待并发竞速启动", race_role="candidate")
                    valid_indices.append(idx)
                except Attention as err:
                    row = dict(
                        title=str(raw.get("model", ""))[:120],
                        machine=str(raw.get("machine", ""))[:120],
                        machine_name=str(raw.get("machine", ""))[:120],
                        state="invalid",
                        message=str(err),
                        race_role="invalid",
                    )
                values.append(row)
            if not valid_indices:
                raise Attention("所选候选节点均不满足该模型部署条件：" + (values[0].get("message") or ""))
            race_snap = self.race_coordinator.register_race(
                token,
                win_on=win_on,
                auto_fallback=auto_fallback,
                candidate_indices=valid_indices,
            )
            self.data["batches"][token] = {
                "id": token,
                "digest": digest,
                "created": stamp(),
                "rows": values,
                "race": race_snap,
            }
            self.save()
        for idx in valid_indices:
            self.start_row(token, idx, initial=True)
        with self.lock:
            latest_race = self.race_coordinator.snapshot(token)
            if latest_race and token in self.data["batches"]:
                self.data["batches"][token]["race"] = latest_race
                self.save()
        return {"id": token, "race": latest_race or race_snap, "candidates": len(valid_indices)}

    def swap_service(self, body):
        """Unload a running model service while keeping its warm GPU alive, then load a new model on that exact card."""
        if not isinstance(body, dict):
            raise Attention("换模请求格式无效。")
        service_id = str(body.get("service_id") or "").strip()
        new_model = body.get("model")
        if not service_id or not isinstance(new_model, str) or not new_model.strip():
            raise Attention("请提供要替换的服务 ID 和新模型。")
        with self.lock:
            self._merge_from_disk_locked()
            svc = self.data["services"].get(service_id)
            if not svc or svc.get("status") != "ready":
                raise Attention("目标服务当前未处于运行状态，无法执行原地换模。")
            svc_copy = dict(svc)
            svc_row = self.find_service_row(service_id)
        row_payload = {
            "model": new_model,
            "machine": svc_copy["machine"],
            "devices": list(svc_copy.get("devices") or (svc_row or {}).get("devices") or []),
            "placement_mode": "swap",
            "replace_services": [service_id],
        }
        if body.get("context") is not None:
            row_payload["context"] = body["context"]
        if svc_copy.get("colab_account"):
            row_payload["colab_account"] = svc_copy["colab_account"]
        if svc_copy.get("colab_endpoint"):
            row_payload["target_colab_endpoint"] = svc_copy["colab_endpoint"]
        if body.get("colab_gpu_order"):
            row_payload["colab_gpu_order"] = body["colab_gpu_order"]
        return self.submit({"rows": [row_payload], **({"request_id": body["request_id"]} if body.get("request_id") else {})})

    def submit(self, body):
        token, rows = body.get("request_id"), body.get("rows")
        if not token:
            token = secrets.token_hex(16)
        if (
            not isinstance(token, str)
            or not re.fullmatch("[0-9a-f]{32}", token)
            or not isinstance(rows, list)
            or not 1 <= len(rows) <= 24
            or not all(isinstance(r, dict) for r in rows)
        ):
            raise Attention("请选择 1 至 24 项部署。")
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        with self.lock:
            previous = self.data["batches"].get(token)
            if previous:
                if previous["digest"] != digest:
                    raise Attention("提交编号冲突，请刷新后重试。")
                return {"id": token}
            values = []
            for raw in rows:
                try:
                    row = dict(self.spec(raw), state="queued", message="等待启动")
                except Attention as err:
                    row = dict(
                        title=str(raw.get("model", ""))[:120],
                        machine_name=str(raw.get("machine", ""))[:120],
                        state="invalid",
                        message=str(err),
                    )
                values.append(row)
            self.data["batches"][token] = {"id": token, "digest": digest, "created": stamp(), "rows": values}
            self.save()
        for index, row in enumerate(values):
            if row["state"] == "queued":
                self.start_row(token, index, initial=True)
        return {"id": token}

    def start_row(self, token, index, initial=False):
        with self.manager.lock, self.lock:
            batch = self.data["batches"].get(token)
            if not batch or type(index) is not int or not 0 <= index < len(batch["rows"]):
                raise Attention("未找到这项部署。")
            row = batch["rows"][index]
            if initial and row["state"] != "queued":
                return {"id": token}
            if (
                row["state"] not in {"queued", "interrupted", "attention", "stopped", "cancelled", "success", "failed", "withdrawn"}
                or "model" not in row
            ):
                raise Attention("当前状态无法重新提交。")
            try:
                assessment = deploy_scheduler.assess_node_placement(
                    row,
                    services=self.data["services"],
                    batches=self.data["batches"],
                    machines=self.data["machines"],
                    config=self.config,
                    platforms=self._live_platforms(),
                    ignore_service_id=self.service_id(row),
                )
                placement_plan = deploy_scheduler.resolve_placement_action(
                    row.get("placement_mode", "auto"),
                    assessment,
                    replace_services=row.get("replace_services"),
                )
                row["placement_plan"] = placement_plan
                job = self.manager.start(
                    "release_deploy",
                    {
                        "batch": token,
                        "index": index,
                        "devices": row["devices"],
                        "placement_plan": placement_plan,
                        "deployment": {"model": row["title"], "platform": row["machine_name"]},
                    },
                    target=row["machine"],
                )
                start_msg = (
                    "同卡共存模式：正在复用热卡连接节点"
                    if placement_plan.get("action") == "cohost"
                    else (
                        "原地换模模式：正在卸载旧模型并保留热卡"
                        if placement_plan.get("action") == "swap"
                        else "正在连接算力节点"
                    )
                )
                row.update(state="running", job=job["id"], message=start_msg)
            except Attention as err:
                row.pop("job", None)
                row.update(state="attention", message=str(err))
                if self.race_coordinator.is_racing_batch(token):
                    term = self.race_coordinator.report_candidate_terminal(token, index, failed=True, cancelled=False)
                    if term.get("race"):
                        batch["race"] = term["race"]
            self.save()
        return {"id": token}

    @staticmethod
    def service_id(row):
        return (
            "wb-"
            + hashlib.sha256(
                json.dumps([row["machine"], row["devices"], row["model"], row["context"]]).encode()
            ).hexdigest()[:20]
        )

    def _stop_conflicting_radeon_services(self, config, target_identity, emit, cancel):
        """Enforce single-GPU mutual exclusion on Radeon 48GB before starting a different service."""
        with self.lock:
            self._merge_from_disk_locked()
            conflicts = [
                (sid, dict(svc), self.find_service_row(sid))
                for sid, svc in self.data["services"].items()
                if sid != target_identity and svc.get("machine") == "radeon" and svc.get("status") == "ready"
            ]
        stopped_ids = []
        for sid, svc, svc_row in conflicts:
            emit(f"Radeon 48GB 为单卡容器，检测到冲突服务「{svc.get('title', sid)}」，自动停旧释放显存（保留权重）…")
            if svc.get("kind") == "webapp":
                radeon_apps.stop_radeon_webapp(config, svc, emit, cancel)
            elif svc_row is not None:
                import managed_services
                import service_lifecycle

                record = managed_services.language_record(
                    config,
                    dict(provider="radeon", model=svc_row["model"], context=svc_row["context"]),
                )
                service_lifecycle.stop_model(config, record, emit, cancel)
                service_lifecycle.stop_bridges(config, record)
                managed_services.set_state(config, record, "stopped")
            _stop_active_bridge_for_service(svc, service_id=sid)
            with self.lock:
                if sid in self.data["services"]:
                    self.data["services"][sid]["status"] = "stopped"
                for batch in self.data["batches"].values():
                    for item in batch["rows"]:
                        if item.get("service") == sid:
                            item.update(state="stopped", message="已被同卡新服务自动释放（权重保留）")
                self.save()
            stopped_ids.append(sid)
        return stopped_ids

    def _unload_services_keep_warm(self, config, service_ids, emit, cancel):
        """Unload specific model service(s) while strictly preserving their warm cloud GPU runtime."""
        stopped_ids = []
        for sid in list(service_ids or []):
            if cancel.is_set():
                raise Stopped("已取消原地换模。")
            with self.lock:
                self._merge_from_disk_locked()
                svc = self.data["services"].get(sid)
                if not svc or svc.get("status") != "ready":
                    continue
                svc_title = str(svc.get("title") or sid)
            emit(f"原地换模：正在卸载旧模型「{svc_title}」释放显存（保留热卡不销毁）…")
            stop_cfg = dict(config)
            stop_cfg["_keep_runtime"] = True
            stop_cfg["release_task"] = {"service": sid, "auto_drain": True, "keep_runtime": True}
            self.stop_service(stop_cfg, emit, cancel)
            with self.lock:
                for batch in self.data["batches"].values():
                    for item in batch["rows"]:
                        if item.get("service") == sid:
                            item.update(state="stopped", message="已原地卸载释放显存（保留热卡供新模型加载）")
                self.save()
            stopped_ids.append(sid)
        return stopped_ids

    def _cancel_race_losers(self, token, cancel_indices, winner_label):
        """Immediately signal cancellation to slower sibling candidates in a racing batch."""
        if not cancel_indices:
            return
        with self.manager.lock, self.lock:
            batch = self.data["batches"].get(token)
            if not batch:
                return
            for li in cancel_indices:
                if not (0 <= li < len(batch["rows"])):
                    continue
                lrow = batch["rows"][li]
                jid = lrow.get("job")
                if jid and jid in self.manager.runs:
                    run = self.manager.runs[jid]
                    if run.value.get("state") in {"running", "cancelling"}:
                        run.cancel.set()
                        run.value["state"] = "cancelling"
                        run.value["logs"].append(f"[race] 竞速已由「{winner_label}」胜出，自动取消本路申请。")
                        self.manager.save(run.value)
                if lrow.get("state") in {"queued", "running"}:
                    lrow.update(
                        state="cancelled",
                        race_role="loser",
                        message=f"竞速已由「{winner_label}」抢先胜出，已自动取消本路申请",
                    )
            snap = self.race_coordinator.snapshot(token)
            if snap:
                batch["race"] = snap
            self.save()

    def _rollback_late_loser_runtime(self, token, index, meta):
        """Release a newly allocated late-arriving cloud GPU from a losing race candidate (never touches reused GPUs)."""
        if not isinstance(meta, dict):
            return
        if meta.get("reused"):
            return
        provider = str(meta.get("provider") or "")
        endpoint = str(meta.get("endpoint") or "").strip()
        account = str(meta.get("account") or "").strip()
        if provider not in {"colab-a100", "colab-t4"} or not endpoint:
            return

        def _worker():
            detail = f"rollback {provider} {account}:{endpoint}"
            try:
                reg = self._colab_registry
                if reg is not None and hasattr(reg, "unassign_runtime"):
                    reg.unassign_runtime(account or None, endpoint)
                    detail = f"已自动释放晚到竞速落败 Colab GPU ({endpoint})"
                else:
                    detail = f"记录晚到竞速落败 Colab GPU ({endpoint})，无 registry 句柄"
            except Exception as exc:
                detail = f"晚到 Colab GPU ({endpoint}) 自动释放异常：{type(exc).__name__}"
            snap = self.race_coordinator.record_late_rollback(token, index, detail)
            if snap:
                with self.lock:
                    if token in self.data["batches"]:
                        self.data["batches"][token]["race"] = snap
                        self.save()

        threading.Thread(target=_worker, name=f"race-rollback-{token[:8]}-{index}", daemon=True).start()

    def deploy(self, config, emit, cancel):
        token, index = config["release_task"]["batch"], config["release_task"]["index"]
        with self.lock:
            batch_obj = self.data["batches"][token]
            row = batch_obj["rows"][index]
            machine = self.data["machines"].get(row["machine"])
            identity = self.service_id(row)
            placement_plan = dict(config["release_task"].get("placement_plan") or row.get("placement_plan") or {})
        in_race = self.race_coordinator.is_racing_batch(token)
        race_gpu_claimed = {"done": False}

        def update(message):
            emit(message)
            with self.lock:
                if row["state"] == "running":
                    row.update(message=getattr(message, "message", str(message)))
                    self.save()

        def on_gpu_acquired(meta=None):
            if not in_race or race_gpu_claimed["done"]:
                return
            race_gpu_claimed["done"] = True
            claim = self.race_coordinator.claim_gpu_acquired(token, index, machine=row["machine"])
            if claim.get("race"):
                with self.lock:
                    if token in self.data["batches"]:
                        self.data["batches"][token]["race"] = claim["race"]
                        if claim.get("won"):
                            row["race_role"] = "winner"
                        self.save()
            if claim.get("won"):
                update(f"竞速胜出！「{row['machine_name']}」率先拿到算力，已取消其余候选节点。")
                self._cancel_race_losers(token, claim.get("cancel_indices") or [], row["machine_name"])
            elif claim.get("should_rollback"):
                self._rollback_late_loser_runtime(token, index, meta)
                winner_m = claim.get("winner_machine") or "其他节点"
                raise Stopped(f"竞速已由「{winner_m}」抢先拿到算力，已自动停止本路申请。")

        try:
            if placement_plan.get("action") == "swap" and placement_plan.get("stop_service_ids"):
                if row["machine"] == "radeon" and not row.get("replace_services"):
                    self._stop_conflicting_radeon_services(config, identity, update, cancel)
                else:
                    self._unload_services_keep_warm(config, placement_plan["stop_service_ids"], update, cancel)
            elif row["machine"] == "radeon" and placement_plan.get("action") != "cohost":
                self._stop_conflicting_radeon_services(config, identity, update, cancel)

            if placement_plan.get("allow_cohost"):
                config["_allow_cohost"] = True
            if placement_plan.get("target_colab_endpoint"):
                config["_target_colab_endpoint"] = placement_plan["target_colab_endpoint"]
            elif row.get("target_colab_endpoint"):
                config["_target_colab_endpoint"] = row["target_colab_endpoint"]
            if placement_plan.get("target_colab_account") and not row.get("colab_account"):
                config["_force_colab_account"] = placement_plan["target_colab_account"]

            if row["machine"] == "local-gpu":
                on_gpu_acquired({"provider": "local-gpu", "reused": True})
                endpoint = local_compute.deploy_local(config, identity, row, update, cancel, catalog_module=catalog)
            elif machine:
                on_gpu_acquired({"provider": row["machine"], "reused": True})
                endpoint = self.ssh_service(machine, identity, row, update, cancel)
            elif row["kind"] == "image":
                self.wait_modelscope(config, update, cancel)
                on_gpu_acquired({"provider": IMAGE_PROVIDER, "reused": True})
                result = providers.recover_image(config, update, cancel)
                if not result.get("connected") or not result.get("image"):
                    raise Attention("ComfyUI 工作流验证尚未通过。")
                endpoint = {"ui_url": "http://127.0.0.1:18189", "preverified": True}
            elif row["kind"] == "webapp":
                if row["machine"] == "colab-a100":
                    wspec = radeon_apps.webapp_spec(row["model"], existing_services=self.data["services"])
                    endpoint = colab_apps.deploy_colab_webapp(config, identity, row, wspec, update, cancel)
                else:
                    self.wait_radeon(config, update, cancel)
                    on_gpu_acquired({"provider": "radeon", "reused": True})
                    endpoint = radeon_apps.deploy_radeon_webapp(
                        config,
                        identity,
                        row,
                        update,
                        cancel,
                        existing_services=self.data["services"],
                    )
            else:
                selection = dict(provider=row["machine"], model=row["model"], context=row["context"])
                config["language_selection"] = selection
                if row.get("colab_account"):
                    config["_force_colab_account"] = row["colab_account"]
                if row.get("colab_gpu_order"):
                    config["_force_colab_gpu_order"] = list(row["colab_gpu_order"])
                if in_race:
                    config["_on_gpu_acquired"] = on_gpu_acquired
                if row["machine"].startswith("modelscope-"):
                    self.wait_modelscope(config, update, cancel, selection["provider"])
                    on_gpu_acquired({"provider": selection["provider"], "reused": True})
                elif row["machine"] == "radeon":
                    self.wait_radeon(config, update, cancel)
                    on_gpu_acquired({"provider": "radeon", "reused": True})
                language_options.prepare(config, update, cancel)
                check_res = language_options.check_candidate(config, update, cancel, chat=False)
                conn = language_options.connection(config, selection, cancel)
                conn_file = language_options.connection_path(config, selection)
                endpoint = {k: conn.get(k, "") for k in ("base_url", "model", "api_key")}
                for meta_k in (
                    "colab_endpoint",
                    "colab_account",
                    "colab_accelerator",
                    "remote_root",
                    "remote_port",
                    "local_port",
                    "remote_script",
                    "slug",
                    "instance_id",
                    "engine",
                    "task",
                    "deployment_id",
                ):
                    if conn.get(meta_k):
                        endpoint[meta_k] = conn[meta_k]
                if row["machine"] == "radeon":
                    if not endpoint.get("local_port") and endpoint.get("base_url"):
                        try:
                            parsed_port = urlsplit(str(endpoint["base_url"])).port
                            if parsed_port:
                                endpoint["local_port"] = int(parsed_port)
                        except ValueError:
                            pass
                    if not endpoint.get("remote_script") and endpoint.get("remote_root"):
                        endpoint["remote_script"] = str(endpoint["remote_root"]).rstrip("/") + "/terminal-relay.py"
                    if not endpoint.get("slug") and endpoint.get("remote_root"):
                        endpoint["slug"] = str(endpoint["remote_root"]).rstrip("/").split("/")[-1]
                    if not endpoint.get("instance_id"):
                        auth_path = Path(
                            config.get("radeon_auth")
                            or (Path(config.get("workbench_root", ROOT)) / "private/radeon/connection.json")
                        )
                        try:
                            if auth_path.is_file():
                                auth_meta = json.loads(auth_path.read_text(encoding="utf8"))
                                if isinstance(auth_meta, dict) and auth_meta.get("instance_id"):
                                    endpoint["instance_id"] = str(auth_meta["instance_id"])
                        except (OSError, ValueError):
                            pass
                if conn.get("runtime_id"):
                    endpoint["colab_runtime_id"] = conn["runtime_id"]
                if conn_file.is_file():
                    endpoint["connection_file"] = str(conn_file)
                endpoint["selection"] = dict(selection)
                actual_ctx = check_res.get("context") if isinstance(check_res, dict) else None
                if isinstance(actual_ctx, int) and actual_ctx >= 1024:
                    endpoint["actual_context"] = actual_ctx
            endpoint["estimated_vram_gib"] = deploy_scheduler.estimate_model_vram_gib(
                row.get("model"),
                endpoint.get("actual_context") or row.get("context"),
                config,
                fallback_min_mib=int(row.get("min_mib") or 0),
                kind=str(row.get("kind") or "language"),
            )
            if cancel.is_set():
                raise Stopped("已结束本机等待。")
            update("正在验证服务可用性")
            self.verify(identity, row, endpoint, cancel)
            if in_race:
                ready_claim = self.race_coordinator.claim_service_ready(
                    token, index, service_id=identity, machine=row["machine"]
                )
                if ready_claim.get("race"):
                    with self.lock:
                        if token in self.data["batches"]:
                            self.data["batches"][token]["race"] = ready_claim["race"]
                            row["race_role"] = "winner" if ready_claim.get("won") else "loser"
                            self.save()
                if ready_claim.get("won"):
                    self._cancel_race_losers(token, ready_claim.get("cancel_indices") or [], row["machine_name"])
                elif ready_claim.get("should_stop_self"):
                    update("竞速已由其他更快节点完成，正在自动清理本路晚到服务…")
                    try:
                        stop_cfg = dict(config)
                        stop_cfg["release_task"] = {"service": identity, "auto_drain": True}
                        self.stop_service(stop_cfg, lambda _m: None, threading.Event())
                    except Exception:
                        pass
                    with self.lock:
                        row.update(
                            state="cancelled",
                            race_role="loser",
                            message=f"竞速已由「{ready_claim.get('winner_machine') or '其他节点'}」先完成，本路晚到服务已自动停止",
                        )
                        self.save()
                    return {"service": identity, "passed": False, "race_lost": True}
            update("服务验证通过，已就绪")
            return {"service": identity, "passed": True}
        except Exception as err:
            from jobs import public_error

            fallback_idx = None
            with self.lock:
                if row["state"] == "withdrawing":
                    self.finish_withdrawal(row)
                else:
                    row.update(state="cancelled" if isinstance(err, Stopped) else "attention", message=public_error(err))
                if in_race:
                    term = self.race_coordinator.report_candidate_terminal(
                        token,
                        index,
                        failed=not isinstance(err, Stopped),
                        cancelled=isinstance(err, Stopped),
                    )
                    if term.get("race") and token in self.data["batches"]:
                        self.data["batches"][token]["race"] = term["race"]
                    fallback_idx = term.get("fallback_index")
                self.save()
            if fallback_idx is not None:
                def _promote_fallback(fb_i=fallback_idx):
                    time.sleep(0.15)
                    try:
                        self.start_row(token, fb_i, initial=False)
                    except Exception:
                        pass
                threading.Thread(target=_promote_fallback, name=f"race-fallback-{token[:8]}", daemon=True).start()
            raise

    @staticmethod
    def _find_chromium_binary():
        import os
        import shutil

        if os.name == "nt":
            for env in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
                base = os.environ.get(env, "")
                if not base:
                    continue
                for rel in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
                    cand = Path(base) / rel
                    if cand.is_file():
                        return cand
        for cmd in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(cmd)
            if found:
                return Path(found)
        return None

    @classmethod
    def _open_boot_page(cls, config, platform):
        """Bring the platform's logged-in startup page to the foreground once so the user can click Start."""
        import os
        import subprocess
        import sys
        import webbrowser

        cfg = config if isinstance(config, dict) else {}
        if cfg.get("auto_open_boot_page") is False or os.environ.get("AETHERHUB_HEADLESS") == "1":
            return False
        if "unittest" in sys.modules and not cfg.get("_allow_boot_page_in_tests"):
            return False
        if platform == "radeon":
            url = "https://developer.amd.com.cn/radeon/"
            try:
                from compute import builtin_browser
                if builtin_browser.is_available() and builtin_browser.open_platform_window(
                    "radeon", url, config=cfg, use_saved_cookies=True
                ):
                    return True
            except Exception:
                pass
            profile = Path(cfg.get("workbench_root", ROOT)) / "private/radeon-browser"
            if profile.is_dir():
                browser = cls._find_chromium_binary()
                if browser is not None:
                    try:
                        subprocess.Popen([
                            str(browser),
                            "--user-data-dir=" + str(profile),
                            "--no-first-run",
                            url,
                        ])
                        return True
                    except OSError:
                        pass
            try:
                return bool(webbrowser.open(url))
            except Exception:
                return False
        if str(platform or "").startswith("modelscope"):
            url = "https://www.modelscope.cn/my/mynotebook"
            try:
                from compute import builtin_browser
                if builtin_browser.is_available() and builtin_browser.open_platform_window(
                    "modelscope", url, config=cfg, use_saved_cookies=True
                ):
                    return True
            except Exception:
                pass
            try:
                return bool(webbrowser.open(url))
            except Exception:
                return False
        return False

    def wait_modelscope(self, config, emit, cancel, provider=IMAGE_PROVIDER):
        from modelscope_adapter import SPECS

        core = providers.load_image_core(config)
        login_required_cls = getattr(core, "LoginRequired", None)
        try:
            client = core.ModelScopeClient(config["image_root"])
            until = time.monotonic() + 600
            last_state = None
            opened_page = False
            refreshed_session = False
            while True:
                try:
                    notebooks = client.notebooks()
                except Exception as exc:
                    is_login_required = (
                        (
                            isinstance(login_required_cls, type)
                            and issubclass(login_required_cls, BaseException)
                            and isinstance(exc, login_required_cls)
                        )
                        or type(exc).__name__ == "LoginRequired"
                    )
                    if is_login_required and not refreshed_session:
                        from compute import modelscope as compute_ms
                        refreshed_session = True
                        root_dir = Path(config.get("workbench_root", ROOT))
                        if compute_ms.refresh_modelscope_session_from_token(config, root=root_dir):
                            emit("魔搭登录态已过期，已通过 AccessToken 自动续登，正在重试…")
                            client = core.ModelScopeClient(config["image_root"])
                            notebooks = client.notebooks()
                        else:
                            raise
                    else:
                        raise
                rows = [
                    r
                    for r in notebooks
                    if r.get("AcceleratorType") == SPECS[provider]["accelerator"]
                    and r.get("ResourceType") == "free"
                    and (
                        not config.get("modelscope_instances", {}).get(provider)
                        or config["modelscope_instances"][provider] == r.get("InstanceId")
                    )
                ]
                if len(rows) != 1:
                    raise Attention("请在魔搭选择唯一目标实例后重试。")
                status = rows[0].get("Status")
                if status == "Running":
                    if opened_page:
                        try:
                            from compute import builtin_browser
                            builtin_browser.close_window("modelscope")
                        except Exception:
                            pass
                    if last_state is not None:
                        emit(f"检测到{SPECS[provider]['name']}已开机就绪，正在自动续接部署…")
                    return
                if time.monotonic() >= until:
                    raise Attention("等待魔搭实例启动超时，启动后点击重试即可。")
                if status != last_state:
                    if status == "Starting":
                        emit(f"检测到{SPECS[provider]['name']}正在启动中，待就绪后本机将自动续接…")
                    else:
                        did_open = False
                        if not opened_page:
                            did_open = self._open_boot_page(config, provider)
                            opened_page = True
                        if did_open:
                            emit(f"{SPECS[provider]['name']}当前已关机，已自动弹出魔搭开机页；请点击启动并完成验证，本机每 4 秒检测并自动接管。")
                        else:
                            emit(f"{SPECS[provider]['name']}当前已关机，请点击「启动魔搭 GPU」完成平台验证开机，本机每 4 秒检测并自动接管。")
                    last_state = status
                if cancel.wait(4):
                    raise Stopped("已结束本机等待。")
        except core.UserError as err:
            raise Attention(str(err)) from None

    def _wait_radeon_via_rcc(self, config, emit, cancel, *, retry_sec=12, until=None, started_at=None):
        """Auto-queue & wait for Radeon Cloud 48GB via official RCC /api/cli/instances (cookie-free)."""
        from compute import radeon_rcc

        t0 = started_at if started_at is not None else time.monotonic()
        last_msg = None
        last_attempt = 0.0
        queue_round = 0
        consecutive_net_errors = 0

        def _emit_once(msg):
            nonlocal last_msg
            if msg != last_msg:
                emit(msg)
                last_msg = msg

        def _elapsed():
            mins = max(0, int((time.monotonic() - t0) // 60))
            return f"{mins} 分钟" if mins >= 1 else "不足 1 分钟"

        def _format_queue_suffix(qinfo):
            parts = []
            qpos = qinfo.get("queue_position")
            qsize = qinfo.get("queue_size")
            if qpos is not None and qsize is not None:
                parts.append(f"排队 #{qpos}/{qsize}")
            elif qpos is not None:
                parts.append(f"排队第 {qpos} 位")
            phase = qinfo.get("phase")
            if phase:
                parts.append(f"阶段：{phase}")
            if qinfo.get("gpu_allocated") is True:
                parts.append("已分配 GPU")
            return ("，" + "，".join(parts)) if parts else ""

        while True:
            probe = radeon_rcc.rcc_probe_account_and_instance(config)
            if not probe.get("authenticated"):
                reason = str(probe.get("reason") or "")
                if reason.startswith("network_error:") or reason.startswith("http_5"):
                    consecutive_net_errors += 1
                    if consecutive_net_errors == 1:
                        _emit_once("Radeon Cloud (RCC) 探测连接短暂波动，正在自动重连并继续等待…")
                    if consecutive_net_errors < 12:
                        if cancel.wait(5):
                            raise Stopped("已结束本机等待。")
                        continue
                    raise Attention("连续多次无法连接 Radeon Cloud 官方 RCC 接口，请检查网络后重试。")
                raise Attention("Radeon Cloud 官方 RCC 令牌已失效，请运行「官方链接授权」或 `aetherhub auth radeon` 后重试。")
            consecutive_net_errors = 0
            inst = probe.get("instance") or {}
            qinfo = probe.get("queue") or radeon_rcc.extract_rcc_queue_info(inst)
            st = str(inst.get("status") or qinfo.get("status") or "").strip().lower()
            if inst.get("ready") or st in {"running", "ready"}:
                if last_msg is not None:
                    emit("检测到 Radeon Cloud 48GB 已通过官方 RCC 通道就绪，正在自动续接部署…")
                return
            if until is not None and time.monotonic() >= until:
                raise Attention("等待 Radeon Cloud (RCC) 实例启动超时，请稍后重试或切换其他节点。")
            if st in {"starting", "creating", "pending", "initializing", "allocating", "queued"}:
                q_suffix = _format_queue_suffix(qinfo)
                _emit_once(f"Radeon Cloud (RCC) 正在分配/启动 GPU（状态：{st}{q_suffix}，已等待 {_elapsed()}），每 5 秒自动探测…")
                if cancel.wait(5):
                    raise Stopped("已结束本机等待。")
                continue
            now = time.monotonic()
            if now - last_attempt >= retry_sec:
                last_attempt = now
                queue_round += 1
                res = radeon_rcc.rcc_create_instance(config)
                rst = res.get("status")
                if rst in {"ready", "queued", "already_active"}:
                    q_suffix = _format_queue_suffix(res.get("queue") or {})
                    key_note = "（已自动注册本机 SSH 公钥）" if res.get("ssh_key_uploaded") else ""
                    _emit_once(
                        f"已通过官方 RCC API 提交 Radeon Cloud 第 {queue_round} 轮开机/排队请求{key_note}{q_suffix}，每 5 秒监测就绪状态…"
                    )
                    if cancel.wait(5):
                        raise Stopped("已结束本机等待。")
                    continue
                if rst == "auth_required":
                    raise Attention(res.get("message") or "Radeon Cloud RCC 令牌已失效，请重新授权。")
                if rst == "queue_full":
                    _emit_once(
                        f"Radeon Cloud 资源池暂满（第 {queue_round} 轮，累计 {_elapsed()}），每 {retry_sec} 秒自动重试官方 RCC 排队…"
                    )
                else:
                    code = str(res.get("code") or "").lower()
                    if "credit" in code or "insufficient" in code:
                        raise Attention("Radeon Cloud 积分不足，无法启动实例，请先补充积分或切换其他节点。")
                    _emit_once(
                        f"Radeon Cloud (RCC) 开机暂未成功（{res.get('message') or '等待重试'}），{retry_sec} 秒后继续重试…"
                    )
            if cancel.wait(min(5, retry_sec)):
                raise Stopped("已结束本机等待。")

    def wait_radeon(self, config, emit, cancel):
        from compute import radeon as radeon_mod

        cfg = config if isinstance(config, dict) else {}
        # 0 means continuous queueing until a GPU is allocated or the user cancels.
        raw_timeout = cfg.get("radeon_queue_timeout_sec", 0)
        timeout_sec = int(raw_timeout) if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 0
        retry_sec = max(5, int(cfg.get("radeon_queue_retry_sec", cfg.get("radeon_pool_poll_sec", 12)) or 12))
        started_at = time.monotonic()
        until = (started_at + timeout_sec) if timeout_sec > 0 else None
        last_phase = None
        last_msg = None
        opened_page = False
        manual_fallback = cfg.get("radeon_auto_launch") is False
        active_job_url = None
        launch_defaults = None
        last_launch_attempt = 0.0
        queue_round = 0
        retry_attempts = 0
        api_errors = 0

        def _elapsed_label():
            mins = max(0, int((time.monotonic() - started_at) // 60))
            return f"{mins} 分钟" if mins >= 1 else "不足 1 分钟"

        def _emit_once(msg):
            nonlocal last_msg
            if msg != last_msg:
                emit(msg)
                last_msg = msg

        def _open_manual(reason_msg=None):
            nonlocal opened_page, manual_fallback
            manual_fallback = True
            did_open = False
            if not opened_page:
                did_open = self._open_boot_page(config, "radeon")
                opened_page = True
            if reason_msg:
                _emit_once(reason_msg)
            elif did_open:
                _emit_once("Radeon Cloud 48GB 当前未开机，已自动弹出平台开机页；请点击启动并完成验证，本机每 5 秒检测并自动接管。")
            else:
                _emit_once("Radeon Cloud 48GB 当前未开机，请点击「启动 Radeon GPU」在平台开机并完成验证，本机每 5 秒检测并自动接管。")

        while True:
            login_state, state, cookies = radeon_mod.radeon_status_with_refresh(
                config,
                allow_browser_fallback=False,
            )
            if login_state != "ready":
                from compute import radeon_rcc
                if radeon_rcc.has_rcc_credential(config):
                    return self._wait_radeon_via_rcc(config, emit, cancel, retry_sec=retry_sec, until=until, started_at=started_at)
                if login_state == "unconfigured":
                    raise Attention("尚未导入 Radeon Cloud 登录，请先前往「算力节点」完成官方链接授权或登录后再部署。")
                if login_state == "expired":
                    raise Attention("Radeon Cloud 登录已失效，请前往「算力节点」重新登录后重试。")
                # login_state == 'unknown' (transient probe network error without RCC): wait and retry
                _emit_once("连接 Radeon Cloud 探测状态短暂波动，5 秒后自动重试…")
                if cancel.wait(5):
                    raise Stopped("已结束本机等待。")
                continue
            if isinstance(state, dict) and state.get("ready"):
                if opened_page:
                    try:
                        from compute import builtin_browser
                        builtin_browser.close_window("radeon")
                    except Exception:
                        pass
                if last_phase is not None or last_msg is not None:
                    emit("检测到 Radeon Cloud 48GB 已开机就绪，正在自动续接部署…")
                return
            if until is not None and time.monotonic() >= until:
                raise Attention("等待 Radeon Cloud 实例启动超时，请稍后重试或切换其他节点。")

            # Adopt an already-active official launch job reported by /api/notebook/status.
            if not active_job_url and isinstance(state, dict):
                existing_status_url = str(state.get("status_url") or "").strip()
                existing_job_id = str(state.get("launch_job_id") or "").strip()
                if existing_status_url:
                    active_job_url = existing_status_url
                elif existing_job_id:
                    active_job_url = f"/radeon/api/launch-jobs/{existing_job_id}"

            raw_status = str((state or {}).get("status") or "").lower()
            raw_phase = str((state or {}).get("phase") or "").lower()
            phase = (
                "starting"
                if raw_status in {"starting", "creating", "pending", "initializing", "allocating", "queued"}
                or raw_phase == "waiting_for_gpu"
                else "stopped"
            )

            # 1) Track an already-submitted official launch job (waiting_for_gpu / allocating / expired).
            if active_job_url and cookies:
                job_data = radeon_mod.poll_radeon_launch_job(cookies, active_job_url)
                if isinstance(job_data, dict):
                    jstatus = str(job_data.get("status") or "").lower()
                    jphase = str(job_data.get("phase") or "").lower()
                    gpu_allocated = bool(job_data.get("gpu_allocated"))
                    qpos = job_data.get("queue_position")
                    qsize = job_data.get("queue_size")
                    err_code = str(job_data.get("error_code") or "").lower()
                    if jstatus == "failed":
                        active_job_url = None
                        if err_code == "insufficient_credits":
                            raise Attention("Radeon Cloud 积分不足，无法启动实例，请先补充积分或切换其他节点。")
                        if err_code in radeon_mod.RADEON_MANUAL_VERIFICATION_CODES:
                            _open_manual("Radeon Cloud 要求人工验证，已打开内置控制台，请完成验证后自动续接。")
                            last_phase = "stopped"
                            if cancel.wait(5):
                                raise Stopped("已结束本机等待。")
                            continue
                        if err_code in radeon_mod.RADEON_RETRYABLE_LAUNCH_CODES or not err_code:
                            round_txt = f"第 {queue_round} 轮" if queue_round > 0 else "本轮"
                            _emit_once(
                                f"Radeon {round_txt}排队未分到 GPU（{err_code or '已过期'}，累计 {_elapsed_label()}），3 秒后自动发起下一轮继续排队…"
                            )
                            last_phase = "requeue"
                            last_launch_attempt = 0.0
                            if cancel.wait(3):
                                raise Stopped("已结束本机等待。")
                            continue
                        api_errors += 1
                        if api_errors >= 2:
                            _open_manual()
                            last_phase = "stopped"
                        if cancel.wait(5):
                            raise Stopped("已结束本机等待。")
                        continue
                    if jstatus == "not_found":
                        active_job_url = None
                        last_launch_attempt = 0.0
                        if cancel.wait(2):
                            raise Stopped("已结束本机等待。")
                        continue
                    round_prefix = f"第 {queue_round} 轮 · " if queue_round > 0 else ""
                    if gpu_allocated:
                        _emit_once("已排到 Radeon 48GB GPU！正在启动容器与 Jupyter 环境，就绪后自动续接部署…")
                    elif isinstance(qpos, int) and qpos >= 1:
                        total_txt = f" / {qsize}" if isinstance(qsize, int) and qsize >= qpos else ""
                        _emit_once(
                            f"Radeon 官方排队中（{round_prefix}第 {qpos}{total_txt} 位 · 已等 {_elapsed_label()}），排到 GPU 后将自动开机并部署，随时可取消。"
                        )
                    elif jphase == "waiting_for_gpu":
                        _emit_once(
                            f"Radeon 官方排队中（{round_prefix}等待空闲 GPU · 已等 {_elapsed_label()}），排到后自动开机并续接部署，随时可取消。"
                        )
                    else:
                        _emit_once(f"Radeon Cloud 正在分配 48GB GPU 实例（{round_prefix}已等 {_elapsed_label()}），就绪后自动续接…")
                    last_phase = "starting"
                    if cancel.wait(5):
                        raise Stopped("已结束本机等待。")
                    continue

            if phase == "starting":
                qpos = (state or {}).get("queue_position")
                qsize = (state or {}).get("queue_size")
                if isinstance(qpos, int) and qpos >= 1:
                    total_txt = f" / {qsize}" if isinstance(qsize, int) and qsize >= qpos else ""
                    _emit_once(f"Radeon 官方排队中（第 {qpos}{total_txt} 位 · 已等 {_elapsed_label()}），排到 GPU 后自动续接部署…")
                    last_phase = "starting"
                elif phase != last_phase:
                    _emit_once("检测到 Radeon Cloud 48GB 正在开机初始化，待就绪后本机将自动续接…")
                    last_phase = phase
                if cancel.wait(5):
                    raise Stopped("已结束本机等待。")
                continue

            # 2) Stopped: ALWAYS submit POST /api/notebook/request to join AMD's official queue even when pool is full.
            if cookies and not manual_fallback:
                now = time.monotonic()
                wait_left = retry_sec - (now - last_launch_attempt)
                if last_launch_attempt > 0 and wait_left > 0:
                    if cancel.wait(min(wait_left, 5.0)):
                        raise Stopped("已结束本机等待。")
                    continue

                last_launch_attempt = now
                res = radeon_mod.request_radeon_notebook_launch(
                    cookies,
                    config=config,
                    defaults=launch_defaults,
                )
                if isinstance(res.get("defaults"), dict):
                    launch_defaults = res["defaults"]
                outcome = res.get("outcome")
                if outcome == "started":
                    api_errors = 0
                    retry_attempts = 0
                    queue_round += 1
                    active_job_url = res.get("status_url") or None
                    qpos = res.get("queue_position")
                    qsize = res.get("queue_size")
                    if isinstance(qpos, int) and qpos >= 1:
                        total_txt = f" / {qsize}" if isinstance(qsize, int) and qsize >= qpos else ""
                        _emit_once(
                            f"已自动加入 Radeon 官方排队（第 {queue_round} 轮 · 第 {qpos}{total_txt} 位），排到 GPU 后自动开机并部署，无需手动刷新。"
                        )
                    else:
                        _emit_once(
                            f"已自动提交 Radeon Cloud 开机/排队请求（第 {queue_round} 轮），正在等待云端分配 48GB GPU…"
                        )
                    last_phase = "starting"
                    if cancel.wait(5):
                        raise Stopped("已结束本机等待。")
                    continue
                if outcome == "already_active":
                    api_errors = 0
                    _emit_once("检测到 Radeon Cloud 实例已在排队或启动中，正在持续跟踪进度…")
                    last_phase = "starting"
                    if cancel.wait(5):
                        raise Stopped("已结束本机等待。")
                    continue
                if outcome == "pool_full":
                    api_errors = 0
                    retry_attempts += 1
                    q_extra = ""
                    if isinstance(res.get("queue_size"), int) and isinstance(res.get("queue_limit"), int):
                        q_extra = f"（队列 {res['queue_size']}/{res['queue_limit']}）"
                    _emit_once(
                        f"Radeon 资源池及排队席位暂满{q_extra}，已连续尝试 {retry_attempts} 次（累计 {_elapsed_label()}）；后台每 {retry_sec} 秒自动继续抢位排队，随时可点取消。"
                    )
                    last_phase = "queue_wait"
                    if cancel.wait(retry_sec):
                        raise Stopped("已结束本机等待。")
                    continue
                if outcome == "insufficient_credits":
                    raise Attention("Radeon Cloud 积分不足，无法启动实例，请先补充积分或切换其他节点。")
                if outcome == "manual_required":
                    _open_manual(
                        "Radeon Cloud 当前需要平台人工验证，已打开内置控制台；完成验证并启动后本机每 5 秒自动检测续接。"
                    )
                    last_phase = "stopped"
                    if cancel.wait(5):
                        raise Stopped("已结束本机等待。")
                    continue
                if outcome == "auth_expired":
                    raise Attention("Radeon Cloud 登录已失效，请前往「算力节点」重新登录后重试。")
                api_errors += 1
                if api_errors >= 2:
                    _open_manual()
                    last_phase = "stopped"
                if cancel.wait(5):
                    raise Stopped("已结束本机等待。")
                continue

            # 3) Legacy / manual verification fallback (also used when cookies are absent).
            if phase != last_phase:
                _open_manual()
                last_phase = phase
            if cancel.wait(5):
                raise Stopped("已结束本机等待。")

    def ssh_service(self, machine, identity, row, emit, cancel):
        details = ssh_compute.inspect(machine["alias"])
        if "ssh-" + details["machine"] != row["machine"]:
            raise Attention("SSH 主机标识已变化，请重新添加该机器。")
        with self.lock:
            old = self.data["services"].get(identity, {})
            port = old.get("port", 20000 + int(identity[3:10], 16) % 30000)
        spec = dict(
            kind=row["kind"],
            port=port,
            devices=row["devices"],
            context=row["context"],
            min_mib=row["min_mib"],
        )
        if row["kind"] == "language":
            models, _, manifests, _ = catalog._runtime_catalog(self.config)
            model = next(m for m in models if m["id"] == row["model"])
            spec.update(model=model["alias"], artifact=(manifests or catalog.validate_catalog())[model["id"]])
        else:
            spec["comfy"] = image_recovery.COMFY
        ssh_compute.deploy(machine["alias"], identity, spec, emit, cancel)
        local = ssh_compute.tunnel(
            machine["alias"], port, self.path.parent / "tunnels" / (identity + ".json")
        )
        base = f"http://127.0.0.1:{local}"
        return (
            dict(port=port, ui_url=base)
            if row["kind"] == "image"
            else dict(port=port, base_url=base + "/v1", model=spec["model"], api_key="")
        )

    @staticmethod
    def _resolve_verify_mode(row, endpoint, meta_info=None):
        """Determine verification probe mode from deployment row, endpoint, and catalog metadata."""
        row_kind = str((row or {}).get("kind") or "").strip().lower()
        if row_kind == "webapp":
            return "webapp"
        ep = endpoint if isinstance(endpoint, dict) else {}
        meta = meta_info if isinstance(meta_info, dict) else {}
        engine = str(ep.get("engine") or (row or {}).get("engine") or meta.get("engine") or "").strip().lower()
        task = str(ep.get("task") or (row or {}).get("task") or meta.get("task") or "").strip().lower()
        if row_kind == "image" and engine != "media" and not ep.get("base_url"):
            return "image"
        if row_kind == "embedding" or task == "embedding":
            return "embedding"
        if row_kind == "rerank" or task == "rerank":
            return "rerank"
        if row_kind == "audio" or engine == "audio" or task in {"asr", "tts", "audio"}:
            return "audio"
        if row_kind == "media" or engine == "media" or task in {"media", "video", "image"}:
            return "media"
        return "chat"

    def verify(self, identity, row, endpoint, cancel):
        meta_info = self.client_metadata().get(row.get("model"), {})
        verify_mode = self._resolve_verify_mode(row, endpoint, meta_info)
        is_api_service = verify_mode in {"chat", "embedding", "rerank", "audio", "media"}
        resolved_task = str(
            (endpoint or {}).get("task") or row.get("task") or meta_info.get("task") or ""
        ).strip().lower()
        resolved_engine = str(
            (endpoint or {}).get("engine") or row.get("engine") or meta_info.get("engine") or ""
        ).strip().lower()
        candidate = dict(
            endpoint,
            id=identity,
            kind=row["kind"],
            title=row["title"],
            machine=row["machine"],
            context=row.get("context"),
            devices=row["devices"],
            status="verifying",
        )
        if resolved_task:
            candidate["task"] = resolved_task
        if resolved_engine:
            candidate["engine"] = resolved_engine
        with self.lock:
            old = self.data["services"].get(identity)
            candidate["key"] = old["key"] if old and old.get("key") else "sk-" + secrets.token_urlsafe(32)
            reserved = set(self.data["services"]) | set(self.inflight) | {identity}
            reserved.update(
                s[client_ids.FIELD]
                for registry in (self.data["services"], self.inflight)
                for sid, s in registry.items()
                if sid != identity and client_ids.valid(s.get(client_ids.FIELD))
            )
            if is_api_service:
                alias = old.get(client_ids.FIELD) if old else None
                if not client_ids.valid(alias) or alias in reserved:
                    stem = row.get("client_model_stem")
                    if not stem:
                        stem = client_ids.model_stem(row.get("title") or meta_info.get("name") or row.get("model"), meta_info)
                    alias = client_ids.allocate(stem, identity, reserved)
                candidate[client_ids.FIELD] = alias
            else:
                preset_id = row.get("model") or ("qwen-image" if row["kind"] == "image" else "webapp")
                candidate["preset_id"] = preset_id
                alias = old.get(client_ids.FIELD) if old else None
                if not client_ids.valid(alias) or alias in reserved:
                    clean_preset = client_ids.slug(preset_id) or "visual"
                    if client_ids.valid(clean_preset) and clean_preset not in reserved:
                        alias = clean_preset
                    else:
                        alias = client_ids.allocate(clean_preset, identity, reserved)
                candidate[client_ids.FIELD] = alias
            self.inflight[identity] = candidate
        try:
            if verify_mode == "webapp":
                self.verify_webapp(endpoint, cancel)
            elif verify_mode == "image":
                self.verify_image(endpoint, cancel)
            else:
                actual_ctx = endpoint.get("actual_context")
                if isinstance(actual_ctx, int) and actual_ctx >= 1024:
                    candidate["context"] = actual_ctx
                headers = {"Authorization": "Bearer " + candidate["key"]}
                with session() as client:
                    if verify_mode == "embedding":
                        r = client.post(
                            self.base + "/embeddings",
                            headers=headers,
                            json={"model": candidate[client_ids.FIELD], "input": "connectivity check"},
                            timeout=120,
                        )
                        r.raise_for_status()
                        edata = r.json()
                        if not isinstance(edata, dict) or not (edata.get("data") or []):
                            raise Attention("向量接口未返回有效 embedding 数据，连通性校验未通过。")
                    elif verify_mode == "rerank":
                        r = client.post(
                            self.base + "/rerank",
                            headers=headers,
                            json={
                                "model": candidate[client_ids.FIELD],
                                "query": "connectivity check",
                                "documents": ["doc a", "doc b"],
                            },
                            timeout=120,
                        )
                        r.raise_for_status()
                        rdata = r.json()
                        results = rdata.get("results") if isinstance(rdata, dict) else rdata
                        if isinstance(rdata, dict) and results is None:
                            results = rdata.get("data")
                        if not isinstance(results, list) or not results:
                            raise Attention("重排接口未返回有效 rerank 结果，连通性校验未通过。")
                    elif verify_mode in {"audio", "media"}:
                        upstream_base = str(endpoint.get("base_url") or "").rstrip("/")
                        upstream_headers = (
                            {"Authorization": "Bearer " + str(endpoint["api_key"])}
                            if endpoint.get("api_key")
                            else {}
                        )
                        if upstream_base:
                            upstream_root = upstream_base[:-3] if upstream_base.endswith("/v1") else upstream_base
                            upstream_models = (
                                upstream_base + "/models"
                                if upstream_base.endswith("/v1")
                                else upstream_base + "/v1/models"
                            )
                            hr = client.get(upstream_root + "/health", headers=upstream_headers, timeout=30)
                            hr.raise_for_status()
                            mr = client.get(upstream_models, headers=upstream_headers, timeout=30)
                            mr.raise_for_status()
                            mdata = mr.json()
                            if not isinstance(mdata, dict) or not isinstance(mdata.get("data"), list) or not mdata["data"]:
                                raise Attention("音频/媒体服务 /v1/models 未返回有效模型列表，连通性校验未通过。")
                        gw_r = client.get(self.base + "/models", headers=headers, timeout=30)
                        gw_r.raise_for_status()
                        gw_ids = [
                            item.get("id")
                            for item in (gw_r.json().get("data") or [])
                            if isinstance(item, dict)
                        ]
                        if candidate[client_ids.FIELD] not in gw_ids:
                            raise Attention("本机统一网关未注册该模型，连通性校验未通过。")
                    else:
                        import model_capabilities
                        cap = model_capabilities.resolve_capabilities(
                            meta_info,
                            name_hint=f"{candidate.get('model') or ''} {row.get('model') or ''} {row.get('title') or ''}",
                        )
                        candidate["capabilities"] = cap
                        payload = {
                            "model": candidate[client_ids.FIELD],
                            "messages": [{"role": "user", "content": "17乘19是多少？只回答数字。"}],
                            "max_tokens": cap["probe_max_tokens"],
                            "temperature": 0.1,
                            "stream": False,
                        }
                        model_capabilities.apply_thinking(payload, cap, enable=False)
                        r = client.post(
                            self.base + "/chat/completions", headers=headers, json=payload, timeout=180
                        )
                        r.raise_for_status()
                        msg_obj = (r.json().get("choices") or [{}])[0].get("message") or {}
                        answer_text = str(msg_obj.get("content") or "")
                        reasoning_text = str(msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or "")
                        if not answer_text.strip() and not reasoning_text.strip():
                            raise Attention("服务接口返回空响应，连通性校验未通过。")
            if cancel.is_set():
                raise Stopped("已结束本机等待。")
        except BaseException:
            with self.lock:
                self.inflight.pop(identity, None)
            raise
        with self.lock:
            if cancel.is_set():
                self.inflight.pop(identity, None)
                raise Stopped("已结束本机等待。")
            candidate.update(
                status="ready",
                verified_at=stamp(),
                started_at=round(time.time(), 2),
                draining=False,
            )
            candidate.pop("drain_stop_triggered", None)
            self.data["services"][identity] = candidate
            row.update(state="success", service=identity, message="服务已就绪")
            self.inflight.pop(identity, None)
            self.save()

    @staticmethod
    def verify_webapp(endpoint, cancel):
        bridge_base = endpoint.get("bridge_base") or endpoint.get("ui_url")
        health_path = endpoint.get("health_path", "/")
        if not bridge_base:
            raise Attention("WebApp 缺少本地桥接访问地址。")
        for _ in range(3):
            if cancel.is_set():
                raise Stopped("已结束本机等待。")
            probe = radeon_apps.probe_webapp(bridge_base, health_path)
            if probe.get("ready"):
                return
            cancel.wait(2)
        raise Attention(f"WebApp 连通性校验未通过（{bridge_base}{health_path} 未返回正常响应）。")

    def adopt_webapp(self, model_id="radeon-pih3", *, http_client=None):
        """Adopt an already-running local bridge + Radeon WebApp into AetherHub without restarting it."""
        adopted = radeon_apps.adopt_running_webapp(self.config, model_id, http_client=http_client)
        spec = adopted["spec"]
        identity = self.service_id(
            {"machine": "radeon", "devices": [], "model": spec["id"], "context": None}
        )
        with self.lock:
            old = self.data["services"].get(identity)
            reserved = set(self.data["services"]) | set(self.inflight) | {identity}
            reserved.update(
                s[client_ids.FIELD]
                for registry in (self.data["services"], self.inflight)
                for sid, s in registry.items()
                if sid != identity and client_ids.valid(s.get(client_ids.FIELD))
            )
            clean_preset = client_ids.slug(spec["id"]) or "webapp"
            alias = old.get(client_ids.FIELD) if old else None
            if not client_ids.valid(alias) or alias in reserved:
                alias = clean_preset if (client_ids.valid(clean_preset) and clean_preset not in reserved) else client_ids.allocate(clean_preset, identity, reserved)
            entry = dict(
                adopted["endpoint"],
                id=identity,
                kind="webapp",
                preset_id=spec["id"],
                title=spec["title"],
                machine="radeon",
                context=None,
                devices=[],
                status="ready",
                key=old["key"] if old and old.get("key") else "sk-" + secrets.token_urlsafe(32),
                **{client_ids.FIELD: alias},
                verified_at=stamp(),
                started_at=round(time.time(), 2),
                draining=False,
            )
            self.data["services"][identity] = entry
            self.save()
        return {"id": identity, "service": copy.deepcopy(entry), "bridge_pid": adopted["bridge_pid"]}

    @staticmethod
    def verify_image(endpoint, cancel):
        base = endpoint["ui_url"]
        recipe = ROOT / "recipes/qwen-image"
        with session() as client:
            page = client.get(base + "/", timeout=10)
            page.raise_for_status()
            if "html" not in page.headers.get("Content-Type", ""):
                raise Attention("ComfyUI 网页未就绪。")
            workflow = (
                "Qwen_Image_21_A10.json" if endpoint.get("preverified") else "AetherHub-Qwen-Image.json"
            )
            response = client.get(base + "/userdata/workflows%2F" + workflow, timeout=12)
            response.raise_for_status()
            graph_ui = response.json()
            if not any(
                n.get("type") == "UNETLoader"
                and "qwen_image_2.1_turbo_int8_convrot.safetensors" in n.get("widgets_values", [])
                for n in graph_ui.get("nodes", [])
            ):
                raise Attention("基础工作流未加载目标模型，请检查 ComfyUI 工作流目录。")
            if endpoint.get("preverified"):
                return
            graph = json.loads((recipe / "workflow-api.json").read_text("utf8"))
            graph["488"]["inputs"]["noise_seed"] = secrets.randbelow(2**50)
            reply = client.post(base + "/prompt", json={"prompt": graph}, timeout=20)
            reply.raise_for_status()
            pid = reply.json()["prompt_id"]
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline and not cancel.is_set():
                result = client.get(base + "/history/" + pid, timeout=15)
                result.raise_for_status()
                history = result.json().get(pid, {})
                if history.get("status", {}).get("status_str") == "error":
                    raise Attention("ComfyUI 基础工作流执行失败。")
                for output in history.get("outputs", {}).values():
                    for image in output.get("images", []):
                        data = client.get(base + "/view", params=image, timeout=30)
                        data.raise_for_status()
                        with Image.open(io.BytesIO(data.content)) as pic:
                            if (
                                pic.format == "PNG"
                                and pic.size == (1024, 1024)
                                and max(ImageStat.Stat(pic.convert("RGB")).stddev) > 1
                            ):
                                return
                        raise Attention("ComfyUI 返回的图片未通过验证。")
                cancel.wait(2)
            if cancel.is_set():
                raise Stopped("已结束本机等待。")
            raise Attention("等待 ComfyUI 生成验证图超时。")

    def credentials(self, identity):
        with self.lock:
            self._merge_from_disk_locked()
            s = self.data["services"].get(identity, {}) if isinstance(identity, str) else {}
            if s.get("status") != "ready" or s.get("kind") not in {"language", "webapp", "image"}:
                raise Attention("该服务尚未就绪。")
            if not s.get("key"):
                s["key"] = "sk-" + secrets.token_urlsafe(32)
                self.save()
            return dict(
                base_url=self.base,
                model=self._service_model_id(s),
                api_key=s["key"],
                gateway_key=self.data["gateway_key"],
            )

    def get_ready_service(self, identity):
        with self.lock:
            self._merge_from_disk_locked()
            s = self.data["services"].get(identity)
            if not s or s.get("status") != "ready" or s.get("kind") != "language":
                return None
            return dict(s)

    def authorize(self, key):
        """Authorize either the Master Gateway Key (all ready language + visual models) or a single-service key."""
        if not isinstance(key, str) or not key or not key.isascii():
            return None
        with self.lock:
            self._merge_from_disk_locked()
            master = self.data.get("gateway_key")
            if isinstance(master, str) and master and master.isascii() and secrets.compare_digest(key, master):
                services = [
                    dict(s)
                    for s in self.data["services"].values()
                    if s.get("kind") in {"language", "audio", "media", "embedding", "rerank"} and s.get("status") == "ready"
                ]
                visual_services = [
                    dict(s)
                    for s in self.data["services"].values()
                    if s.get("kind") in {"webapp", "image"} and s.get("status") == "ready"
                ]
                return {"scope": "master", "services": services, "visual_services": visual_services}
            matched = {}
            for registry in (self.inflight, self.data["services"]):
                for identity, s in registry.items():
                    stored = s.get("key")
                    if (
                        s.get("id") == identity
                        and s.get("kind") in {"language", "audio", "media", "embedding", "rerank", "webapp", "image"}
                        and s.get("status") in {"ready", "verifying"}
                        and isinstance(stored, str)
                        and stored
                        and stored.isascii()
                        and secrets.compare_digest(key, stored)
                    ):
                        matched.setdefault(identity, s)
            if len(matched) == 1:
                svc = dict(next(iter(matched.values())))
                return {"scope": "single", "service": svc}
            return None

    def find_service_row(self, identity):
        for batch in self.data["batches"].values():
            for row in batch["rows"]:
                if row.get("service") == identity:
                    return row
        return None

    def stop_service(self, config, emit, cancel):
        task_meta = config.get("release_task") or {}
        identity = task_meta["service"]
        if task_meta.get("keep_runtime"):
            config = dict(config)
            config["_keep_runtime"] = True
        if not task_meta.get("auto_drain"):
            self.last_manual_stop_at = time.time()
        with self.lock:
            self._merge_from_disk_locked()
            raw_service = self.data["services"].get(identity)
            if not raw_service:
                raise Attention("未找到该服务记录。")
            service = dict(raw_service)
            machine = self.data["machines"].get(service["machine"])
            row = self.find_service_row(identity)
        if service["machine"] == "local-gpu":
            local_compute.stop_local_service(config, identity, service, emit, cancel)
        elif service.get("kind") == "webapp" and service.get("machine") == "radeon":
            radeon_apps.stop_radeon_webapp(config, service, emit, cancel)
        elif service.get("kind") == "webapp" and service.get("machine") == "colab-a100":
            colab_apps.stop_colab_webapp(config, service, emit, cancel)
        elif machine:
            ssh_compute.remote(
                machine["alias"],
                "from pathlib import Path\nimport subprocess,sys\np=Path.home()/'.local/share/aetherhub'/"
                + repr(identity)
                + "\nsubprocess.run([sys.executable,str(p/'release_worker.py'),'stop'],check=True)\nprint('true')",
            )
            ssh_compute.close_tunnel(self.path.parent / "tunnels" / (identity + ".json"))
        else:
            sel = service.get("selection")
            if row is None and not isinstance(sel, dict) and service.get("kind") != "image":
                raise Attention("缺少该服务的部署批次信息，无法定位远端停止目标。")
            import managed_services
            import service_lifecycle

            if service.get("kind") == "image" or (row and row.get("kind") == "image"):
                record = managed_services.image_record(config)
            else:
                target_sel = (
                    dict(provider=row["machine"], model=row["model"], context=row["context"])
                    if row is not None
                    else dict(sel)
                )
                record = managed_services.language_record(config, target_sel)
                if service.get("connection_file") and not Path(record.get("connection_file", "")).is_file():
                    record["connection_file"] = service["connection_file"]
            service_lifecycle.stop_model(config, record, emit, cancel)
            service_lifecycle.stop_bridges(config, record)
            managed_services.set_state(config, record, "stopped")
        _stop_active_bridge_for_service(service, service_id=identity)
        with self.lock:
            if identity in self.data["services"]:
                self.data["services"][identity]["status"] = "stopped"
            for batch in self.data["batches"].values():
                for item in batch["rows"]:
                    if item.get("service") == identity:
                        item.update(state="stopped", message="服务已停止，权重保留")
            self.save()
        return {"stopped": True}
