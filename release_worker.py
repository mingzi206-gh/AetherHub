"""Linux worker for the user's SSH-connected NVIDIA machine (Python 3.11+)."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def status(stage, **values):
    tmp = ROOT / "result.tmp"
    tmp.write_text(json.dumps(dict(stage=stage, **values)))
    tmp.replace(ROOT / "result.json")


def gpu_list():
    answer = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    result = []
    for line in answer.strip().splitlines():
        idx, uid, name, total, free = [x.strip() for x in line.split(",")]
        result.append(dict(index=int(idx), uuid=uid, name=name, total=int(total), free=int(free)))
    return result


def owned_process():
    path = ROOT / "server.pid"
    if path.exists():
        raw_pid = path.read_text().strip()
        if not raw_pid.isdigit():
            return None
        pid = int(raw_pid)
        proc = Path("/proc") / str(pid) / "cmdline"
        if proc.exists():
            args = proc.read_bytes().split(b"\0")
            if (
                str(ROOT / "runtime/bin/ollama").encode() in args
                or str(ROOT / "runtime/llama-server").encode() in args
                or str(ROOT / "source/ComfyUI/main.py").encode() in args
            ):
                return pid
    return None


def stop():
    # Do not stop a child while an installer is starting/replacing it.
    with (ROOT / "release.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pid = owned_process()
        if pid:
            os.kill(pid, signal.SIGTERM)
            for _ in range(40):
                if not owned_process():
                    break
                time.sleep(0.25)
            if owned_process():
                raise RuntimeError("模型进程仍在运行")
        status("stopped")


def ensure_image(req, client):
    port = req["port"]
    base = f"http://127.0.0.1:{port}"
    if not owned_process():
        folder = ROOT / "user/default/workflows"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "workflow-ui.json", folder / "AetherHub-Qwen-Image.json")
        status("downloading_model")
        (ROOT / "run").mkdir(exist_ok=True)
        (ROOT / "source").mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "image-download.py")], check=True)
        archive = ROOT / "run/comfy-source-upload.tar.gz"
        # ComfyUI is distributed as a pinned source archive; image-setup verifies its Git tree too.
        import hashlib
        import requests

        url, digest = req["comfy"]
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            tmp = archive.with_suffix(".part")
            status("installing_runtime")
            with requests.get(url, stream=True, timeout=(15, 120)) as response, tmp.open("wb") as out:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise RuntimeError("ComfyUI 安装包校验失败")
            tmp.replace(archive)
        subprocess.run([sys.executable, str(ROOT / "image-setup.py")], check=True)
        with (ROOT / "comfy.log").open("ab") as log:
            proc = subprocess.Popen(
                [
                    str(ROOT / "venv/bin/python"),
                    str(ROOT / "source/ComfyUI/main.py"),
                    "--listen",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--base-directory",
                    str(ROOT),
                    "--disable-auto-launch",
                    "--disable-api-nodes",
                    "--disable-all-custom-nodes",
                ],
                cwd=ROOT,
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        (ROOT / "server.pid").write_text(str(proc.pid))
    for _ in range(180):
        if not owned_process():
            raise RuntimeError("ComfyUI 进程未启动，请查看远端 comfy.log")
        try:
            if client.get(base + "/system_stats", timeout=3).json().get("devices"):
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("ComfyUI 未能就绪")


def main():
    import requests

    req = json.loads((ROOT / "request.json").read_text())
    with (ROOT / "release.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            status("checking")
            cards = [g for g in gpu_list() if g["uuid"] in req["devices"]]
            if len(cards) != len(req["devices"]):
                raise RuntimeError("选中的显卡已变化，请重新连接机器")
            if not owned_process():
                with socket.socket() as check:
                    if check.connect_ex(("127.0.0.1", req["port"])) == 0:
                        raise RuntimeError("远端服务端口已被其他程序使用")
                free = sum(g["free"] for g in cards)
                if free < req["min_mib"]:
                    raise RuntimeError("所选 GPU 当前可用显存不足")
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(req["devices"])
            if req["kind"] == "image":
                subprocess.run(
                    [sys.executable, "-c", "import torch; assert torch.cuda.is_available()"], check=True
                )
                with requests.Session() as client:
                    client.trust_env = False
                    ensure_image(req, client)
            else:
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "owned_ollama", ROOT / "modelscope-nvidia-worker.py"
                )
                worker = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(worker)
                worker.ROOT, worker.MODEL, worker.CONTEXT = ROOT, req["model"], req["context"]
                worker.ARTIFACT, worker.PORT, worker.MIN_MIB = req["artifact"], req["port"], req["min_mib"]
                worker.DEVICE_UUIDS = set(req["devices"])
                worker.main()
            status("ready")
        except (Exception, SystemExit) as exc:
            detail = str(exc)[:240] if isinstance(exc, RuntimeError) else type(exc).__name__
            if req["kind"] == "language" and (ROOT / "status.json").exists():
                detail = json.loads((ROOT / "status.json").read_text()).get("error") or detail
            status("failed", error=detail)
            raise


if __name__ == "__main__":
    if sys.argv[1:] == ["stop"]:
        stop()
    else:
        main()
