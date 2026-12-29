"""OpenSSH transport for machines with a user-owned login and trusted host key."""

import base64
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import textwrap
import threading
import time
import zipfile

import psutil

from gateway import Attention, Stopped, atomic_json
from deployment_progress import worker_update

ROOT = Path(__file__).resolve().parent
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def command(alias):
    if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,150}", alias):
        raise Attention("请输入 OpenSSH 配置中的主机名，或 用户名@主机。")
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=7",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        alias,
    ]


def remote_raw(alias, code, timeout=25):
    try:
        child = subprocess.run(
            [*command(alias), "python3 -"],
            input=textwrap.dedent(code).encode("utf8"),
            capture_output=True,
            timeout=timeout,
            creationflags=FLAGS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Attention("SSH 连接超时或未安装 OpenSSH，请检查主机和网络。") from error
    if child.returncode:
        if child.returncode == 255:
            raise Attention("SSH 登录失败。请先在终端用 ssh 登录同一主机，确认主机指纹并配置密钥登录。")
        raise Attention("远端操作失败，请检查 Linux、Python 3.11+、NVIDIA 驱动及主目录写权限。")
    return child.stdout.decode("utf8", errors="replace")


def remote(alias, code, timeout=25):
    raw = remote_raw(alias, code, timeout=timeout).strip()
    if not raw:
        raise Attention("远端 SSH 命令未返回预期的 JSON 输出。")
    try:
        return json.loads(raw)
    except ValueError:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            try:
                return json.loads(lines[-1])
            except ValueError:
                pass
        raise Attention(f"远端 SSH 返回格式异常（非有效 JSON）：{raw[:180]}")


def stream_remote_file(
    alias,
    remote_path,
    local_dest,
    *,
    allowed_root=None,
    timeout=600,
    chunk_size=1024 * 1024,
):
    """Stream a remote regular file over SSH stdout directly to local_dest via atomic .part -> replace.

    Verifies remote symlink rejection and realpath containment inside allowed_root before reading.
    """
    remote_path_str = str(remote_path or "").strip()
    if not remote_path_str or "\x00" in remote_path_str:
        raise Attention("无效的远端文件路径。")
    allowed_root_str = str(allowed_root or "").strip()
    if "\x00" in allowed_root_str:
        raise Attention("无效的远端产物根目录。")

    dest_path = Path(local_dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    remote_script = (
        f"REMOTE_PATH = {repr(remote_path_str)}\n"
        f"ALLOWED_ROOT = {repr(allowed_root_str)}\n"
        f"CHUNK_SIZE = {max(4096, int(chunk_size or 1024 * 1024))}\n"
        + textwrap.dedent(
            """\
            import os, pathlib, stat, sys
            remote_p = pathlib.Path(REMOTE_PATH).expanduser()
            if remote_p.is_symlink():
                sys.stderr.write("symlink_rejected\\n")
                raise SystemExit(21)
            real_target = pathlib.Path(os.path.realpath(str(remote_p)))
            if ALLOWED_ROOT:
                root_p = pathlib.Path(ALLOWED_ROOT).expanduser()
                if root_p.is_symlink():
                    sys.stderr.write("symlink_rejected\\n")
                    raise SystemExit(21)
                real_root = pathlib.Path(os.path.realpath(str(root_p)))
                try:
                    rel = real_target.relative_to(real_root)
                except ValueError:
                    sys.stderr.write("outside_artifact_dir\\n")
                    raise SystemExit(22)
                if not rel.parts:
                    sys.stderr.write("outside_artifact_dir\\n")
                    raise SystemExit(22)
                cur = remote_p
                while True:
                    if cur.is_symlink():
                        sys.stderr.write("symlink_rejected\\n")
                        raise SystemExit(21)
                    if cur == cur.parent or os.path.realpath(str(cur)) == str(real_root):
                        break
                    cur = cur.parent
            try:
                st = os.lstat(str(real_target))
            except OSError:
                sys.stderr.write("file_not_found\\n")
                raise SystemExit(24)
            if stat.S_ISLNK(st.st_mode):
                sys.stderr.write("symlink_rejected\\n")
                raise SystemExit(21)
            if not stat.S_ISREG(st.st_mode):
                sys.stderr.write("not_regular_file\\n")
                raise SystemExit(23)
            out = sys.stdout.buffer
            with open(str(real_target), "rb") as fh:
                while True:
                    buf = fh.read(CHUNK_SIZE)
                    if not buf:
                        break
                    out.write(buf)
            out.flush()
            """
        )
    )

    try:
        proc = subprocess.Popen(
            [*command(alias), "python3 -"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=FLAGS,
        )
    except OSError as error:
        raise Attention("SSH 未安装或启动失败，请检查主机和网络。") from error

    timed_out = threading.Event()
    stderr_buf = bytearray()

    def _drain_stderr():
        assert proc.stderr is not None
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                if len(stderr_buf) < 65536:
                    stderr_buf.extend(chunk[: max(0, 65536 - len(stderr_buf))])
        except Exception:
            pass

    stall_timeout_sec = max(1.0, float(timeout or 600))
    last_progress_mono = time.monotonic()
    transfer_done = threading.Event()

    def _stall_watchdog():
        poll_step = min(1.0, max(0.05, stall_timeout_sec / 4.0))
        while not transfer_done.wait(poll_step):
            if (time.monotonic() - last_progress_mono) >= stall_timeout_sec:
                timed_out.set()
                try:
                    proc.kill()
                except OSError:
                    pass
                return

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()
    watchdog_thread = threading.Thread(target=_stall_watchdog, daemon=True)
    watchdog_thread.start()

    written = 0
    try:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(remote_script.encode("utf8"))
            proc.stdin.close()
        except OSError:
            pass
        read_size = max(4096, int(chunk_size or 1024 * 1024))
        with part_path.open("wb") as out_fh:
            while True:
                chunk = proc.stdout.read(read_size)
                if not chunk:
                    break
                last_progress_mono = time.monotonic()
                out_fh.write(chunk)
                written += len(chunk)
        rc = proc.wait(timeout=15)
        stderr_thread.join(timeout=5)
        if timed_out.is_set():
            raise Attention(f"SSH 产物拉取无进展超时（>{timeout}s）：{remote_path_str}")
        if rc != 0:
            err_text = stderr_buf.decode("utf8", errors="replace").strip()
            if rc == 255:
                raise Attention("SSH 登录失败。请先在终端用 ssh 登录同一主机，确认主机指纹并配置密钥登录。")
            if rc == 21 or "symlink_rejected" in err_text:
                raise Attention(f"拒绝拉取远端软链接产物：{remote_path_str}")
            if rc == 22 or "outside_artifact_dir" in err_text:
                raise Attention(f"拒绝拉取越出任务产物目录的远端文件：{remote_path_str}")
            if rc == 23 or "not_regular_file" in err_text:
                raise Attention(f"远端产物不是普通文件：{remote_path_str}")
            if rc == 24 or "file_not_found" in err_text:
                raise Attention(f"远端产物不存在：{remote_path_str}")
            raise Attention(f"SSH 产物拉取失败（exit {rc}）：{err_text[:180] or remote_path_str}")
        part_path.replace(dest_path)
        return written
    except BaseException:
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        transfer_done.set()
        watchdog_thread.join(timeout=1.5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def inspect(alias):
    value = remote(alias, """
        import json, platform, shutil, subprocess, sys
        from pathlib import Path
        assert sys.version_info >= (3, 11) and platform.machine() in ('x86_64','AMD64')
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free',
                                       '--format=csv,noheader,nounits'], text=True, timeout=15)
        devices = []
        for line in raw.strip().splitlines():
            index, uid, name, total, free = [field.strip() for field in line.split(',')]
            devices.append(dict(index=int(index), uuid=uid, name=name, total=int(total), free=int(free)))
        print(json.dumps(dict(devices=devices, machine=Path('/etc/machine-id').read_text().strip(),
                              disk_gib=shutil.disk_usage(Path.home()).free//2**30)))
    """)
    if not value["devices"] or not re.fullmatch("[0-9a-f]{32}", value["machine"]):
        raise Attention("这台机器未返回可识别的 NVIDIA 显卡或 Linux 主机标识。")
    return value


def deploy(alias, identity, spec, emit, cancel):
    # identity is generated locally from the machine, model and device set.
    files = {
        name: (ROOT / name).read_bytes()
        for name in [
            "release_worker.py",
            "modelscope-nvidia-worker.py",
            "runtime_download.py",
            "model_artifacts.py",
            "image-download.py",
            "image-setup.py",
        ]
    }
    recipe = ROOT / "recipes/qwen-image"
    for src, dest in [
        ("deployment-manifest.json", "workbench-image-manifest.json"),
        ("workflow-ui.json", "workflow-ui.json"),
    ]:
        files[dest] = (recipe / src).read_bytes()
    files["request.json"] = json.dumps(spec).encode()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    location = "from pathlib import Path\np=Path.home()/'.local/share/aetherhub'/" + repr(identity) + "\n"
    script = """import base64,fcntl,io,json,subprocess,sys,zipfile
p.mkdir(parents=True,exist_ok=True)
with (p/'submit.lock').open('a') as mutex:
 fcntl.flock(mutex,fcntl.LOCK_EX)
 pidfile=p/'worker.pid'
 active=pidfile.exists() and (Path('/proc')/pidfile.read_text()/'cmdline').is_file()
 if active:
  active=str(p/'release_worker.py').encode() in (Path('/proc')/pidfile.read_text()/'cmdline').read_bytes().split(b'\\0')
 if not active:
  with zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))) as z:
   for n in z.namelist():
    temp=p/(n+'.new');temp.write_bytes(z.read(n));temp.replace(p/n)
  # Use a private venv for the transport dependencies. System GPU torch stays visible.
  (p/'result.json').write_text('{"stage":"bootstrap"}')
  python=p/'worker-env/bin/python'
  with (p/'worker.log').open('ab') as log:
   child=subprocess.Popen([sys.executable,'-c',BOOT,str(p/'release_worker.py')],cwd=p,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  pidfile.write_text(str(child.pid))
print('true')"""
    boot = """from pathlib import Path
import os,subprocess,sys,json
p=Path.cwd();py=p/'worker-env/bin/python'
try:
 if not py.exists():subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(py.parent.parent)],check=True)
 if subprocess.run([str(py),'-c','import requests'],capture_output=True).returncode:subprocess.run([str(py),'-m','pip','install','requests>=2.32,<3'],check=True)
 os.execv(str(py),[str(py),sys.argv[1]])
except Exception:
 (p/'result.json').write_text(json.dumps({'stage':'failed','error':'Python 环境准备失败，请安装 python3-venv 并确认 pip 可用'}));raise"""
    remote(
        alias,
        location
        + script.replace("ARCHIVE", repr(base64.b64encode(archive.getvalue()).decode())).replace(
            "BOOT", repr(boot)
        ),
        50,
    )
    last = None
    while not cancel.is_set():
        data = remote(
            alias,
            location
            + """import json
d=json.loads((p/'result.json').read_text())
if d['stage'] not in ('ready','failed','stopped'):
 worker=p/'status.json'; image=p/'run/workbench-image-download.json'
 for f in (worker,image):
  if f.exists(): d['detail']=json.loads(f.read_text())
 pid=(p/'worker.pid').read_text();proc=Path('/proc')/pid/'cmdline'
 if not proc.is_file() or str(p/'release_worker.py').encode() not in proc.read_bytes().split(b'\\0'):
  d=json.loads((p/'result.json').read_text())
  if d.get('stage') not in ('ready','failed'):d={'stage':'failed','error':'云端进程已结束，请检查 worker.log 后重试'}
print(json.dumps(d))""",
        )
        stage = data["stage"]
        if stage == "ready":
            return
        if stage in {"failed", "stopped"}:
            raise Attention("远端部署已结束：" + str(data.get("error") or stage))
        if data != last:
            detail = data.get("detail") or {}
            if detail.get("total_bytes") and "downloaded_bytes" in detail:
                from deployment_progress import StageUpdate

                emit(
                    StageUpdate(
                        "正在下载生图权重",
                        {
                            "kind": "model",
                            "label": "生图权重",
                            "completed_bytes": detail["downloaded_bytes"],
                            "total_bytes": detail["total_bytes"],
                        },
                    )
                )
            else:
                emit(
                    worker_update(detail, "status.json")
                    if detail
                    else {
                        "bootstrap": "正在准备 Python 环境",
                        "checking": "正在核对显卡",
                        "downloading_model": "正在准备模型权重",
                        "installing_runtime": "正在安装 ComfyUI",
                    }.get(stage, "正在部署")
                )
            last = data
        cancel.wait(4)
    raise Stopped("已结束本机等待，重新提交同一部署可接回远端任务。")


def tunnel(alias, remote_port, receipt):
    if receipt.exists():
        value = json.loads(receipt.read_text(encoding="utf8"))
        try:
            proc = psutil.Process(value["pid"])
            if proc.create_time() == value["started"] and value["forward"] in proc.cmdline():
                return value["port"]
        except psutil.Error:
            pass
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dest = f"127.0.0.1:{port}:127.0.0.1:{remote_port}"
    args = command(alias)
    proc = subprocess.Popen(
        [*args[:-1], "-N", "-o", "ExitOnForwardFailure=yes", "-L", dest, alias],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=FLAGS,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                break
            with socket.socket() as sock:
                sock.settimeout(0.15)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    atomic_json(
                        receipt,
                        {
                            "pid": proc.pid,
                            "started": psutil.Process(proc.pid).create_time(),
                            "port": port,
                            "forward": dest,
                        },
                    )
                    return port
            time.sleep(0.15)
    except BaseException:
        proc.terminate()
        raise
    if proc.poll() is None:
        proc.terminate()
    raise Attention("未能建立本机 SSH 转发，请检查主机是否允许端口转发。")


def close_tunnel(receipt):
    if not receipt.exists():
        return
    value = json.loads(receipt.read_text("utf8"))
    try:
        proc = psutil.Process(value["pid"])
        if proc.create_time() == value["started"] and value["forward"] in proc.cmdline():
            proc.terminate()
    except psutil.NoSuchProcess:
        pass
    receipt.unlink(missing_ok=True)
