"""Convert worker byte counters into a deployment-stage update."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StageUpdate:
    message: str
    download: dict | None = None


DOWNLOADS = {
    'downloading_runtime': ('runtime', '正在下载运行环境', 'written_bytes', 'total_bytes'),
    'downloading_engine_source': ('runtime', '正在下载运行环境源码', 'written_bytes', 'total_bytes'),
    'downloading_model': ('model', '正在下载模型权重', 'completed', 'total'),
    'pulling_model': ('layer', '正在拉取模型分块', 'completed', 'total'),
}

PHASES = {
    'checking': '正在检查算力和模型环境', 'starting': '正在启动部署进程',
    'installing_runtime': '正在安装运行环境', 'verifying': '正在校验模型权重',
    'verifying_runtime': '正在核验运行环境 SHA256',
    'verifying_model': '正在校验模型权重', 'importing_model': '正在导入模型',
    'loading_model': '正在加载模型', 'compiling_hip_engine': '正在编译运行环境',
    'compiling_cuda_engine': '正在编译 CUDA 推理引擎',
    'ready': '模型已启动', 'already_running': '模型已在运行', 'complete': '模型准备完成',
}


def worker_update(state, filename, *, prefix='魔搭模型：'):
    phase = state.get('stage', '准备中')
    spec = DOWNLOADS.get(phase)
    if phase == 'downloading' and filename == 'download-status.json':
        spec = ('model', '正在下载模型权重', 'written_bytes', 'bytes')
    if spec is None:
        return StageUpdate(prefix + PHASES.get(phase, str(phase)))
    kind, title, completed_key, total_key = spec
    completed = state.get(completed_key)
    total = state.get(total_key)
    completed = completed if type(completed) is int and completed >= 0 else None
    total = total if type(total) is int and total > 0 and (completed is None or completed <= total) else None
    transfer = {'kind': kind, 'label': title, 'completed_bytes': completed, 'total_bytes': total}
    if phase == 'downloading_model' and isinstance(state.get('shard_index'), int) and isinstance(state.get('shard_count'), int):
        transfer['label'] = f"{title}（分片 {state['shard_index']}/{state['shard_count']}）"
    if state.get('download_source') and phase in {'downloading_runtime', 'downloading_model'}:
        transfer['label'] = transfer['label'] + ' · ' + str(state['download_source'])
    speed = state.get('bytes_per_second')
    if type(speed) is int and speed > 0:
        transfer['bytes_per_second'] = speed
    return StageUpdate(prefix + transfer['label'], transfer)
