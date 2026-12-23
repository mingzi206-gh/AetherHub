"""Pluggable inference engine registry decoupling Compute (where) from Engine (how)."""
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EngineSpec:
    id: str
    name: str
    description: str
    modalities: tuple[str, ...]
    formats: tuple[str, ...]
    platforms: tuple[str, ...]
    endpoints: tuple[str, ...]
    default_priority: int = 50
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for k in ('modalities', 'formats', 'platforms', 'endpoints'):
            data[k] = list(data[k])
        return data


ALL_GPU_PLATFORMS = (
    'local-gpu',
    'modelscope-nvidia',
    'modelscope-amd',
    'radeon',
    'colab-t4',
    'colab-a100',
    'kaggle',
)

ENGINE_SPECS: dict[str, EngineSpec] = {
    'llama.cpp': EngineSpec(
        id='llama.cpp',
        name='llama.cpp',
        description='通用 GGUF 引擎：覆盖几乎全部社区大语言模型、多模态视觉 (mmproj)、向量与重排模型。',
        modalities=('chat', 'vision', 'embedding', 'rerank'),
        formats=('.gguf',),
        platforms=ALL_GPU_PLATFORMS,
        endpoints=('/v1/chat/completions', '/v1/messages', '/v1/embeddings', '/v1/rerank'),
        default_priority=10,
    ),
    'strata': EngineSpec(
        id='strata',
        name='Strata',
        description='前沿超大 MoE 专用主力引擎：支持 .strata 与 GGUF 的 PLE 分层卸载与 MTP 投机解码，极限榨干小显存。',
        modalities=('chat', 'vision'),
        formats=('.strata', '.gguf'),
        platforms=ALL_GPU_PLATFORMS,
        endpoints=('/v1/chat/completions', '/v1/messages', '/v1/embeddings'),
        default_priority=20,
    ),
    'vllm': EngineSpec(
        id='vllm',
        name='vLLM',
        description='Day-0 原生 Safetensors / FP8 / AWQ / GPTQ 高吞吐推理引擎，无需等待社区转 GGUF。',
        modalities=('chat', 'vision', 'embedding', 'rerank'),
        formats=('safetensors', 'fp8', 'awq', 'gptq'),
        platforms=('local-gpu', 'modelscope-nvidia', 'modelscope-amd', 'radeon', 'colab-a100', 'colab-t4'),
        endpoints=('/v1/chat/completions', '/v1/messages', '/v1/embeddings', '/v1/rerank'),
        default_priority=30,
    ),
    'audio': EngineSpec(
        id='audio',
        name='Audio (Whisper / TTS)',
        description='语音识别 (ASR: Whisper / SenseVoice) 与语音合成 (TTS: Kokoro / F5-TTS / Transformers)。',
        modalities=('asr', 'tts'),
        formats=('safetensors', 'ct2', 'onnx'),
        platforms=('local-gpu', 'modelscope-nvidia', 'modelscope-amd', 'radeon', 'colab-t4', 'colab-a100'),
        endpoints=('/v1/audio/transcriptions', '/v1/audio/speech'),
        default_priority=40,
    ),
    'media': EngineSpec(
        id='media',
        name='Media (Diffusers / ComfyUI)',
        description='通用文生图、改图与文生视频引擎（Flux / Qwen-Image / SD3.5 / Wan / LTX-Video）。',
        modalities=('image', 'video'),
        formats=('diffusers', 'safetensors', 'comfyui'),
        platforms=('local-gpu', 'modelscope-nvidia', 'modelscope-amd', 'radeon', 'colab-a100'),
        endpoints=('/v1/images/generations', '/v1/images/edits', '/v1/videos/generations'),
        default_priority=50,
    ),
    'hf_space': EngineSpec(
        id='hf_space',
        name='HF Space / Gradio',
        description='一键运行任意公开 Hugging Face Space（Gradio / Streamlit / FastAPI）并穿透至本机端口。',
        modalities=('webapp', 'image', 'video', 'audio'),
        formats=('space',),
        platforms=('radeon', 'colab-a100'),
        endpoints=('/',),
        default_priority=60,
    ),
}

_STRATA_MODEL_HINTS = (
    'strata-engine/',
    '.strata',
    'qwen4-35b-a3b',
    'qwen3.8-flash-next',
    'qwen38-flash-next',
    'deepseek-v4.1-flash',
    'hy4-flash',
)


def list_engines() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in sorted(ENGINE_SPECS.values(), key=lambda s: s.default_priority)]


def get_engine(engine_id: str | None) -> EngineSpec | None:
    if not engine_id:
        return None
    key = str(engine_id).strip().lower()
    if key == 'llama':
        key = 'llama.cpp'
    return ENGINE_SPECS.get(key)


def supports_platform(engine_id: str, platform_id: str) -> bool:
    spec = get_engine(engine_id)
    if spec is None:
        return False
    if platform_id.startswith('ssh-'):
        return engine_id in {'llama.cpp', 'strata', 'vllm', 'audio', 'media'}
    return platform_id in spec.platforms


def recommend_engine(
    *,
    model_info: dict[str, Any] | None = None,
    inspected: dict[str, Any] | None = None,
    platform_id: str | None = None,
) -> dict[str, Any]:
    """Select the optimal primary engine and eligible alternatives for a model."""
    info = model_info if isinstance(model_info, dict) else {}
    ins = inspected if isinstance(inspected, dict) else {}

    explicit = str(info.get('engine') or ins.get('engine') or '').strip().lower()
    if explicit and get_engine(explicit):
        primary = get_engine(explicit).id
    else:
        kind = str(ins.get('kind') or info.get('kind') or '').strip().lower()
        task = str(info.get('task') or ins.get('task') or '').strip().lower()
        haystack = ' '.join(
            str(x or '') for x in (
                info.get('id'),
                info.get('source'),
                info.get('alias'),
                info.get('name'),
                ins.get('repository'),
                ins.get('preferred_file'),
                ' '.join(str(f.get('filename') or '') for f in (ins.get('files') or [])[:4]),
            )
        ).lower()
        has_gguf = bool(ins.get('files') and any(str(f.get('filename') or '').lower().endswith('.gguf') for f in ins['files']))
        has_strata = bool(
            any(tok in haystack for tok in _STRATA_MODEL_HINTS)
            or (ins.get('files') and any(str(f.get('filename') or '').lower().endswith('.strata') for f in ins['files']))
        )
        if kind == 'space':
            primary = 'hf_space'
        elif kind in {'image', 'image_model', 'video', 'video_model'} or task in {'image', 'video'}:
            primary = 'media'
        elif kind == 'audio' or task in {'asr', 'tts'}:
            primary = 'audio'
        elif has_strata:
            primary = 'strata'
        elif kind == 'safetensors' or (ins.get('format') == 'safetensors' and not has_gguf):
            primary = 'vllm'
        else:
            primary = 'llama.cpp'

    alternatives: list[str] = [primary]
    if primary == 'strata':
        if 'llama.cpp' not in alternatives:
            alternatives.append('llama.cpp')
    elif primary == 'llama.cpp':
        hay = f"{info.get('source', '')} {ins.get('repository', '')}".lower()
        if any(tok in hay for tok in ('qwen4', 'flash', 'moe', 'strata')):
            alternatives.append('strata')
    elif primary == 'vllm':
        if ins.get('companion_repos'):
            alternatives.append('llama.cpp')

    if platform_id:
        compatible = [eid for eid in alternatives if supports_platform(eid, platform_id)]
        if compatible:
            primary = compatible[0]
            alternatives = compatible

    spec = get_engine(primary) or ENGINE_SPECS['llama.cpp']
    return {
        'engine': spec.id,
        'alternatives': alternatives,
        'endpoints': list(spec.endpoints),
        'modalities': list(spec.modalities),
    }
