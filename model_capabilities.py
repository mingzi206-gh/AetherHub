"""Structured model capability metadata (thinking modes, vision, probe budgets)."""

_VISION_TOKENS = (
    '-vl', '_vl', 'vision', 'mmproj', 'pixtral', 'minicpm-v',
    'qwen4', 'gemma4', 'gemma-4', 'glimmer',
)


def resolve_capabilities(model_info=None, *, name_hint='', mmproj=None) -> dict:
    """Derive normalized capability descriptors from catalog metadata or model identifiers."""
    info = model_info if isinstance(model_info, dict) else {}
    explicit = info.get('capabilities') if isinstance(info.get('capabilities'), dict) else {}
    haystack = ' '.join(
        str(x or '') for x in (
            name_hint,
            info.get('id'),
            info.get('alias'),
            info.get('name'),
            info.get('title'),
            info.get('client_model_id'),
            info.get('model'),
            info.get('family'),
        )
    ).lower()

    thinking = explicit.get('thinking')
    if thinking not in {'toggle', 'effort_low_high', 'none'}:
        thinking = 'effort_low_high' if 'glimmer' in haystack else 'toggle'

    vision = explicit.get('vision')
    if not isinstance(vision, bool):
        uses = info.get('uses') if isinstance(info.get('uses'), list) else []
        vision = bool(
            mmproj
            or info.get('vision') is True
            or info.get('mmproj')
            or any('视觉' in str(u) for u in uses)
            or any(tok in haystack for tok in _VISION_TOKENS)
        )

    probe_max_tokens = explicit.get('probe_max_tokens')
    if not isinstance(probe_max_tokens, int) or probe_max_tokens < 32:
        probe_max_tokens = 256 if thinking == 'effort_low_high' else 128

    return {
        'thinking': thinking,
        'vision': vision,
        'probe_max_tokens': probe_max_tokens,
    }


def apply_thinking(payload: dict, capabilities: dict | None, enable: bool) -> dict:
    """Apply provider-compatible thinking/reasoning controls onto an OpenAI chat payload."""
    cap = capabilities if isinstance(capabilities, dict) else {}
    mode = cap.get('thinking') or 'toggle'
    if mode == 'effort_low_high':
        effort = 'high' if enable else 'low'
        payload['reasoning_effort'] = effort
        payload['chat_template_kwargs'] = {'reasoning_effort': effort}
    elif mode == 'none':
        payload.pop('reasoning_effort', None)
    else:
        payload['chat_template_kwargs'] = {'enable_thinking': bool(enable)}
        if not enable:
            # Ollama ignores chat_template_kwargs and requires reasoning_effort='none'.
            payload['reasoning_effort'] = 'none'
    return payload
