"""Unified GGUF architecture parser, exact KV-cache estimator, and GPU deployment planner."""
import math
import struct

CONTEXT_LADDER = (4096, 8192, 16384, 32768, 65536, 131072)

KV_BYTES_PER_ELEM = {
    'f16': 2.0,
    'bf16': 2.0,
    'q8_0': 1.0625,
    'q4_0': 0.5625,
}

# Hardware capability profiles keyed by provider id.
GPU_PROFILES = {
    'local-gpu': {
        'tier': 'local',
        'ram_gib': 32,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q4_K_M', 'IQ4_XS', 'Q4_K_S', 'Q5_K_M', 'Q6_K', 'Q8_0'),
        'supports_fa': True,
        'supports_moe_offload': True,
    },
    'colab-t4': {
        'tier': 'entry',
        'ram_gib': 12,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q4_K_M', 'IQ4_XS', 'Q4_K_S', 'IQ3_M', 'Q3_K_M'),
        'supports_fa': False,
        'supports_moe_offload': False,
    },
    'modelscope-nvidia': {
        'tier': 'mid',
        'ram_gib': 32,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q4_K_M', 'IQ4_XS', 'Q5_K_M', 'Q4_K_S', 'Q6_K'),
        'supports_fa': True,
        'supports_moe_offload': True,
    },
    'kaggle': {
        'tier': 'mid_multi',
        'ram_gib': 29,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q4_K_M', 'IQ4_XS', 'Q5_K_M', 'Q4_K_S', 'Q6_K'),
        'supports_fa': False,
        'supports_moe_offload': True,
    },
    'radeon': {
        'tier': 'high',
        'ram_gib': 55,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q8_0', 'IQ4_XS'),
        'supports_fa': True,
        'supports_moe_offload': True,
    },
    'colab-a100': {
        'tier': 'high',
        'ram_gib': 96,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'IQ4_XS'),
        'supports_fa': True,
        'supports_moe_offload': True,
    },
    'modelscope-amd': {
        'tier': 'ultra',
        'ram_gib': 200,
        'kv_default': 'q8_0',
        'preferred_quants': ('Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M'),
        'supports_fa': True,
        'supports_moe_offload': True,
    },
}

# GGUF scalar type widths (bytes) for v2/v3 header parsing.
_GGUF_SCALAR_FMT = {
    0: ('<B', 1),   # UINT8
    1: ('<b', 1),   # INT8
    2: ('<H', 2),   # UINT16
    3: ('<h', 2),   # INT16
    4: ('<I', 4),   # UINT32
    5: ('<i', 4),   # INT32
    6: ('<f', 4),   # FLOAT32
    7: ('<?', 1),   # BOOL
    10: ('<Q', 8),  # UINT64
    11: ('<q', 8),  # INT64
    12: ('<d', 8),  # FLOAT64
}


def parse_gguf_header(buf: bytes) -> dict:
    """Safely parse GGUF v2/v3 metadata KV pairs from a leading byte buffer.

    Skips oversized array values (e.g. tokenizer.ggml.tokens) without allocating them
    and stops cleanly if the buffer is truncated mid-header.
    """
    if not isinstance(buf, (bytes, bytearray)) or len(buf) < 24 or buf[:4] != b'GGUF':
        return {}
    version, _tensor_count, kv_count = struct.unpack_from('<IQQ', buf, 4)
    if version not in (2, 3) or kv_count > 10000:
        return {}

    pos = 24
    length = len(buf)
    meta = {}

    def _read_str():
        nonlocal pos
        if pos + 8 > length:
            return None
        slen = struct.unpack_from('<Q', buf, pos)[0]
        pos += 8
        if slen > 1_000_000 or pos + slen > length:
            return None
        raw = buf[pos:pos + slen]
        pos += slen
        return raw.decode('utf8', errors='replace')

    def _skip_or_read_val(vtype, keep=True):
        nonlocal pos
        if vtype in _GGUF_SCALAR_FMT:
            fmt, width = _GGUF_SCALAR_FMT[vtype]
            if pos + width > length:
                return None, False
            val = struct.unpack_from(fmt, buf, pos)[0]
            pos += width
            return val, True
        if vtype == 8:  # STRING
            val = _read_str()
            return (val, True) if val is not None else (None, False)
        if vtype == 9:  # ARRAY
            if pos + 12 > length:
                return None, False
            elem_type, count = struct.unpack_from('<IQ', buf, pos)
            pos += 12
            if elem_type in _GGUF_SCALAR_FMT:
                _, width = _GGUF_SCALAR_FMT[elem_type]
                byte_span = count * width
                if pos + byte_span > length:
                    return None, False
                pos += byte_span
                return f'<array:{count}>', True
            if elem_type == 8:
                for _ in range(count):
                    if pos + 8 > length:
                        return None, False
                    slen = struct.unpack_from('<Q', buf, pos)[0]
                    pos += 8
                    if pos + slen > length:
                        return None, False
                    pos += slen
                return f'<str_array:{count}>', True
            return None, False
        return None, False

    wanted_suffixes = (
        'general.architecture',
        'general.name',
        '.block_count',
        '.context_length',
        '.embedding_length',
        '.attention.head_count',
        '.attention.head_count_kv',
        '.attention.key_length',
        '.attention.value_length',
        '.expert_count',
        '.expert_used_count',
    )
    for _ in range(kv_count):
        key = _read_str()
        if key is None or pos + 4 > length:
            break
        vtype = struct.unpack_from('<I', buf, pos)[0]
        pos += 4
        keep = key in ('general.architecture', 'general.name') or key.endswith(wanted_suffixes)
        val, ok = _skip_or_read_val(vtype, keep=keep)
        if not ok:
            break
        if keep and not isinstance(val, str) or key in ('general.architecture', 'general.name'):
            meta[key] = val
    return meta


def extract_architecture_spec(payload=None, *, config_json=None, gguf_header_bytes=None, params_b=None, name_hint=''):
    """Extract structured model architecture info from HF payload, config.json, or GGUF header."""
    gguf_api = (payload or {}).get('gguf') if isinstance((payload or {}).get('gguf'), dict) else {}
    header = parse_gguf_header(gguf_header_bytes) if gguf_header_bytes else {}
    cfg = config_json if isinstance(config_json, dict) else {}

    arch = (
        header.get('general.architecture')
        or gguf_api.get('architecture')
        or cfg.get('model_type')
        or ''
    )
    arch = str(arch).strip().lower()

    def _int_of(*vals):
        for v in vals:
            if type(v) is int and v > 0:
                return v
        return None

    prefix = f'{arch}.' if arch else ''
    block_count = _int_of(
        header.get(f'{prefix}block_count'),
        cfg.get('num_hidden_layers'),
    )
    head_count = _int_of(
        header.get(f'{prefix}attention.head_count'),
        cfg.get('num_attention_heads'),
    )
    head_count_kv = _int_of(
        header.get(f'{prefix}attention.head_count_kv'),
        cfg.get('num_key_value_heads'),
        head_count,
    )
    hidden_size = _int_of(
        header.get(f'{prefix}embedding_length'),
        cfg.get('hidden_size'),
    )
    head_dim = _int_of(
        header.get(f'{prefix}attention.key_length'),
        cfg.get('head_dim'),
        (hidden_size // head_count) if (hidden_size and head_count) else None,
    )
    expert_count = _int_of(
        header.get(f'{prefix}expert_count'),
        cfg.get('num_local_experts'),
        cfg.get('num_experts'),
        cfg.get('n_routed_experts'),
    )
    expert_used = _int_of(
        header.get(f'{prefix}expert_used_count'),
        cfg.get('num_experts_per_tok'),
    )
    max_context = _int_of(
        header.get(f'{prefix}context_length'),
        gguf_api.get('context_length'),
        cfg.get('max_position_embeddings'),
    )
    if max_context and not (2048 <= max_context <= 1048576):
        max_context = None

    hint_lower = f"{arch} {name_hint}".lower()
    is_moe = bool((expert_count and expert_count > 1) or 'moe' in hint_lower or '-a3b' in hint_lower or '-a17b' in hint_lower or 'mixtral' in hint_lower)
    exact = bool(block_count and head_count_kv and head_dim)

    kv_gib_per_8k = estimate_kv_gib(
        8192,
        kv_type='q8_0',
        block_count=block_count,
        head_count_kv=head_count_kv,
        head_dim=head_dim,
        params_b=params_b or 7.0,
        is_moe=is_moe,
    )

    return {
        'architecture': arch or 'unknown',
        'block_count': block_count,
        'head_count': head_count,
        'head_count_kv': head_count_kv,
        'head_dim': head_dim,
        'expert_count': expert_count,
        'expert_used_count': expert_used,
        'is_moe': is_moe,
        'max_context': max_context or 131072,
        'kv_gib_per_8k': kv_gib_per_8k,
        'exact': exact,
    }


def estimate_kv_gib(context, *, kv_type='q8_0', block_count=None, head_count_kv=None,
                    head_dim=None, params_b=7.0, is_moe=False):
    """Estimate KV cache GiB using exact GQA dimensions when available, else calibrated fallback."""
    bpe = KV_BYTES_PER_ELEM.get(kv_type, 1.0625)
    if block_count and head_count_kv and head_dim:
        kv_bytes = 2 * block_count * head_count_kv * head_dim * context * bpe
        return round(kv_bytes / (1024 ** 3), 2)
    safe_p = max(1.0, float(params_b or 7.0))
    # Modern GQA models scale sub-linearly with total params, especially MoE models.
    scale = 0.0024 if is_moe else 0.0042
    kv_gib = max(0.03, safe_p * scale) * (context / 1024.0) * (bpe / 1.0625)
    return round(kv_gib, 2)


def estimate_memory_budget(weights_gib, context, arch_spec=None, *, kv_type='q8_0',
                           params_b=7.0, offload_mode='full'):
    """Compute realistic VRAM and host RAM budget for a deployment configuration."""
    arch = arch_spec or {}
    safe_weights = max(0.5, float(weights_gib or 0.5))
    kv_gib = estimate_kv_gib(
        context,
        kv_type=kv_type,
        block_count=arch.get('block_count'),
        head_count_kv=arch.get('head_count_kv'),
        head_dim=arch.get('head_dim'),
        params_b=params_b,
        is_moe=bool(arch.get('is_moe')),
    )
    compute_overhead = round(min(2.4, max(0.9, 0.8 + safe_weights * 0.04)), 2)

    if offload_mode == 'moe_cpu':
        # Keep attention, embeddings, norms, and shared layers on GPU (~30% of weights); routed experts in RAM.
        vram_weights = round(safe_weights * 0.35, 2)
        ram_weights = round(safe_weights * 0.65, 2)
    else:
        vram_weights = round(safe_weights, 2)
        ram_weights = 0.0

    total_vram = round(vram_weights + kv_gib + compute_overhead, 2)
    return {
        'weights_gib': round(safe_weights, 2),
        'vram_weights_gib': vram_weights,
        'ram_offload_gib': ram_weights,
        'kv_gib': kv_gib,
        'overhead_gib': compute_overhead,
        'total_vram_gib': total_vram,
        'kv_type': kv_type,
        'exact_kv': bool(arch.get('exact')),
    }


def recommend_context(weights_gib, gpu_vram_gib, arch_spec=None, *, params_b=7.0,
                      kv_type='q8_0', offload_mode='full'):
    """Pick the highest comfortable context preset within 90% of GPU VRAM."""
    if not gpu_vram_gib or gpu_vram_gib <= 0:
        return 8192
    max_ctx = (arch_spec or {}).get('max_context') or 131072
    budget = gpu_vram_gib * 0.90
    for ctx in reversed(CONTEXT_LADDER):
        if ctx > max_ctx:
            continue
        est = estimate_memory_budget(weights_gib, ctx, arch_spec, kv_type=kv_type,
                                     params_b=params_b, offload_mode=offload_mode)
        if est['total_vram_gib'] <= budget:
            return ctx
    return 4096


def _quant_quality_score(quant, preferred_order):
    q = str(quant or '').upper()
    if q in preferred_order:
        return 18 - preferred_order.index(q) * 2
    fallback = ('Q4_K_M', 'IQ4_XS', 'Q5_K_M', 'Q6_K', 'Q8_0', 'Q4_K_S', 'IQ3_M', 'Q3_K_M', 'Q2_K')
    if q in fallback:
        return 8 - fallback.index(q)
    return 2


def plan_deployment(
    *,
    files=None,
    model_info=None,
    arch_spec=None,
    providers_catalog=(),
    platform_snapshots=None,
    local_snapshot=None,
    ssh_machines=None,
    requested_context=None,
):
    """Jointly evaluate candidate GPUs and GGUF quantizations to produce a one-click optimal plan."""
    platform_snapshots = platform_snapshots or {}
    local_snapshot = local_snapshot or {}
    ssh_machines = ssh_machines or []
    arch = arch_spec or {}

    # Normalize candidate artifacts to a list of dicts.
    candidates = []
    if files:
        for f in files:
            candidates.append({
                'filename': f.get('filename', ''),
                'quant': f.get('quant', 'GGUF'),
                'download_gib': float(f.get('download_gib') or 0.5),
                'params': float(f.get('params') or 7.0),
                'min_vram_gib': float(f.get('min_vram_gib') or 4.0),
                'shard_count': int(f.get('shard_count') or 1),
            })
    elif model_info:
        candidates.append({
            'filename': model_info.get('filename') or model_info.get('id', ''),
            'quant': model_info.get('quant', 'GGUF'),
            'download_gib': float(model_info.get('download_gib') or max(2.0, float(model_info.get('min_vram_gib', 8)) * 0.72)),
            'params': float(model_info.get('params') or 7.0),
            'min_vram_gib': float(model_info.get('min_vram_gib') or 8.0),
            'shard_count': int(model_info.get('shard_count') or 1),
        })

    if not candidates:
        return {'best': None, 'alternatives': [], 'arch': arch}

    # Build unified hardware node pool.
    nodes = []
    local_has_ollama = bool((local_snapshot.get('ollama') or {}).get('running'))
    local_has_llama = bool(
        (local_snapshot.get('llama') or {}).get('running')
        or (local_snapshot.get('llama') or {}).get('binary')
    )
    local_engine_pref = str(((local_snapshot.get('settings') or {}).get('engine')) or 'auto').strip().lower()
    local_ready = local_has_ollama or local_has_llama
    for p in providers_catalog:
        pid = p['id']
        prof = GPU_PROFILES.get(pid, GPU_PROFILES['modelscope-nvidia'])
        if pid == 'local-gpu':
            vram = float(local_snapshot.get('vram_gib') or 0)
            unified = bool(local_snapshot.get('unified_memory'))
            sys_ram = float(local_snapshot.get('system_ram_gib') or 0)
            if unified and sys_ram > 0:
                # Unified memory shares physical RAM between Metal GPU and CPU; prevent double-counting in hybrid offload.
                host_ram_budget = max(0.0, round(sys_ram - vram - 2.0, 1))
            elif sys_ram > 0:
                host_ram_budget = sys_ram
            else:
                host_ram_budget = prof['ram_gib']
            # Align with compute/local.py: --fit on / MoE CPU hybrid offload and multi-shard GGUF
            # require managed llama-server (Ollama single-file import does not support --fit on or shards).
            local_supports_hybrid = bool(prof['supports_moe_offload'] and local_has_llama and local_engine_pref != 'ollama')
            nodes.append({
                'id': pid,
                'name': p.get('name', '本机 GPU'),
                'kind': 'local',
                'vram_gib': vram,
                'ram_gib': host_ram_budget,
                'unified_memory': unified,
                'system_ram_gib': sys_ram,
                'logged_in': local_ready,
                'running': local_ready and vram > 0,
                'has_llama': local_has_llama,
                'has_ollama': local_has_ollama,
                'supports_hybrid': local_supports_hybrid,
                'profile': prof,
            })
            continue
        snap = platform_snapshots.get(pid) or {}
        logged_in = snap.get('login') == 'ready'
        running = logged_in and snap.get('runtime') == 'running'
        pool_status = snap.get('pool_status') if isinstance(snap.get('pool_status'), dict) else None
        probed_vram = snap.get('max_vram_gib')
        if isinstance(probed_vram, (int, float)) and not isinstance(probed_vram, bool) and probed_vram >= 0:
            cloud_vram = float(probed_vram)
        else:
            cloud_vram = float(p.get('vram_gib') or 0)
        nodes.append({
            'id': pid,
            'name': p.get('name', pid),
            'kind': 'cloud',
            'vram_gib': cloud_vram,
            'ram_gib': prof['ram_gib'],
            'logged_in': logged_in,
            'running': running,
            'pool_status': pool_status,
            'profile': prof,
        })

    for m in ssh_machines:
        total_vram = round(sum(d.get('total', 0) for d in (m.get('devices') or [])) / 1024, 1)
        nodes.append({
            'id': m['id'],
            'name': m.get('alias') or m['id'],
            'kind': 'ssh',
            'vram_gib': float(total_vram),
            'ram_gib': 64,
            'logged_in': True,
            'running': True,
            'profile': GPU_PROFILES['radeon'],
        })

    plans = []
    for node in nodes:
        vram = node['vram_gib']
        if vram <= 0:
            continue
        prof = node['profile']
        best_for_node = None

        for art in candidates:
            if node['kind'] == 'local' and art['shard_count'] > 1 and not node.get('has_llama'):
                continue
            w = art['download_gib']
            p_b = art['params']
            kv_type = prof['kv_default']
            offload_mode = 'full'
            auto_ctx_cap = (
                max(32768, int(model_info.get('default_context') or 32768))
                if model_info
                else (65536 if vram >= 48 else 32768)
            )
            max_ctx_limit = min(arch.get('max_context') or 131072, auto_ctx_cap) if not requested_context else (arch.get('max_context') or 131072)
            ctx = requested_context or recommend_context(w, vram, arch, params_b=p_b, kv_type=kv_type, offload_mode='full')
            ctx = min(ctx, max_ctx_limit)
            est = estimate_memory_budget(w, ctx, arch, kv_type=kv_type, params_b=p_b, offload_mode='full')

            fit_grade = None
            reasons = []
            can_hybrid = bool(node.get('supports_hybrid', prof['supports_moe_offload']))
            if est['total_vram_gib'] <= vram * 0.88:
                fit_grade = 'ideal'
                reasons.append(f'全卡无损装载（约占 {est["total_vram_gib"]}/{vram:g}G）')
            elif est['total_vram_gib'] <= vram * 0.98:
                fit_grade = 'good'
                reasons.append(f'全卡装载（约占 {est["total_vram_gib"]}/{vram:g}G）')
            else:
                # Try KV q4_0 compression before resorting to hybrid offload.
                est_q4 = estimate_memory_budget(w, ctx, arch, kv_type='q4_0', params_b=p_b, offload_mode='full')
                if est_q4['total_vram_gib'] <= vram * 0.96:
                    kv_type = 'q4_0'
                    est = est_q4
                    fit_grade = 'tight'
                    reasons.append('开启 KV q4_0 压缩实现全卡装载')
                elif can_hybrid and (arch.get('is_moe') or w <= vram + node['ram_gib'] * 0.55):
                    offload_mode = 'moe_cpu'
                    ctx = requested_context or recommend_context(w, vram, arch, params_b=p_b, kv_type='q8_0', offload_mode='moe_cpu')
                    ctx = min(ctx, max_ctx_limit)
                    est = estimate_memory_budget(w, ctx, arch, kv_type='q8_0', params_b=p_b, offload_mode='moe_cpu')
                    unified_total_ok = (
                        not node.get('unified_memory')
                        or node.get('system_ram_gib', 0) <= 0
                        or (est['total_vram_gib'] + est['ram_offload_gib']) <= max(0.0, node['system_ram_gib'] - 2.0)
                    )
                    if unified_total_ok and est['total_vram_gib'] <= vram * 0.95 and est['ram_offload_gib'] <= node['ram_gib'] * 0.72:
                        fit_grade = 'hybrid'
                        reasons.append(
                            '统一内存分层混合装载' if node.get('unified_memory')
                            else ('MoE 专家层内存卸载（高速混合模式）' if arch.get('is_moe')
                                  else '混合显存+内存自动卸载（llama-server --fit on）' if node['kind'] == 'local'
                                  else '混合显存+内存自动卸载（--fit on）')
                        )

            if fit_grade is None:
                continue

            # Score: prioritize ready/logged-in nodes, full-GPU fit, right-sized VRAM efficiency, and quant quality.
            score = 0.0
            score += {'ideal': 65, 'good': 58, 'tight': 46, 'hybrid': 34}[fit_grade]
            queue_congested = False
            estimated_wait_minutes = None
            if node['kind'] == 'local' and node['running']:
                score += 28
                reasons.append('本机直连零延迟')
            elif node['kind'] == 'ssh':
                score += 24
                reasons.append('自有 SSH 节点就绪')
            elif node['running']:
                score += 26
                reasons.append('云端实例运行中')
            elif node['logged_in']:
                score += 14
                reasons.append('平台已登录')
                if node['id'] == 'radeon':
                    ps = node.get('pool_status') if isinstance(node.get('pool_status'), dict) else {}
                    pstate = str(ps.get('state') or '').lower()
                    qpos = ps.get('queue_position')
                    qsize = ps.get('queue_size')
                    raw_eta = ps.get('estimated_wait_minutes')
                    if isinstance(raw_eta, (int, float)) and raw_eta > 0:
                        estimated_wait_minutes = int(round(float(raw_eta)))
                    elif isinstance(qpos, int) and qpos >= 1:
                        estimated_wait_minutes = int(round(max(1.0, (qpos - 1) * 3.5)))
                    depth = qpos if isinstance(qpos, int) and qpos >= 1 else (qsize if isinstance(qsize, int) and qsize >= 1 else 0)
                    if pstate == 'full' or depth >= 10:
                        queue_congested = True
                        score -= 40.0 if depth >= 20 else 28.0
                        eta_txt = f'，预计等待约 {estimated_wait_minutes} 分钟' if estimated_wait_minutes else ''
                        pos_txt = (
                            f'（排队 #{qpos}/{qsize}{eta_txt}）'
                            if isinstance(qpos, int) and isinstance(qsize, int)
                            else (f'（当前排队 {depth} 人{eta_txt}）' if depth >= 1 else f'（池满排队{eta_txt}）')
                        )
                        reasons.append(f'资源池当前已满{pos_txt} · 建议优先用空闲卡或开启多卡竞速')
                    elif pstate == 'tight':
                        score -= 5.0
                        reasons.append('资源池余量紧张（支持免手点自动开机）')
                    elif pstate == 'available':
                        score += 2.0
                        reasons.append('资源池有空位 · 支持免手点自动开机')

            # Efficiency: avoid wasting a 192G card on a tiny 5G model when a 24G/48G card fits cleanly.
            utilization = min(1.0, est['total_vram_gib'] / max(1.0, vram))
            score += utilization * 12.0
            score += _quant_quality_score(art['quant'], prof['preferred_quants'])
            if ctx >= 32768:
                score += 4.0
            elif ctx >= 16384:
                score += 2.0

            plan_item = {
                'machine': node['id'],
                'machine_name': node['name'],
                'kind': node['kind'],
                'vram_gib': vram,
                'logged_in': node['logged_in'],
                'running': node['running'],
                'filename': art['filename'],
                'quant': art['quant'],
                'download_gib': art['download_gib'],
                'context': ctx,
                'kv_type': kv_type,
                'offload_mode': offload_mode,
                'fit_grade': fit_grade,
                'vram_estimate': est,
                'reasons': reasons,
                'summary': f"{node['name']} · {art['quant']} · {ctx // 1024}K",
                'score': round(score, 2),
                'queue_congested': queue_congested,
                'estimated_wait_minutes': estimated_wait_minutes,
            }
            if best_for_node is None or plan_item['score'] > best_for_node['score']:
                best_for_node = plan_item

        if best_for_node is not None:
            plans.append(best_for_node)

    has_free_fit = any(
        p['machine'] != 'colab-a100'
        and p['logged_in']
        and p['fit_grade'] in {'ideal', 'good', 'tight'}
        for p in plans
    )
    for p in plans:
        if p['machine'] == 'colab-a100':
            if has_free_fit:
                p['score'] = round(p['score'] - 28.0, 2)
                p['reasons'].append('按 CU 计费（优先推荐免费节点）')
            else:
                p['reasons'].append('按 CU 计费')

    plans.sort(key=lambda x: x['score'], reverse=True)
    logged_in_machines = [p['machine'] for p in plans if p.get('logged_in')]
    any_congested = any(p.get('queue_congested') for p in plans[:3])
    race_recommended = bool(any_congested and len(logged_in_machines) >= 2)
    return {
        'best': plans[0] if plans else None,
        'alternatives': plans[1:6],
        'arch': arch,
        'race_recommended': race_recommended,
        'race_candidates': logged_in_machines[:3] if race_recommended else [],
    }
