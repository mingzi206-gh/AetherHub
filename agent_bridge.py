"""Cross-agent integration bridge: install MCP + SKILL.md (Antigravity, Claude Code, Codex CLI, Cursor)
and zero-config launchers (`aetherhub run claude` / `aetherhub run codex`).
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tomllib

import aetherhub_paths
import mcp_server

ROOT = Path(__file__).resolve().parent
SUPPORTED_AGENTS = ('antigravity', 'claude', 'codex', 'cursor', 'skills')


def load_skill_markdown() -> str:
    """Load the cross-agent SKILL.md, preferring the source-of-truth copy over bundled wheel artifacts."""
    candidates = [
        ROOT / 'aetherhub_assets' / 'skill' / 'SKILL.md',
        aetherhub_paths.asset_path('skill/SKILL.md', code_root=ROOT),
    ]
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding='utf8')
    raise FileNotFoundError('Bundled AetherHub SKILL.md not found.')


def load_logo_svg() -> str:
    """Load the official AetherHub SVG emblem for Antigravity plugin packaging."""
    candidates = [
        aetherhub_paths.web_dir(ROOT) / 'favicon.svg',
        ROOT / 'docs' / 'assets' / 'logo.svg',
        ROOT / 'frontend' / 'public' / 'favicon.svg',
    ]
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding='utf8')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" fill="none">'
        '<rect x="13" y="13" width="230" height="230" rx="59" fill="#111113"/>'
        '<polygon points="128,57.6 189,92.8 189,163.2 128,198.4 67,163.2 67,92.8" stroke="#FFFFFF" stroke-width="11.5"/>'
        '<circle cx="128" cy="128" r="22" fill="#10B981"/></svg>\n'
    )


_UV_CACHE_DIR_NAMES = frozenset({'cache', '.cache', 'caches', 'uv-cache'})
_UV_ARCHIVE_SEG_RE = re.compile(r'^(?:archive(?:-v\d+)?|environments-v\d+)$')


def _normalize_posix_like(raw: str | Path) -> str:
    text = str(raw or '').strip()
    if not text:
        return ''
    if text.startswith('~'):
        try:
            text = str(Path(text).expanduser())
        except Exception:
            pass
    norm = posixpath.normpath(text.replace('\\', '/'))
    # Normalize Windows drive letter case (e.g. C:/... -> c:/...)
    if len(norm) >= 2 and norm[1] == ':' and norm[0].isalpha():
        norm = norm[0].lower() + norm[1:]
    return norm


def _is_path_under(path: str | Path, ancestor: str | Path) -> bool:
    anc_raw = str(ancestor or '').strip()
    path_raw = str(path or '').strip()
    if not anc_raw or not path_raw:
        return False

    anc_norm = _normalize_posix_like(anc_raw).rstrip('/')
    path_norm = _normalize_posix_like(path_raw)
    if anc_norm and (path_norm == anc_norm or path_norm.startswith(anc_norm + '/')):
        return True
    if anc_norm and (path_norm.lower() == anc_norm.lower() or path_norm.lower().startswith(anc_norm.lower() + '/')):
        return True

    try:
        p_res = Path(path_raw).expanduser().resolve()
        a_res = Path(anc_raw).expanduser().resolve()
        return p_res == a_res or p_res.is_relative_to(a_res)
    except Exception:
        return False


def _is_transient_uvx_env(executable: str | Path, *, env: Mapping[str, str] | None = None) -> bool:
    raw = str(executable or '').strip()
    if not raw:
        return False
    parts = [p.lower() for p in re.split(r'[\\/]+', raw) if p and p != '.']
    has_archive = any(
        _UV_ARCHIVE_SEG_RE.match(p) or p.startswith('archive') or p == 'environments-v2'
        for p in parts
    )
    has_cache = any(p in _UV_CACHE_DIR_NAMES or 'uv-cache' in p or 'uv_cache' in p for p in parts)
    has_uv = ('uv' in parts) or any('uv-cache' in p or 'uv_cache' in p for p in parts)
    if has_uv and has_cache and has_archive:
        return True

    env_map = os.environ if env is None else env
    uv_cache_dir = str(env_map.get('UV_CACHE_DIR') or '').strip()
    if uv_cache_dir and has_archive and _is_path_under(raw, uv_cache_dir):
        return True
    xdg_cache_home = str(env_map.get('XDG_CACHE_HOME') or '').strip()
    if xdg_cache_home and has_archive and 'uv' in parts and _is_path_under(raw, xdg_cache_home):
        return True

    # Fallback: explicit uv/archive-v0 or uv/environments-v2 transient cache structure
    if 'uv' in parts and any(re.fullmatch(r'archive-v\d+', p) or p == 'environments-v2' for p in parts):
        return True
    return False


def resolve_mcp_env(
    *,
    executable: str | Path | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return environment variables to persist in Agent MCP configs (AETHERHUB_HOME when custom or uvx transient)."""
    env_map = os.environ if env is None else env
    explicit_home = str(env_map.get('AETHERHUB_HOME') or '').strip()
    if explicit_home:
        return {'AETHERHUB_HOME': explicit_home}
    raw_exe = executable if executable is not None else sys.executable
    if _is_transient_uvx_env(raw_exe, env=env_map):
        user_home = Path(home).expanduser() if home is not None else Path.home()
        return {'AETHERHUB_HOME': str((user_home / '.aetherhub').resolve())}
    return {}


def resolve_mcp_command(
    url: str = 'http://127.0.0.1:18090',
    *,
    executable: str | Path | None = None,
    code_root: Path | None = None,
    which_fn=None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Return a reliable (command, args) pair for launching aetherhub-mcp across OSes and install modes."""
    clean_url = mcp_server.validate_loopback_url(url)
    which = which_fn or shutil.which
    raw_exe = executable if executable is not None else sys.executable
    exe_path = Path(raw_exe).resolve()
    root = Path(code_root or ROOT).resolve()

    if _is_transient_uvx_env(raw_exe, env=env) or _is_transient_uvx_env(exe_path, env=env):
        uvx_bin = which('uvx') or 'uvx'
        return uvx_bin, ['--from', 'aetherhub', 'aetherhub-mcp', '--url', clean_url]

    if not aetherhub_paths.is_site_packages_install(root):
        return str(exe_path), ['-B', '-X', 'utf8', str((root / 'mcp_server.py').resolve()), '--url', clean_url]

    exe_dir = exe_path.parent
    candidates = [
        exe_dir / ('aetherhub-mcp.exe' if os.name == 'nt' else 'aetherhub-mcp'),
        exe_dir / 'Scripts' / 'aetherhub-mcp.exe',
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand), ['--url', clean_url]
    on_path = which('aetherhub-mcp')
    if on_path:
        return on_path, ['--url', clean_url]
    return str(exe_path), ['-B', '-X', 'utf8', str(Path(mcp_server.__file__).resolve()), '--url', clean_url]


def _backup_if_exists(path: Path) -> Path | None:
    if not path.is_file():
        return None
    bak = path.with_name(path.name + '.aetherhub.bak')
    shutil.copy2(path, bak)
    return bak


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf8')
    tmp.replace(path)


def _merge_json_mcp_server(
    path: Path,
    command: str,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    remove: bool = False,
) -> dict:
    data: dict = {}
    if path.is_file():
        raw = path.read_text(encoding='utf8').strip()
        if raw:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f'Expected JSON object in {path}')
            data = parsed
    elif remove:
        return {'path': str(path), 'changed': False}

    servers = data.get('mcpServers')
    if not isinstance(servers, dict):
        servers = {}
        data['mcpServers'] = servers

    if remove:
        if 'aetherhub' not in servers:
            return {'path': str(path), 'changed': False}
        _backup_if_exists(path)
        servers.pop('aetherhub', None)
        _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        return {'path': str(path), 'changed': True}

    desired: dict = {'command': command, 'args': list(args)}
    if env:
        desired['env'] = dict(env)
    if servers.get('aetherhub') == desired:
        return {'path': str(path), 'changed': False}
    _backup_if_exists(path)
    servers['aetherhub'] = desired
    _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return {'path': str(path), 'changed': True}


_TOML_SECTION_RE = re.compile(
    r'^\s*(\[{1,2})\s*((?:[^\[\]#"\']|"(?:\\.|[^"\\])*"|\'[^\']*\')+?)\s*(\]{1,2})\s*(?:#.*)?$'
)


def _parse_toml_header_path(line: str) -> tuple[str, ...] | None:
    """Parse a TOML table ([a.b]) or array-of-tables ([[a.b]]) header into its unquoted key path."""
    m = _TOML_SECTION_RE.match(line)
    if not m or len(m.group(1)) != len(m.group(3)):
        return None
    stripped = line.strip()
    try:
        parsed = tomllib.loads(stripped + '\n')
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    node: object = parsed
    while isinstance(node, dict) and len(node) == 1:
        key, val = next(iter(node.items()))
        path.append(key)
        if isinstance(val, list) and len(val) == 1 and isinstance(val[0], dict):
            node = val[0]
        else:
            node = val
    return tuple(path) if path else None


def _strip_toml_section(text: str, section_name: str) -> str:
    """Remove a specific TOML table section (and its subtables) while preserving comments, [[...]] tables, and quoted keys."""
    target_path = _parse_toml_header_path(f'[{section_name}]') or tuple(
        seg.strip() for seg in section_name.split('.') if seg.strip()
    )
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    in_multiline_quote: str | None = None

    for line in lines:
        if in_multiline_quote is None:
            header_path = _parse_toml_header_path(line)
            if header_path is not None:
                if len(header_path) >= len(target_path) and header_path[:len(target_path)] == target_path:
                    skipping = True
                    continue
                skipping = False
        if not skipping:
            out.append(line)
        # Track triple-quoted multiline string boundaries so literal '[' lines inside strings aren't treated as headers.
        scan = line
        pos = 0
        while pos < len(scan):
            if in_multiline_quote is not None:
                idx = scan.find(in_multiline_quote, pos)
                if idx == -1:
                    break
                if in_multiline_quote == '"""' and idx > 0 and scan[idx - 1] == '\\':
                    pos = idx + 1
                    continue
                in_multiline_quote = None
                pos = idx + 3
            else:
                ch = scan[pos]
                if ch == '#':
                    break
                if scan.startswith('"""', pos):
                    in_multiline_quote = '"""'
                    pos += 3
                elif scan.startswith("'''", pos):
                    in_multiline_quote = "'''"
                    pos += 3
                elif ch == '"':
                    pos += 1
                    while pos < len(scan):
                        if scan[pos] == '\\':
                            pos += 2
                            continue
                        if scan[pos] == '"':
                            pos += 1
                            break
                        pos += 1
                elif ch == "'":
                    end = scan.find("'", pos + 1)
                    pos = (end + 1) if end != -1 else len(scan)
                else:
                    pos += 1

    cleaned = ''.join(out).rstrip()
    return (cleaned + '\n') if cleaned else ''


def _merge_codex_toml(
    path: Path,
    command: str,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    remove: bool = False,
) -> dict:
    existing = path.read_text(encoding='utf8') if path.is_file() else ''
    if remove and not existing:
        return {'path': str(path), 'changed': False}

    stripped = _strip_toml_section(existing, 'mcp_servers.aetherhub')
    if remove:
        if stripped == (existing.rstrip() + '\n' if existing.strip() else ''):
            return {'path': str(path), 'changed': False}
        if stripped.strip():
            tomllib.loads(stripped)
        _backup_if_exists(path)
        _atomic_write_text(path, stripped)
        return {'path': str(path), 'changed': True}

    args_toml = ', '.join(json.dumps(a, ensure_ascii=False) for a in args)
    block = (
        '[mcp_servers.aetherhub]\n'
        f'command = {json.dumps(command, ensure_ascii=False)}\n'
        f'args = [{args_toml}]\n'
    )
    if env:
        env_lines = [f'{k} = {json.dumps(str(v), ensure_ascii=False)}' for k, v in sorted(env.items())]
        block += '\n[mcp_servers.aetherhub.env]\n' + '\n'.join(env_lines) + '\n'
    next_text = (stripped.rstrip() + '\n\n' + block) if stripped.strip() else block
    # Strict validation before touching the user's config.toml
    parsed = tomllib.loads(next_text)
    if (parsed.get('mcp_servers') or {}).get('aetherhub', {}).get('command') != command:
        raise RuntimeError('Generated Codex TOML failed verification.')
    if next_text == existing:
        return {'path': str(path), 'changed': False}
    _backup_if_exists(path)
    _atomic_write_text(path, next_text)
    return {'path': str(path), 'changed': True}


def _install_skill_file(target_dir: Path, skill_md: str) -> str:
    dest = target_dir / 'aetherhub' / 'SKILL.md'
    _atomic_write_text(dest, skill_md)
    return str(dest)


def _remove_dir_if_exists(path: Path) -> bool:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        return True
    return False


def _detect_installed_agents(home: Path) -> list[str]:
    found: list[str] = []
    if (home / '.gemini' / 'config').is_dir():
        found.append('antigravity')
    if (home / '.claude.json').is_file() or (home / '.claude').is_dir():
        found.append('claude')
    if (home / '.codex').is_dir():
        found.append('codex')
    if (home / '.cursor').is_dir():
        found.append('cursor')
    found.append('skills')
    return found


def install_agent(
    target: str,
    *,
    url: str = 'http://127.0.0.1:18090',
    home: Path | None = None,
    executable: str | Path | None = None,
    code_root: Path | None = None,
    which_fn=None,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Install AetherHub MCP + SKILL.md (or Antigravity plugin) for one or all local coding agents."""
    user_home = Path(home).expanduser() if home is not None else Path.home()
    clean_url = mcp_server.validate_loopback_url(url)
    command, args = resolve_mcp_command(
        clean_url,
        executable=executable,
        code_root=code_root,
        which_fn=which_fn,
        env=env,
    )
    mcp_env = resolve_mcp_env(executable=executable, home=user_home, env=env)
    skill_md = load_skill_markdown()
    logo_svg = load_logo_svg()

    raw_target = (target or 'all').strip().lower()
    if raw_target == 'all':
        targets = _detect_installed_agents(user_home)
    elif raw_target in SUPPORTED_AGENTS:
        targets = [raw_target]
    else:
        raise ValueError(f'Unknown agent target: {target!r}. Choose from: {", ".join(SUPPORTED_AGENTS)}, all')

    results: dict[str, dict] = {}
    universal_skill = _install_skill_file(user_home / '.agents' / 'skills', skill_md)

    for agent in targets:
        if agent == 'antigravity':
            plugin_dir = user_home / '.gemini' / 'config' / 'plugins' / 'aetherhub'
            plugin_manifest = {
                'name': 'aetherhub',
                'displayName': 'AetherHub',
                'version': aetherhub_paths.APP_VERSION,
                'description': (
                    'Orchestrate local GPUs (CUDA/ROCm/Apple Silicon Metal), SSH hosts, and free/paid '
                    'cloud GPUs (ModelScope 192G/24G, Radeon Cloud 48G, Kaggle Dual T4, Colab) via local MCP.'
                ),
                'logo': 'assets/logo.svg',
                'author': {'name': 'mingzi206', 'url': 'https://github.com/mingzi206-gh/AetherHub'},
                'homepage': 'https://github.com/mingzi206-gh/AetherHub',
                'repository': 'https://github.com/mingzi206-gh/AetherHub',
                'suggestedPrompts': [
                    'Check my local and free cloud GPU quotas in AetherHub',
                    'Find the best free cloud GPU for Qwen3.5 9B and deploy it',
                    'Run a summary of logs/pytest.txt on my deployed AetherHub model',
                ],
            }
            _atomic_write_text(
                plugin_dir / 'plugin.json',
                json.dumps(plugin_manifest, ensure_ascii=False, indent=2) + '\n',
            )
            ag_server_cfg: dict = {'command': command, 'args': args}
            if mcp_env:
                ag_server_cfg['env'] = dict(mcp_env)
            _atomic_write_text(
                plugin_dir / 'mcp_config.json',
                json.dumps({'mcpServers': {'aetherhub': ag_server_cfg}}, ensure_ascii=False, indent=2) + '\n',
            )
            _atomic_write_text(plugin_dir / 'assets' / 'logo.svg', logo_svg)
            plugin_skill = _install_skill_file(plugin_dir / 'skills', skill_md)
            results['antigravity'] = {
                'installed': True,
                'plugin_dir': str(plugin_dir),
                'skill': plugin_skill,
                'note': 'Open Antigravity Customizations/Plugins to enable the AetherHub plugin if newly added.',
            }
        elif agent == 'claude':
            mcp_res = _merge_json_mcp_server(user_home / '.claude.json', command, args, env=mcp_env)
            skill_path = _install_skill_file(user_home / '.claude' / 'skills', skill_md)
            results['claude'] = {'installed': True, 'mcp': mcp_res, 'skill': skill_path}
        elif agent == 'codex':
            mcp_res = _merge_codex_toml(user_home / '.codex' / 'config.toml', command, args, env=mcp_env)
            skill_path = _install_skill_file(user_home / '.codex' / 'skills', skill_md)
            results['codex'] = {'installed': True, 'mcp': mcp_res, 'skill': skill_path}
        elif agent == 'cursor':
            mcp_res = _merge_json_mcp_server(user_home / '.cursor' / 'mcp.json', command, args, env=mcp_env)
            results['cursor'] = {'installed': True, 'mcp': mcp_res, 'skill': universal_skill}
        elif agent == 'skills':
            results['skills'] = {'installed': True, 'skill': universal_skill}

    return {
        'ok': True,
        'url': clean_url,
        'mcp_command': command,
        'mcp_args': args,
        'mcp_env': mcp_env,
        'universal_skill': universal_skill,
        'targets': results,
    }


def uninstall_agent(target: str, *, home: Path | None = None) -> dict:
    """Cleanly remove AetherHub MCP registrations and skills without touching user settings."""
    user_home = Path(home).expanduser() if home is not None else Path.home()
    raw_target = (target or 'all').strip().lower()
    if raw_target == 'all':
        targets = list(SUPPORTED_AGENTS)
    elif raw_target in SUPPORTED_AGENTS:
        targets = [raw_target]
    else:
        raise ValueError(f'Unknown agent target: {target!r}. Choose from: {", ".join(SUPPORTED_AGENTS)}, all')

    results: dict[str, dict] = {}
    for agent in targets:
        if agent == 'antigravity':
            removed = _remove_dir_if_exists(user_home / '.gemini' / 'config' / 'plugins' / 'aetherhub')
            results['antigravity'] = {'removed': removed}
        elif agent == 'claude':
            mcp_res = _merge_json_mcp_server(user_home / '.claude.json', '', [], remove=True)
            skill_removed = _remove_dir_if_exists(user_home / '.claude' / 'skills' / 'aetherhub')
            results['claude'] = {'mcp_removed': mcp_res['changed'], 'skill_removed': skill_removed}
        elif agent == 'codex':
            mcp_res = _merge_codex_toml(user_home / '.codex' / 'config.toml', '', [], remove=True)
            skill_removed = _remove_dir_if_exists(user_home / '.codex' / 'skills' / 'aetherhub')
            results['codex'] = {'mcp_removed': mcp_res['changed'], 'skill_removed': skill_removed}
        elif agent == 'cursor':
            mcp_res = _merge_json_mcp_server(user_home / '.cursor' / 'mcp.json', '', [], remove=True)
            results['cursor'] = {'mcp_removed': mcp_res['changed']}
        elif agent == 'skills':
            removed = _remove_dir_if_exists(user_home / '.agents' / 'skills' / 'aetherhub')
            results['skills'] = {'removed': removed}

    return {'ok': True, 'targets': results}


def agent_status(*, home: Path | None = None) -> dict:
    """Report detection and AetherHub integration status for Antigravity, Claude Code, Codex CLI, and Cursor."""
    user_home = Path(home).expanduser() if home is not None else Path.home()

    def _json_has_mcp(path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            d = json.loads(path.read_text(encoding='utf8'))
            return isinstance(d, dict) and isinstance(d.get('mcpServers'), dict) and 'aetherhub' in d['mcpServers']
        except Exception:
            return False

    def _toml_has_mcp(path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            d = tomllib.loads(path.read_text(encoding='utf8'))
            return isinstance(d.get('mcp_servers'), dict) and 'aetherhub' in d['mcp_servers']
        except Exception:
            return False

    ag_plugin = user_home / '.gemini' / 'config' / 'plugins' / 'aetherhub'
    return {
        'antigravity': {
            'detected': (user_home / '.gemini' / 'config').is_dir(),
            'plugin_installed': (ag_plugin / 'plugin.json').is_file() and (ag_plugin / 'mcp_config.json').is_file(),
            'skill_installed': (ag_plugin / 'skills' / 'aetherhub' / 'SKILL.md').is_file(),
        },
        'claude': {
            'detected': (user_home / '.claude.json').is_file() or (user_home / '.claude').is_dir() or bool(shutil.which('claude')),
            'mcp_installed': _json_has_mcp(user_home / '.claude.json'),
            'skill_installed': (user_home / '.claude' / 'skills' / 'aetherhub' / 'SKILL.md').is_file(),
        },
        'codex': {
            'detected': (user_home / '.codex').is_dir() or bool(shutil.which('codex')),
            'mcp_installed': _toml_has_mcp(user_home / '.codex' / 'config.toml'),
            'skill_installed': (user_home / '.codex' / 'skills' / 'aetherhub' / 'SKILL.md').is_file(),
        },
        'cursor': {
            'detected': (user_home / '.cursor').is_dir(),
            'mcp_installed': _json_has_mcp(user_home / '.cursor' / 'mcp.json'),
            'skill_installed': (user_home / '.agents' / 'skills' / 'aetherhub' / 'SKILL.md').is_file(),
        },
        'universal_skill': {
            'installed': (user_home / '.agents' / 'skills' / 'aetherhub' / 'SKILL.md').is_file(),
            'path': str(user_home / '.agents' / 'skills' / 'aetherhub' / 'SKILL.md'),
        },
    }


def _find_cli_binary(name: str) -> str | None:
    if os.name == 'nt':
        for suffix in ('.exe', '.cmd', '.bat', ''):
            found = shutil.which(name + suffix)
            if found:
                return found
        return None
    return shutil.which(name)


def build_agent_launch_spec(
    agent: str,
    *,
    url: str = 'http://127.0.0.1:18090',
    model: str = '',
    fast_model: str = '',
    extra_args: list[str] | None = None,
    skip_tool_check: bool = False,
    client: mcp_server.AetherHubClient | None = None,
    which_fn=_find_cli_binary,
) -> dict:
    """Resolve live model, run optional 2s tool probe, and build in-memory env + argv for claude/codex."""
    tool = (agent or '').strip().lower()
    if tool not in {'claude', 'codex'}:
        raise ValueError(f'Unsupported coding CLI: {agent!r}. Use "claude" or "codex".')

    clean_url = mcp_server.validate_loopback_url(url)
    api = client or mcp_server.AetherHubClient(clean_url, auto_start=True)
    state = api.get('/api/state')
    gw = state.get('gateway') or {}
    creds = api.post('/api/gateway/key', {})
    gw_key = str(creds.get('api_key') or creds.get('gateway_key') or gw.get('api_key') or '').strip()
    if not gw_key:
        raise RuntimeError('AetherHub gateway key is unavailable from /api/gateway/key.')

    models = gw.get('models') or []
    aliases = gw.get('aliases') or {}
    gw_settings = gw.get('settings') or {}

    chosen_model = ''
    chosen_service_id = ''
    req_model = str(model or '').strip()
    if req_model:
        if req_model in aliases:
            chosen_model = req_model
        else:
            for m in models:
                mid = str(m.get('model') or m.get('id') or '')
                sid = str(m.get('service_id') or m.get('id') or '')
                if req_model in {mid, sid}:
                    chosen_model = mid or req_model
                    chosen_service_id = sid
                    break
            if not chosen_model:
                chosen_model = req_model
    else:
        ready = next((m for m in models if m.get('healthy') is not False and m.get('ready') is not False), None)
        pick = ready or (models[0] if models else None)
        pick_mid = str((pick or {}).get('model') or (pick or {}).get('id') or '')
        if not pick_mid:
            raise RuntimeError(
                'No live text model is deployed in AetherHub yet. '
                'Deploy a model first in the UI or via `aetherhub_deploy`.'
            )
        chosen_model = pick_mid
        chosen_service_id = str((pick or {}).get('service_id') or (pick or {}).get('id') or '')

    tool_probe = None
    if not skip_tool_check and chosen_service_id:
        try:
            tool_probe = api.post('/api/services/test-tools', {'service_id': chosen_service_id})
        except Exception as exc:
            tool_probe = {'supported': False, 'error': str(exc)}

    binary = which_fn(tool)
    if not binary:
        raise FileNotFoundError(
            f'`{tool}` executable not found in PATH. Install {tool} first, then re-run `aetherhub run {tool}`.'
        )

    pass_args = list(extra_args or [])
    env_overrides: dict[str, str] = {}
    env_unset: list[str] = []
    if tool == 'claude':
        resolved_fast = str(fast_model or gw_settings.get('fallback_fast') or chosen_model).strip()
        env_overrides = {
            'ANTHROPIC_BASE_URL': clean_url,
            'ANTHROPIC_AUTH_TOKEN': gw_key,
            'ANTHROPIC_MODEL': chosen_model,
            'ANTHROPIC_SMALL_FAST_MODEL': resolved_fast,
        }
        env_unset = ['ANTHROPIC_API_KEY']
        argv = [binary, *pass_args]
    else:
        env_overrides = {
            'AETHERHUB_API_KEY': gw_key,
        }
        v1_base = f'{clean_url}/v1'
        argv = [
            binary,
            '-c', 'model_provider="aetherhub"',
            '-c', f'model={json.dumps(chosen_model)}',
            '-c', 'model_providers.aetherhub.name="AetherHub"',
            '-c', f'model_providers.aetherhub.base_url={json.dumps(v1_base)}',
            '-c', 'model_providers.aetherhub.env_key="AETHERHUB_API_KEY"',
            '-c', 'model_providers.aetherhub.wire_api="responses"',
            *pass_args,
        ]

    return {
        'agent': tool,
        'model': chosen_model,
        'service_id': chosen_service_id,
        'gateway_url': clean_url,
        'argv': argv,
        'env_overrides': env_overrides,
        'env_unset': env_unset,
        'tool_probe': tool_probe,
    }


def run_coding_agent(
    agent: str,
    *,
    url: str = 'http://127.0.0.1:18090',
    model: str = '',
    fast_model: str = '',
    extra_args: list[str] | None = None,
    skip_tool_check: bool = False,
    dry_run: bool = False,
) -> int:
    """Launch `claude` or `codex` connected directly to AetherHub with zero disk secret leakage."""
    spec = build_agent_launch_spec(
        agent,
        url=url,
        model=model,
        fast_model=fast_model,
        extra_args=extra_args,
        skip_tool_check=skip_tool_check,
    )
    probe = spec.get('tool_probe')
    if isinstance(probe, dict):
        if probe.get('supported'):
            print(f"[AetherHub] Model `{spec['model']}` passed 2s Tool Calling check.", file=sys.stderr)
        else:
            print(
                f"[AetherHub] WARNING: `{spec['model']}` did not pass Tool Calling probe "
                f"({probe.get('error') or probe.get('detail') or 'unsupported'}). Proceeding anyway.",
                file=sys.stderr,
            )

    if dry_run:
        redacted_env = {
            k: ('[REDACTED]' if ('TOKEN' in k or 'KEY' in k) else v)
            for k, v in spec['env_overrides'].items()
        }
        print(json.dumps({
            'agent': spec['agent'],
            'model': spec['model'],
            'gateway_url': spec['gateway_url'],
            'argv': spec['argv'],
            'env': redacted_env,
            'env_unset': list(spec.get('env_unset') or []),
            'tool_probe': probe,
        }, ensure_ascii=False, indent=2))
        return 0

    child_env = os.environ.copy()
    for unset_key in spec.get('env_unset') or ():
        child_env.pop(unset_key, None)
    if spec['agent'] == 'claude':
        child_env.pop('ANTHROPIC_API_KEY', None)
    child_env.update(spec['env_overrides'])
    print(f"[AetherHub] Launching {spec['agent']} -> {spec['model']} ({spec['gateway_url']})", file=sys.stderr)
    res = subprocess.run(spec['argv'], env=child_env, check=False)
    return int(res.returncode)
