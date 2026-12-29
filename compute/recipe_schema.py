"""Declarative WebApp / Radeon Recipe schema, validation, and built-in registry."""
from dataclasses import dataclass, field


VALID_RUNTIME_KINDS = frozenset({'pih3_rocm', 'native_binary', 'comfyui_rocm', 'comfyui_colab_cuda', 'hf_space', 'diffusers_webui'})


@dataclass(frozen=True)
class WebAppRecipe:
    id: str
    space_id: str
    title: str
    runtime_kind: str
    slug: str
    local_port: int
    remote_port: int
    remote_processes: tuple[tuple[str, str], ...]
    entry_links: tuple[dict, ...]
    min_vram_gib: int = 16
    min_storage_gib: int = 20
    provider: str = 'radeon'
    platform: str = 'Radeon Cloud · 48GB'
    health_path: str = '/health'
    description: str = ''
    apt_packages: tuple[str, ...] = ()
    pip_packages: tuple[str, ...] = ()
    budget_defaults: dict = field(default_factory=dict)
    worker_script: str = ''
    server_script: str = ''

    def validate(self):
        if not self.id or not self.space_id or not self.title or not self.slug:
            raise ValueError(f'Recipe {self.id!r} missing required identifier fields')
        if self.runtime_kind not in VALID_RUNTIME_KINDS:
            raise ValueError(f'Recipe {self.id!r} has unsupported runtime_kind: {self.runtime_kind!r}')
        for name, port in (('local_port', self.local_port), ('remote_port', self.remote_port)):
            if not isinstance(port, int) or not (1024 <= port <= 65535):
                raise ValueError(f'Recipe {self.id!r} has invalid {name}: {port!r}')
        if self.min_vram_gib < 0 or self.min_storage_gib < 0:
            raise ValueError(f'Recipe {self.id!r} has negative resource requirement')
        if not self.remote_processes:
            raise ValueError(f'Recipe {self.id!r} must declare at least one remote_processes entry')
        if not self.entry_links:
            raise ValueError(f'Recipe {self.id!r} must declare at least one entry_links entry')
        for link in self.entry_links:
            if not isinstance(link, dict) or not link.get('label') or not link.get('url'):
                raise ValueError(f'Recipe {self.id!r} has invalid entry link: {link!r}')
        return self

    def to_preset_dict(self):
        self.validate()
        remote_root = f'/workspace/{self.slug}'
        base = f'http://127.0.0.1:{self.local_port}'
        return {
            'id': self.id,
            'space_id': self.space_id,
            'title': self.title,
            'runtime_kind': self.runtime_kind,
            'provider': self.provider,
            'platform': self.platform,
            'slug': self.slug,
            'local_port': self.local_port,
            'remote_port': self.remote_port,
            'remote_name': self.slug,
            'remote_root': remote_root,
            'remote_script': f'{remote_root}/terminal-relay.py',
            'remote_processes': [tuple(p) for p in self.remote_processes],
            'health_path': self.health_path,
            'bridge_base': base,
            'ui_url': self.entry_links[0]['url'],
            'entry_links': [dict(link) for link in self.entry_links],
            'min_vram_gib': self.min_vram_gib,
            'min_storage_gib': self.min_storage_gib,
            'description': self.description,
            'apt_packages': list(self.apt_packages),
            'pip_packages': list(self.pip_packages),
            'budget_defaults': dict(self.budget_defaults),
            'worker_script': self.worker_script,
            'server_script': self.server_script,
        }


BUILTIN_RECIPES: tuple[WebAppRecipe, ...] = (
    WebAppRecipe(
        id='radeon-pih3',
        space_id='Lakonik/pi-H3',
        title='Lakonik/pi-H3 · 极速生图',
        runtime_kind='pih3_rocm',
        slug='radeon-pih3',
        local_port=18190,
        remote_port=18190,
        remote_processes=(('pih3-server.pid', 'pih3-server.py'),),
        health_path='/health',
        entry_links=(
            {'label': 'Classic', 'url': 'http://127.0.0.1:18190/demo/'},
            {'label': 'Studio', 'url': 'http://127.0.0.1:18190/studio'},
            {'label': 'Workflow', 'url': 'http://127.0.0.1:18190/workflow/'},
        ),
        min_vram_gib=24,
        min_storage_gib=35,
        description='48GB Radeon INT8 ConvRot 极速文生图（2/4步 DWD & VAE，含 Classic / Studio / Workflow）。',
        pip_packages=('aiohttp',),
        server_script='pih3-server.py',
    ),
    WebAppRecipe(
        id='radeon-h3-ncnn',
        space_id='nihui/h3-ncnn-vulkan',
        title='MiniMax-H3 · ncnn Vulkan + pi-H3 加速',
        runtime_kind='native_binary',
        slug='radeon-h3-ncnn',
        local_port=18195,
        remote_port=18195,
        remote_processes=(('h3-ncnn-server.pid', 'h3-ncnn-server.py'),),
        health_path='/health',
        entry_links=(
            {'label': '视频生成界面', 'url': 'http://127.0.0.1:18195/'},
        ),
        min_vram_gib=16,
        min_storage_gib=140,
        description='MiniMax-H3 文生视频+立体声音频 / 首尾帧（ncnn Vulkan + pi-H3 2/4步 LoRA 加速，魔搭直连下载）。',
        apt_packages=('mesa-vulkan-drivers', 'vulkan-tools'),
        pip_packages=('aiohttp', 'requests'),
        budget_defaults={'vram_budget_mib': 32768, 'ram_budget_mib': 24576},
        worker_script='recipes/h3-ncnn/setup_worker.py',
        server_script='recipes/h3-ncnn/h3_ncnn_server.py',
    ),
    WebAppRecipe(
        id='radeon-h3-comfy',
        space_id='ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot',
        title='ComfyUI · MiniMax-H3 (Ultra-Heretic INT8 ConvRot)',
        runtime_kind='comfyui_rocm',
        slug='radeon-h3-comfy',
        local_port=18196,
        remote_port=18196,
        remote_processes=(('comfyui.pid', 'ComfyUI/main.py'),),
        health_path='/system_stats',
        entry_links=(
            {'label': '打开 ComfyUI', 'url': 'http://127.0.0.1:18196/'},
        ),
        min_vram_gib=32,
        min_storage_gib=72,
        description='Radeon 48GB 原生 ROCm ComfyUI：MiniMax-H3 FL2VA INT8 ConvRot + Ultra-Heretic 32B 去审查编码器 + 4步 Turbo / pi-H3 LoRA（内置 55 GiB cgroup OOM 护栏，安全红线 <= 480×832 / 832×480）。',
        apt_packages=('ffmpeg', 'aria2'),
        pip_packages=('av', 'aiohttp', 'safetensors'),
        worker_script='recipes/h3-comfy/setup_worker.py',
        server_script='ComfyUI/main.py',
    ),
    WebAppRecipe(
        id='colab-h3-comfy',
        space_id='ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot',
        title='ComfyUI · MiniMax-H3 (Ultra-Heretic · Colab A100)',
        runtime_kind='comfyui_colab_cuda',
        provider='colab-a100',
        platform='Colab · A100 (High-RAM)',
        slug='colab-h3-comfy',
        local_port=18197,
        remote_port=8188,
        remote_processes=(('comfyui.pid', 'ComfyUI/main.py'), ('cloudflared.pid', 'cloudflared')),
        health_path='/system_stats',
        entry_links=(
            {'label': '打开 ComfyUI (Colab A100)', 'url': 'http://127.0.0.1:18197/'},
        ),
        min_vram_gib=40,
        min_storage_gib=72,
        description='Google Colab Pro A100 (40/80GB CUDA + 83GB RAM) 原生 ComfyUI：MiniMax-H3 FL2VA INT8 ConvRot + Ultra-Heretic 32B 去审查编码器 + 4步 Turbo / pi-H3 LoRA，停止服务自动释放 A100 停计费。',
        pip_packages=('av', 'aiohttp', 'safetensors', 'hf_transfer'),
        worker_script='recipes/h3-comfy-colab/setup_worker.py',
        server_script='ComfyUI/main.py',
    ),
    WebAppRecipe(
        id='radeon-ideogram46',
        space_id='ideogram-ai/Ideogram-4.6-dev',
        title='Ideogram 4.6 dev · Studio 生图工作台',
        runtime_kind='diffusers_webui',
        slug='ideogram4.6',
        local_port=18205,
        remote_port=18205,
        remote_processes=(('ideogram46.pid', 'webui.py'),),
        health_path='/health',
        entry_links=(
            {'label': '打开 Ideogram Studio', 'url': 'http://127.0.0.1:18205/'},
        ),
        min_vram_gib=36,
        min_storage_gib=45,
        description='Radeon 48GB AOTriton ROCm 加速：Ideogram 4.6 dev Turbo 生图 + Qwen3-VL Magic Prompt + 4 图参考一致性，支持 /v1/images 网关直连。',
        pip_packages=('aiohttp', 'pillow'),
        server_script='recipes/ideogram46/webui.py',
    ),
)


def build_preset_registry(recipes=BUILTIN_RECIPES):
    registry = {}
    used_ports = set()
    for recipe in recipes:
        item = recipe.to_preset_dict()
        if item['id'] in registry:
            raise ValueError(f"Duplicate recipe id: {item['id']!r}")
        if item['local_port'] in used_ports:
            raise ValueError(f"Duplicate local_port {item['local_port']} in recipe {item['id']!r}")
        used_ports.add(item['local_port'])
        registry[item['id']] = item
    return registry


def validate_spec_dict(spec):
    """Validate a resolved WebApp spec dict (preset or dynamic space/diffusers)."""
    required = ('id', 'space_id', 'title', 'slug', 'local_port', 'remote_port', 'remote_root', 'bridge_base', 'ui_url')
    for key in required:
        if not spec.get(key):
            raise ValueError(f'WebApp spec missing required key: {key}')
    if not isinstance(spec['local_port'], int) or not (1024 <= spec['local_port'] <= 65535):
        raise ValueError(f"Invalid local_port: {spec['local_port']!r}")
    if not isinstance(spec['remote_port'], int) or not (1024 <= spec['remote_port'] <= 65535):
        raise ValueError(f"Invalid remote_port: {spec['remote_port']!r}")
    if not spec.get('remote_processes'):
        raise ValueError(f"WebApp spec {spec['id']!r} missing remote_processes")
    if not spec.get('entry_links'):
        raise ValueError(f"WebApp spec {spec['id']!r} missing entry_links")
    return spec
