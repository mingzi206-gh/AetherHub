"""Cloud and local compute platform adapters (Local GPU, SSH, ModelScope, Kaggle, Radeon, Colab).

Uses PEP 562 lazy attribute loading so lightweight stdlib-only submodules such as
`compute.proxy` can be imported inside minimal isolated venvs (e.g. `colab-replica/.venv`)
without pulling in optional host dependencies like `psutil` or `requests`.
"""
import importlib

_LAZY_EXPORTS = {
    'stop_colab_service': '.colab',
    'initial_kernel_state': '.kaggle',
    'kaggle_api': '.kaggle',
    'kaggle_service_source': '.kaggle',
    'kernel_state': '.kaggle',
    'parse_endpoint': '.kaggle',
    'prepare_kaggle': '.kaggle',
    'pushed_kernel_ref': '.kaggle',
    'stop_kaggle': '.kaggle',
    'deploy_local': '.local',
    'detect_gpus': '.local',
    'inspect_local': '.local',
    'probe_llama': '.local',
    'probe_ollama': '.local',
    'runtime_settings': '.local',
    'stop_local_service': '.local',
    'import_modelscope_login': '.modelscope',
    'interactive_modelscope_login': '.modelscope',
    'load_image_core': '.modelscope',
    'modelscope_gateway': '.modelscope',
    'modelscope_target': '.modelscope',
    'release_modelscope_instance': '.modelscope',
    'remote_stop_code': '.modelscope',
    'secret_store': '.modelscope',
    'stop_modelscope_service': '.modelscope',
    'import_radeon_login': '.radeon',
    'interactive_radeon_login': '.radeon',
    'radeon_notebook': '.radeon',
    'recover_radeon_language': '.radeon',
    'stop_radeon_service': '.radeon',
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
