"""FFTLog and spherical Bessel transforms for large-scale structure."""

from importlib import import_module

# Lazy attribute access (PEP 562): `config.set_jax_enabled` reloads the
# submodules, so names must be looked up afresh rather than bound once here.
_exports = {
    "FFTLog": "fftlog.fftlog",
    "SBT": "fftlog.sbt",
    "set_jax_enabled": "fftlog.config",
    "get_jax_enabled": "fftlog.config",
    "get_jax_x64": "fftlog.config",
}

__all__ = list(_exports)


def __getattr__(name):
    if name in _exports:
        return getattr(import_module(_exports[name]), name)
    raise AttributeError(f"module 'fftlog' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__)
