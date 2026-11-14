is_jax_enabled = False  # Default setting
is_jax_x64 = True  # JAX precision: float64 (True) or float32 (False)

def set_jax_enabled(value: bool, x64=None):
    """x64: JAX precision (True: float64, False: float32); None keeps the current choice"""
    global is_jax_enabled, is_jax_x64
    is_jax_enabled = value
    if x64 is not None: is_jax_x64 = x64

    import importlib, fftlog.fftlog, fftlog.module, fftlog.sbt
    importlib.reload(fftlog.module)
    importlib.reload(fftlog.fftlog)
    importlib.reload(fftlog.sbt)

def get_jax_enabled():
    return is_jax_enabled

def get_jax_x64():
    return is_jax_x64