"""JAX interp1d(kind='cubic') against scipy's not-a-knot spline: static and traced knots and queries, axes, fill values, float32, and no loop or host callback in the compiled graph."""
import numpy as np
import pytest
from scipy.interpolate import interp1d as scipy_interp1d, CubicSpline

jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from fftlog.jax_special import interp1d

rng = np.random.default_rng(0)
XQ = np.linspace(-0.2, 3.3, 401) # extrapolates on both sides

def data(n, shape=(3, 2), axis=0):
    x = np.sort(rng.uniform(0.01, 3., n)); f = np.moveaxis(rng.normal(size=(n, *shape)), 0, axis)
    return x, f

def rel(a, b): return np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b))

@pytest.mark.parametrize('n', [2, 3, 4, 5, 12, 64, 256])
@pytest.mark.parametrize('axis', [0, 1])
def test_matches_scipy(n, axis):
    x, f = data(n, axis=axis) # scipy's interp1d needs n >= 4; CubicSpline gives the line (n = 2) and the parabola (n = 3)
    ref = scipy_interp1d(x, f, kind='cubic', axis=axis, fill_value='extrapolate')(XQ) if n >= 4 else CubicSpline(x, f, axis=axis, bc_type='not-a-knot')(XQ)
    xj = jnp.asarray(x) # knots built outside jit stay concrete (inside jit, jnp.asarray gives a tracer: interpax path)
    cases = {'static': interp1d(xj, jnp.asarray(f), axis=axis)(jnp.asarray(XQ)),
             'traced queries': jax.jit(lambda q, g: interp1d(xj, g, axis=axis)(q))(jnp.asarray(XQ), jnp.asarray(f)),
             } # traced knots fall back to interpax, whose not-a-knot needs n >= 4
    if n >= 4: cases['traced knots'] = jax.jit(lambda xx, q, g: interp1d(xx, g, axis=axis)(q))(jnp.asarray(x), jnp.asarray(XQ), jnp.asarray(f))
    for name, y in cases.items(): assert rel(y, ref) < 1e-10, name # random knots: up to ~1e-12 from the conditioning

def test_static_path_is_exact_on_cubics():
    """A cubic polynomial is reproduced exactly, inside and outside the knots (not-a-knot)"""
    x = np.sort(rng.uniform(0., 2., 20)); p = lambda t: 1. - 2. * t + 0.5 * t**2 + 0.3 * t**3
    assert rel(interp1d(jnp.asarray(x), jnp.asarray(p(x)))(jnp.asarray(XQ)), p(XQ)) < 1e-10

def test_fill_values():
    x, f = data(10, shape=(2,)); inside = (XQ >= x[0]) & (XQ <= x[-1])
    ref = scipy_interp1d(x, f, kind='cubic', axis=0, bounds_error=False, fill_value=-1.)(XQ)
    y = np.asarray(interp1d(jnp.asarray(x), jnp.asarray(f), fill_value=-1.)(jnp.asarray(XQ)))
    assert rel(y, ref) < 1e-10
    y = np.asarray(interp1d(jnp.asarray(x), jnp.asarray(f), bounds_error=True)(jnp.asarray(XQ)))
    assert np.isnan(y[~inside]).all() and np.isfinite(y[inside]).all()

def test_vmap_over_values():
    """Batched values (e.g. several cosmologies) give the per-element splines"""
    x, f = data(30, shape=(5,)); fb = np.stack([f, 2. * f**2, -f])
    xj, xq = jnp.asarray(x), jnp.asarray(XQ)
    y = jax.vmap(lambda g: interp1d(xj, g)(xq))(jnp.asarray(fb))
    for b in range(3): assert rel(y[b], scipy_interp1d(x, fb[b], kind='cubic', axis=0, fill_value='extrapolate')(XQ)) < 1e-10

def test_float32():
    x, f = data(64)
    y = interp1d(jnp.asarray(x, dtype=jnp.float32), jnp.asarray(f, dtype=jnp.float32))(jnp.asarray(XQ, dtype=jnp.float32))
    assert y.dtype == jnp.float32 and rel(y, scipy_interp1d(x, f, kind='cubic', axis=0, fill_value='extrapolate')(XQ)) < 5e-5 # extrapolation amplifies float32 rounding

@pytest.mark.parametrize('traced_queries', [False, True])
def test_no_loop_or_callback(traced_queries):
    """Static knots compile to dense algebra: no while loop (lineax's tridiagonal sweep) and no host callback (equinox's error check), which serialise GPU batches"""
    x, f = data(64); xj, xq = jnp.asarray(x), jnp.asarray(XQ)
    fn = (lambda q, g: interp1d(xj, g)(q)) if traced_queries else (lambda q, g: interp1d(xj, g)(xq))
    hlo = [l.split(', metadata=')[0] for l in jax.jit(fn).lower(jnp.asarray(XQ), jnp.asarray(f)).compile().as_text().splitlines()]
    assert not [l for l in hlo if ' while(' in l or 'python' in l and 'callback' in l]
