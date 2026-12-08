from functools import lru_cache
import numpy as np
import jax.numpy as jnp
from jax.numpy import swapaxes, moveaxis, transpose, asarray, where, tensordot
from interpax import Interpolator1D, CubicSpline
from jax import vmap

"""
JAX-compatible special functions
Syntax chosen such as it matches scipy
"""

def legendre(n): 
    """From Mathematica"""
    match n:
        case 0: return lambda x: x**0.
        case 1: return lambda x: x
        case 2: return lambda x: (-1 + 3*x**2)/2.
        case 3: return lambda x: (-3*x + 5*x**3)/2.
        case 4: return lambda x: (3 - 30*x**2 + 35*x**4)/8.
        case 5: return lambda x: (15*x - 70*x**3 + 63*x**5)/8.
        case 6: return lambda x: (-5 + 105*x**2 - 315*x**4 + 231*x**6)/16.
        case 7: return lambda x: (-35*x + 315*x**3 - 693*x**5 + 429*x**7)/16.
        case 8: return lambda x: (35 - 1260*x**2 + 6930*x**4 - 12012*x**6 + 6435*x**8)/128.
        case _: raise Exception('Legendre of order >= %s not implemented' % n)


def _static(a):
    """float64 NumPy copy of a concrete array, None for a tracer"""
    try: return np.asarray(a, dtype=np.float64)
    except Exception: return None

@lru_cache(maxsize=256)
def _nak_slopes(xb):
    """(n, n) float64 map from the knot values to the knot slopes of scipy's not-a-knot cubic spline (n = 2: line, n = 3: parabola, as scipy)"""
    x = np.frombuffer(xb); n, dx = len(x), np.diff(x)
    if n < 4: return np.polynomial.polynomial.polyvander(x, n - 1)[:, :-1] * np.arange(1, n) @ np.linalg.inv(np.polynomial.polynomial.polyvander(x, n - 1))[1:]
    S = (np.eye(n, k=1) - np.eye(n))[:-1] / dx[:, None] # secant slopes (n-1, n)
    A, R = np.zeros((n, n)), np.zeros((n, n))
    for i in range(1, n - 1): A[i, i-1:i+2], R[i] = (dx[i], 2 * (dx[i-1] + dx[i]), dx[i-1]), 3 * (dx[i] * S[i-1] + dx[i-1] * S[i])
    d = dx[0] + dx[1]; A[0, :2], R[0] = (dx[1], d), ((dx[0] + 2 * d) * dx[1] * S[0] + dx[0]**2 * S[1]) / d
    d = dx[-1] + dx[-2]; A[-1, -2:], R[-1] = (d, dx[-2]), (dx[-1]**2 * S[-2] + (2 * d + dx[-1]) * dx[-2] * S[-1]) / d
    return np.linalg.solve(A, R)

def _hermite(x, xq, xp):
    """Interval index i and cubic Hermite weights (h00, h10 h, h01, h11 h) of the queries xq (end intervals extended)"""
    i = xp.clip(xp.searchsorted(x, xq, side='right', **({} if xp is np else dict(method='compare_all'))) - 1, 0, len(x) - 2); h = x[i + 1] - x[i]; t = (xq - x[i]) / h # compare_all: no while loop
    return i, ((1 + 2 * t) * (1 - t)**2, t * (1 - t)**2 * h, t**2 * (3 - 2 * t), t**2 * (t - 1) * h)

@lru_cache(maxsize=256)
def _nak_matrix(xb, xqb):
    """(S, n) float64 not-a-knot interpolation matrix from knots x to queries xq"""
    x, xq = np.frombuffer(xb), np.frombuffer(xqb); D, E = _nak_slopes(xb), np.eye(len(x))
    i, (a, b, c, d) = _hermite(x, xq, np)
    return a[:, None] * E[i] + b[:, None] * D[i] + c[:, None] * E[i + 1] + d[:, None] * D[i + 1]

class NotAKnot:
    """Not-a-knot cubic spline along axis 0, as scipy's interp1d(kind='cubic'): queries (S,) -> (S, ...); extrap: True, False (NaN outside) or (low, high) fill values.
    Concrete knots (created outside jit: jnp.asarray inside jit gives a tracer): slopes from a precomputed float64 matrix, and one matrix when the queries
    are concrete too, so no linear solve, loop or host callback at run time (interpax's CubicSpline solves with lineax, whose equinox error check is a host
    callback that serialises GPU batches and is rejected on Apple GPUs); traced knots: interpax."""
    def __init__(self, x, f, extrap=True):
        self.x, self.f, self.extrap, self.xn = asarray(x), f, extrap, _static(x)
        self.s = CubicSpline(x, f, axis=0, bc_type='not-a-knot', extrapolate=True, check=False) if self.xn is None else None
    def __call__(self, xq):
        if self.s is not None: y = self.s(xq)
        else:
            xqn = _static(xq)
            if xqn is not None: y = tensordot(asarray(_nak_matrix(self.xn.tobytes(), xqn.tobytes()), dtype=self.f.dtype), self.f, axes=1)
            else:
                f, m = self.f, tensordot(asarray(_nak_slopes(self.xn.tobytes()), dtype=self.f.dtype), self.f, axes=1)
                i, w = _hermite(self.x, xq, jnp); w = [wj.reshape((-1,) + (1,) * (f.ndim - 1)) for wj in w]
                y = w[0] * f[i] + w[1] * m[i] + w[2] * f[i + 1] + w[3] * m[i + 1]
        if self.extrap is True: return y
        lo, hi = self.extrap if isinstance(self.extrap, tuple) else (float('nan'), float('nan'))
        sh = (-1,) + (1,) * (y.ndim - 1)
        return where((xq < self.x[0]).reshape(sh), lo, where((xq > self.x[-1]).reshape(sh), hi, y))

class Interpolator1D_():
    def __init__(self, *args, interp_axis=0, **kwargs):
        self.interp_axis = interp_axis
        self.I1D = NotAKnot(*args, extrap=kwargs.get('extrap', True)) if kwargs.get('method') == 'cubic' else Interpolator1D(*args, **kwargs) # scipy's 'cubic' is the not-a-knot spline (interpax 'cubic' is a local C1 spline)

        # Initialize vmap_call without a specific configuration
        self.vmap_call = None

    def __call__(self, new_x):
        # Check if new_x is 1D
        
        if new_x.ndim == 1:
            # Directly call the interpolator for 1D array
            result = self.I1D.__call__(new_x)
            return swapaxes(result, 0, self.interp_axis)
        else:
            #check that there are only two dimensions and if not raaise not implmented error 
            if new_x.ndim != 2:
                print(new_x.ndim)
                raise Exception('Interpolation for arrays with more than 2 dimensions not implemented yet...')
            # Determine the position of the interpolation axis in new_x
            interp_axis_pos = self.interp_axis if self.interp_axis >= 0 else new_x.ndim + self.interp_axis

            # Move the interpolation axis to the first position for vmap
            new_x_moved = moveaxis(new_x, interp_axis_pos, 0)

            # Apply vmap to interpolate across the moved axis
            vmap_interp = vmap(self.I1D, in_axes=0, out_axes=0)

            # Apply vmap to the moved array
            result = vmap_interp(new_x_moved)

            return transpose(result)


class Interpolator1D_():
    def __init__(self, *args, interp_axis=0, **kwargs):
        self.interp_axis = interp_axis
        self.I1D = NotAKnot(*args, extrap=kwargs.get('extrap', True)) if kwargs.get('method') == 'cubic' else Interpolator1D(*args, **kwargs) # scipy's 'cubic' is the not-a-knot spline (interpax 'cubic' is a local C1 spline)

        # Initialize vmap_call without a specific configuration
        self.vmap_call = None

    def __call__(self, new_x):
        # Check if new_x is 1D
        
        if new_x.ndim == 1:
            # Directly call the interpolator for 1D array
            return self.get_1D(new_x)
        elif new_x.ndim == 2:
            return self.get_2D(new_x)
        elif new_x.ndim == 3:
            return self.get_3D(new_x)
        else:
            raise Exception('wrong dimension')

    def get_1D(self,new_x):
        result = self.I1D.__call__(new_x)
        return swapaxes(result, 0, self.interp_axis)

    def get_2D(self,new_x):
        interp_axis_pos = self.interp_axis if self.interp_axis >= 0 else new_x.ndim + self.interp_axis

        # Move the interpolation axis to the first position for vmap
        new_x_moved = moveaxis(new_x, interp_axis_pos, 0)

        # Apply vmap to interpolate across the moved axis
        vmap_interp = vmap(self.I1D, in_axes=0, out_axes=0)

        # Apply vmap to the moved array
        result = vmap_interp(new_x_moved)

        return transpose(result)
        
    def get_3D(self,new_x):
        temp = new_x.reshape(-1)
        return transpose(self.I1D.__call__(temp).reshape(new_x.shape),(0,1,2))


def interp1d(x, f, axis=0, kind='cubic', bounds_error=False, fill_value='extrapolate'):
    """JAX-compatible interpolation function."""

    if bounds_error == True:
        extrap = False
    else:
        if fill_value == 'extrapolate':
            extrap = True
        elif isinstance(fill_value, (int, float)):
            extrap = (fill_value, fill_value)
        else:
            raise Exception('No support for fill_value = %s' % fill_value)

    if axis != 0:
        f_ = swapaxes(f, 0, axis)
    else:
        f_ = 1. * f

    return Interpolator1D_(x, f_, method=kind, extrap=extrap, interp_axis=axis)






