"""Explicit owned-buffer ctypes interface to the original C++17 C ABI v1.

Build with ``python suite.py native`` before use. Set OSCILLATOR_NATIVE_LIBRARY
to an absolute library path when using a nondefault/short Windows build root.
No silent Python fallback: native results always come from the loaded library.
"""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from . import covariance


@lru_cache(maxsize=None)
def _load(path):
    lib = ct.CDLL(str(path))
    pointer = ct.POINTER(ct.c_double)
    lib.gb_abi_version.argtypes = []
    lib.gb_abi_version.restype = ct.c_int
    if lib.gb_abi_version() != 1:
        raise RuntimeError("Unsupported grey-box ABI version")
    lib.gb_transition.argtypes = [pointer, ct.c_double, ct.c_int, pointer, pointer]
    lib.gb_transition.restype = ct.c_int
    lib.gb_likelihood.argtypes = [pointer, ct.c_size_t, pointer, pointer, pointer,
        pointer, ct.c_int, pointer, pointer, pointer, pointer, ct.POINTER(ct.c_size_t)]
    lib.gb_likelihood.restype = ct.c_int
    return lib


def library():
    override = os.environ.get('OSCILLATOR_NATIVE_LIBRARY')
    if override:
        path = Path(override)
        if not path.is_absolute():
            raise ValueError('OSCILLATOR_NATIVE_LIBRARY must be absolute')
        return _load(path)
    root = Path(__file__).resolve().parents[1]/'build/native'
    for relative in ['Release/greybox.dll', 'greybox.dll', 'libgreybox.so', 'libgreybox.dylib']:
        if (root/relative).is_file():
            return _load(root/relative)
    raise FileNotFoundError('Build native kernels with python suite.py native, or set OSCILLATOR_NATIVE_LIBRARY')


def _pointer(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_double))


def _model(model):
    return np.array([model.omega, model.damping, model.forcing, model.measurement], dtype=np.float64)


def _method(method):
    if method not in ('exact', 'euler'):
        raise ValueError('method must be exact or euler')
    return int(method == 'euler')


def _check(status):
    if status == 1:
        raise ValueError('Native kernel rejected invalid input or nonfinite/invalid numerical state')
    if status:
        raise RuntimeError(f'Native kernel failed with status {status}')


def transition(model, dt, method='exact'):
    params = _model(model)
    f, q = np.empty((2, 2)), np.empty((2, 2))
    code = _method(method)
    _check(library().gb_transition(_pointer(params), float(dt), code, _pointer(f), _pointer(q)))
    return f, q


def likelihood(model, times, observations, mean, prior, method='exact'):
    # Copies prevent a concurrent caller from mutating buffers during the C call.
    t, y, m = [np.array(a, dtype=np.float64, order='C', copy=True)
               for a in (times, observations, mean)]
    p = np.array(covariance(prior), dtype=np.float64, order='C', copy=True)
    if t.ndim != 1 or not len(t) or y.shape != t.shape or m.shape != (2,):
        raise ValueError('Invalid times, observations or mean shape')
    params = _model(model)
    pred, final_m, final_p = np.empty((len(t), 2)), np.empty(2), np.empty((2, 2))
    logp, count = ct.c_double(), ct.c_size_t()
    code = _method(method)
    _check(library().gb_likelihood(_pointer(params), len(t), _pointer(t), _pointer(y),
        _pointer(m), _pointer(p), code, _pointer(pred), _pointer(final_m),
        _pointer(final_p), ct.byref(logp), ct.byref(count)))
    return {'log_likelihood': logp.value, 'observed_count': count.value,
            'predictions': pred.tolist(), 'final_mean': final_m.tolist(),
            'final_covariance': final_p.tolist()}
