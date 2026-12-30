"""How the libraries call their compiled steps from Python, by the wrappers in matlab/<file>_wrap.f90 that MATLAB also calls.
Arrays are NumPy's in Fortran order, with the shapes of the Fortran routines. IDs and offsets count from 1."""
import ctypes
import numpy as np

library = None                          # has the wrappers. Who loads it sets it: for rrq python/_rrq_mod.py
info = object()                         # among the arguments of a wrapper: its status
told = set()


def array(dtype):
    """x in Fortran order with this shape, without a copy where it already is. None makes zeros."""
    def make(x, *shape):
        return np.zeros(shape, dtype, 'F') if x is None else np.asarray(x, dtype, 'F').reshape(shape, order='F')
    return make


f8, i4, i8, c16 = map(array, (np.float64, np.int32, np.int64, np.complex128))


def call(name, *args):
    """Every argument by its address, a Python int as a 32-bit integer. Returns the status."""
    status = np.zeros(1, np.int32)
    args = [status if a is info else np.asarray(a, np.int32 if isinstance(a, int) else None) for a in args]
    getattr(library, name+'_')(*[ctypes.c_void_p(a.ctypes.data) for a in args])
    return int(status[0])


def tell(text):
    """Print it the first time only."""
    if text not in told:
        told.add(text)
        print(text)


def step(name, what, device, *args):
    """A step says once that it is not written yet, and goes on, as in MATLAB. It stops for any other error."""
    status = -3 if device else call(name+'_wrap', *args)
    if status == -3:
        tell(f'{name}: not written yet for {what}, device {device}')
    elif status != 0:
        raise RuntimeError(f'{name}: info = {status}')
