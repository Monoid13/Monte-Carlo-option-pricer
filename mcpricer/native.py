"""Bindings to the multithreaded C++ engine in cpp/ (loaded with ctypes).

Build it once with:

    cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build

The library is looked up in $MCPRICER_NATIVE_LIB, next to this package, and
in the repository's build/ directory.
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from .models import GBM
from .options import AsianOption, BarrierOption, EuropeanOption, LookbackOption
from .pricer import PricingResult

_LIB_NAMES = {"darwin": "libmcpricer_native.dylib", "win32": "mcpricer_native.dll"}
_BARRIERS = {"up-and-out": 0, "down-and-out": 1, "up-and-in": 2, "down-and-in": 3}
_lib = None


def _candidates():
    name = _LIB_NAMES.get(sys.platform, "libmcpricer_native.so")
    env = os.environ.get("MCPRICER_NATIVE_LIB")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    yield here / name
    for build in ("build", "build/Release", "cpp/build"):
        yield here.parent / build / name


def _load():
    global _lib
    if _lib is not None:
        return _lib
    for path in _candidates():
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            break
    else:
        raise OSError(
            "native engine not found; build it with "
            "'cmake -S cpp -B build && cmake --build build' or set MCPRICER_NATIVE_LIB"
        )
    u64 = ctypes.c_uint64
    lib.mcp_price.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_double,
        u64, ctypes.c_int, ctypes.c_int, u64, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(u64),
    ]
    lib.mcp_price.restype = ctypes.c_int
    lib.mcp_last_error.restype = ctypes.c_char_p
    lib.mcp_hardware_threads.restype = ctypes.c_uint
    _lib = lib
    return lib


def native_available() -> bool:
    try:
        _load()
    except OSError:
        return False
    return True


def hardware_threads() -> int:
    return int(_load().mcp_hardware_threads())


def _contract(option):
    """(style, barrier, barrier_type, rebate) codes for the C interface."""
    if isinstance(option, EuropeanOption):
        return 0, 0.0, 0, 0.0
    if isinstance(option, AsianOption):
        return (1 if option.average == "arithmetic" else 2), 0.0, 0, 0.0
    if isinstance(option, BarrierOption):
        return 3, option.barrier, _BARRIERS[option.barrier_type], option.rebate
    if isinstance(option, LookbackOption):
        return (5 if option.floating else 4), 0.0, 0, 0.0
    raise ValueError(f"the native engine does not price {type(option).__name__}")


def _seed(seed):
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    return int(seed) % 2**64


def price_native(model: GBM, option, n_paths=1_000_000, n_steps=252, antithetic=True,
                 seed=42, threads=0, return_timing=False):
    """Price with the C++ engine on `threads` threads (0 = all cores).

    Supports European, Asian, barrier and lookback options with antithetic
    variates. The result does not depend on the thread count. With
    return_timing=True, returns (result, seconds, threads_used).
    """
    lib = _load()
    style, barrier, barrier_type, rebate = _contract(option)
    out = (ctypes.c_double * 3)()
    meta = (ctypes.c_uint64 * 2)()
    status = lib.mcp_price(
        model.S0, model.r, model.sigma, model.q,
        style, 0 if option.kind == "call" else 1, option.K, option.T,
        barrier, barrier_type, rebate,
        n_paths, n_steps, int(antithetic), _seed(seed), threads,
        out, meta,
    )
    if status != 0:
        raise ValueError(lib.mcp_last_error().decode())
    result = PricingResult(price=out[0], std_error=out[1], n_paths=int(meta[0]))
    return (result, out[2], int(meta[1])) if return_timing else result
