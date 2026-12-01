# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

import ctypes

from ._lib import lib
from .error import configure_status_function
from .cuda_minimizer import CudaMinimizer

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_abnr_minimizer_create,
        [ctypes.POINTER(ctypes.c_void_p)],
        "CudaABNRMinimizer construction",
    )

    lib().apo_cuda_abnr_minimizer_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_cuda_abnr_minimizer_destroy.restype = None

    configure_status_function(
        lib().apo_cuda_abnr_minimizer_as_cuda_minimizer,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        "CudaABNRMinimizer base-minimizer conversion",
    )

    _prototypes_initialized = True

    return


class CudaABNRMinimizer(CudaMinimizer):
    """
    @brief Minimizes the energy by the adopted basis Newton-Raphson method.

    Each cycle takes a Newton-Raphson step in the subspace spanned by up to
    five stored earlier points, with second derivatives estimated from the
    changes of the gradient, plus a steepest-descent step along the residual
    gradient, or a steepest-descent step alone when the subspace cannot be
    used. A trial point is accepted when its energy is at most 0.1 kcal/mol
    above the current one; rejected points are stored too, ahead of the first
    stored point of higher energy.
    The minimization stops on the gradient, step, or energy tolerance, which
    accept equality, after `num_steps` cycles, after more than 100 evaluations
    without an accepted point, or when a steepest-descent step has zero length.
    The method's own parameters cannot be changed.

    The wrapper owns the concrete C handle and exposes its borrowed
    base-minimizer view as `minimizer_handle`.

    @anchor python_cuda_abnr_minimizer
    @see cuda_minimizers
    """

    _destroy_function_name = "apo_cuda_abnr_minimizer_destroy"

    def __init__(self) -> None:
        """
        @brief Constructs a Python-owned ABNR minimizer.

        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` or
        `APO_STATUS_RUNTIME_ERROR`.
        @throws RuntimeError If a successful native call produces a `NULL`
        concrete or base-view handle.
        """
        _initialize_prototypes()
        super().__init__()

        handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_abnr_minimizer_create(ctypes.byref(handle))

        if handle.value is None:
            raise RuntimeError(
                "apo_cuda_abnr_minimizer_create returned success but produced a NULL handle"
            )

        self._handle = handle

        minimizer_handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_abnr_minimizer_as_cuda_minimizer(
            ctypes.byref(minimizer_handle), self.handle
        )

        if minimizer_handle.value is None:
            raise RuntimeError(
                "apo_cuda_abnr_minimizer_as_cuda_minimizer returned success but produced a NULL handle"
            )

        self._minimizer_handle = minimizer_handle

        return
