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
        lib().apo_cuda_steepest_descent_minimizer_create,
        [ctypes.POINTER(ctypes.c_void_p)],
        "CudaSteepestDescentMinimizer construction",
    )

    lib().apo_cuda_steepest_descent_minimizer_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_cuda_steepest_descent_minimizer_destroy.restype = None

    configure_status_function(
        lib().apo_cuda_steepest_descent_minimizer_as_cuda_minimizer,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        "CudaSteepestDescentMinimizer base-minimizer conversion",
    )

    _prototypes_initialized = True

    return


class CudaSteepestDescentMinimizer(CudaMinimizer):
    """
    @brief Minimizes the energy by CHARMM's steepest descent, `MINI SD`.

    Each cycle evaluates the energy and moves every free atom against its
    gradient so that the RMS displacement is the current step size. After each
    evaluation the step size is halved, and multiplied by 2.4 when the energy
    went down. The context ends at the coordinates of the lowest energy
    evaluated. From cycle 1 on, the minimization stops on the step, gradient,
    or energy tolerance, or after `num_steps` cycles; when several tests pass
    in the same cycle, the last one in that order is reported, as in CHARMM.

    The wrapper owns the concrete C handle and exposes its borrowed
    base-minimizer view as `minimizer_handle`.

    @anchor python_cuda_steepest_descent_minimizer
    @see cuda_minimizers
    """

    _destroy_function_name = "apo_cuda_steepest_descent_minimizer_destroy"

    def __init__(self) -> None:
        """
        @brief Constructs a Python-owned steepest-descent minimizer.

        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` or
        `APO_STATUS_RUNTIME_ERROR`.
        @throws RuntimeError If a successful native call produces a `NULL`
        concrete or base-view handle.
        """
        _initialize_prototypes()
        super().__init__()

        handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_steepest_descent_minimizer_create(ctypes.byref(handle))

        if handle.value is None:
            raise RuntimeError(
                "apo_cuda_steepest_descent_minimizer_create returned success but produced a NULL handle"
            )

        self._handle = handle

        minimizer_handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(
            ctypes.byref(minimizer_handle), self.handle
        )

        if minimizer_handle.value is None:
            raise RuntimeError(
                "apo_cuda_steepest_descent_minimizer_as_cuda_minimizer returned success but produced a NULL handle"
            )

        self._minimizer_handle = minimizer_handle

        return
