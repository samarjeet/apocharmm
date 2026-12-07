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
from .cuda_integrator import CudaIntegrator

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_velocity_verlet_integrator_create,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_double],
        "CudaVelocityVerletIntegrator construction",
    )

    lib().apo_cuda_velocity_verlet_integrator_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_cuda_velocity_verlet_integrator_destroy.restype = None

    configure_status_function(
        lib().apo_cuda_velocity_verlet_integrator_as_cuda_integrator,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        "CudaVelocityVerletIntegrator base-integrator conversion",
    )

    _prototypes_initialized = True

    return


class CudaVelocityVerletIntegrator(CudaIntegrator):
    """
    @brief Provides constant-energy velocity Verlet dynamics (NVE).

    The wrapper owns a concrete velocity Verlet C handle. The temperature,
    pressure, frequency, and propagation methods are inherited from
    `CudaIntegrator`. Every quantity a step reports belongs to the coordinates
    and on-step velocities the step ends with.

    @anchor python_cuda_velocity_verlet_integrator
    @see cuda_integrators
    """

    _destroy_function_name = "apo_cuda_velocity_verlet_integrator_destroy"

    def __init__(self, time_step: float) -> None:
        """
        @brief Constructs a Python-owned velocity Verlet integrator.

        @param[in] time_step Value converted to C `double`, interpreted as a
        finite positive time step in picoseconds.
        @throws TypeError If C scalar conversion fails.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT`, `APO_STATUS_CUDA_ERROR`, or
        `APO_STATUS_RUNTIME_ERROR`.
        @throws RuntimeError If a successful native call produces a `NULL`
        concrete or base-view handle.
        """
        _initialize_prototypes()
        super().__init__()

        handle: ctypes.c_void_p = ctypes.c_void_p()
        c_time_step: ctypes.c_double = ctypes.c_double(time_step)

        lib().apo_cuda_velocity_verlet_integrator_create(
            ctypes.byref(handle), c_time_step
        )

        if handle.value is None:
            raise RuntimeError(
                "apo_cuda_velocity_verlet_integrator_create returned success but produced a NULL handle"
            )

        self._handle = handle

        integrator_handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_velocity_verlet_integrator_as_cuda_integrator(
            ctypes.byref(integrator_handle), self.handle
        )

        if integrator_handle.value is None:
            raise RuntimeError(
                "apo_cuda_velocity_verlet_integrator_as_cuda_integrator returned success but produced a NULL handle"
            )

        self._integrator_handle = integrator_handle

        return
