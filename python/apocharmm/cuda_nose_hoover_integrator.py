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
from .cuda_leap_frog_integrator import CudaLeapFrogIntegrator

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_create,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_double],
        "CudaNoseHooverIntegrator construction",
    )

    lib().apo_cuda_nose_hoover_integrator_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_cuda_nose_hoover_integrator_destroy.restype = None

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_set_thermostat_mass,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaNoseHooverIntegrator.setThermostatMass(mass)",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_get_thermostat_mass,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaNoseHooverIntegrator.getThermostatMass()",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_get_thermostat_position,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaNoseHooverIntegrator.getThermostatPosition()",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_get_crystal_total_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaNoseHooverIntegrator.getCrystalTotalEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_get_crystal_potential_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaNoseHooverIntegrator.getCrystalPotentialEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_estimate_thermostat_mass,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaNoseHooverIntegrator.estimateThermostatMass()",
    )

    configure_status_function(
        lib().apo_cuda_nose_hoover_integrator_as_cuda_integrator,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        "CudaNoseHooverIntegrator base-integrator conversion",
    )

    _prototypes_initialized = True

    return


class CudaNoseHooverIntegrator(CudaLeapFrogIntegrator):
    """
    @brief Provides deterministic Nose-Hoover temperature control.

    The wrapper owns a concrete Nose-Hoover C handle and inherits context,
    restart, subscription, propagation, temperature, pressure, and closure
    behavior from `CudaIntegrator` through `CudaLeapFrogIntegrator`.

    @anchor python_cuda_nose_hoover_integrator
    @see cuda_integrators
    """

    _destroy_function_name = "apo_cuda_nose_hoover_integrator_destroy"

    def __init__(self, time_step: float) -> None:
        """
        @brief Constructs a Python-owned Nose-Hoover integrator.

        @param[in] time_step Value accepted by `ctypes.c_double`, interpreted as
        a finite positive time step in picoseconds.
        @throws TypeError If conversion to a C `double` fails.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT`, `APO_STATUS_CUDA_ERROR`, or
        `APO_STATUS_RUNTIME_ERROR` if construction fails.
        @throws RuntimeError If native construction or base-view conversion
        reports success but produces a `NULL` handle.
        @post The wrapper owns the concrete handle and stores a borrowed base
        view.
        """
        _initialize_prototypes()
        # The leapfrog constructor would create a leapfrog handle, and this
        # class creates its own.
        CudaIntegrator.__init__(self)

        handle: ctypes.c_void_p = ctypes.c_void_p()
        c_time_step: ctypes.c_double = ctypes.c_double(time_step)

        lib().apo_cuda_nose_hoover_integrator_create(ctypes.byref(handle), c_time_step)

        if handle.value is None:
            raise RuntimeError(
                "apo_cuda_nose_hoover_integrator_create returned success but produced a NULL handle"
            )

        self._handle = handle

        integrator_handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_nose_hoover_integrator_as_cuda_integrator(
            ctypes.byref(integrator_handle), self.handle
        )

        if integrator_handle.value is None:
            raise RuntimeError(
                "apo_cuda_nose_hoover_integrator_as_cuda_integrator returned success but produced a NULL handle"
            )

        self._integrator_handle = integrator_handle

        return

    def setThermostatMass(self, mass: float) -> None:
        """
        @brief Sets the scalar Nose-Hoover coupling mass.

        @param[in] mass Value converted to C `double`, in kcal/mol times AKMA
        time squared; 100 by default. It must be finite and non-negative; zero
        turns the coupling off.
        @return `None`.
        @throws TypeError If C scalar conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT`, `APO_STATUS_CUDA_ERROR`, or
        `APO_STATUS_RUNTIME_ERROR`.
        """
        _initialize_prototypes()

        c_mass: ctypes.c_double = ctypes.c_double(mass)

        lib().apo_cuda_nose_hoover_integrator_set_thermostat_mass(self.handle, c_mass)

        return

    def getThermostatMass(self) -> float:
        """
        @brief Returns the scalar Nose-Hoover coupling mass.

        @return A new Python `float` in kcal/mol times AKMA time squared.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the native handle, transfer, or output
        operation fails.
        """
        _initialize_prototypes()

        c_mass: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_nose_hoover_integrator_get_thermostat_mass(
            ctypes.byref(c_mass), self.handle
        )

        return float(c_mass.value)

    def getThermostatPosition(self) -> float:
        """
        @brief Returns the position of the extended variable.

        @return A new dimensionless Python `float`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_position: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_nose_hoover_integrator_get_thermostat_position(
            ctypes.byref(c_position), self.handle
        )

        return float(c_position.value)

    def getCrystalTotalEnergy(self) -> float:
        """
        @brief Returns the conserved energy of the extended system.

        @return A new Python `float` in kcal/mol: the potential and corrected
        on-step kinetic energies of the atoms plus the potential and kinetic
        energies of the heat bath, at the coordinates that the latest
        correction started from. The correction at the start of a step
        computes it when the step before computed the energies; zero before
        such a step.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_nose_hoover_integrator_get_crystal_total_energy(
            ctypes.byref(c_energy), self.handle
        )

        return float(c_energy.value)

    def getCrystalPotentialEnergy(self) -> float:
        """
        @brief Returns the potential energy of the heat bath.

        @return A new Python `float` in kcal/mol: `2 K_ref` times the position
        of the extended variable at the latest step, where `K_ref` is the
        reference kinetic energy.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_nose_hoover_integrator_get_crystal_potential_energy(
            ctypes.byref(c_energy), self.handle
        )

        return float(c_energy.value)

    def estimateThermostatMass(self) -> float:
        """
        @brief Estimates a commonly used Nose-Hoover coupling mass.

        @return A new Python `float`: `0.2` times the sum of the context atom
        masses. The coupling mass is unchanged.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment, `APO_STATUS_CUDA_ERROR` if the masses cannot
        be copied, or another documented native status.
        """
        _initialize_prototypes()

        c_mass = ctypes.c_double()

        lib().apo_cuda_nose_hoover_integrator_estimate_thermostat_mass(
            ctypes.byref(c_mass), self.handle
        )

        return float(c_mass.value)
