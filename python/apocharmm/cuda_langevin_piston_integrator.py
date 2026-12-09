# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

from collections.abc import Sequence
import ctypes

from ._lib import lib
from ._validation import require_c_int, require_c_uint64
from .enums import CrystalType
from .error import configure_status_function
from .cuda_integrator import CudaIntegrator
from .cuda_leap_frog_integrator import CudaLeapFrogIntegrator

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_create,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_double],
        "CudaLangevinPistonIntegrator construction",
    )

    lib().apo_cuda_langevin_piston_integrator_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_cuda_langevin_piston_integrator_destroy.restype = None

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_use_nose_hoover_thermostat,
        [ctypes.c_void_p, ctypes.c_bool],
        "CudaLangevinPistonIntegrator.useNoseHooverThermostat(flag)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_thermostat_mass,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaLangevinPistonIntegrator.setThermostatMass(mass)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_reference_pressure_tensor,
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_size_t],
        "CudaLangevinPistonIntegrator.setReferencePressureTensor(pressure_tensor)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_use_constant_surface_tension,
        [ctypes.c_void_p, ctypes.c_bool],
        "CudaLangevinPistonIntegrator.useConstantSurfaceTension(flag)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_surface_tension,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaLangevinPistonIntegrator.setSurfaceTension(surface_tension)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_num_surfaces,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaLangevinPistonIntegrator.setNumSurfaces(num_surfaces)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_piston_mass,
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_size_t],
        "CudaLangevinPistonIntegrator.setPistonMass(mass)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_piston_rng_seed,
        [ctypes.c_void_p, ctypes.c_uint64],
        "CudaLangevinPistonIntegrator.setPistonRngSeed(seed)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_set_piston_friction,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaLangevinPistonIntegrator.setPistonFriction(friction)",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_using_nose_hoover_thermostat,
        [ctypes.POINTER(ctypes.c_bool), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.usingNoseHooverThermostat()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_thermostat_mass,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getThermostatMass()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_thermostat_position,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getThermostatPosition()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_reference_pressure_tensor,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getReferencePressureTensor()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_using_constant_surface_tension,
        [ctypes.POINTER(ctypes.c_bool), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.usingConstantSurfaceTension()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_surface_tension,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getSurfaceTension()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_num_surfaces,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getNumSurfaces()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_crystal_type,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getCrystalType()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_piston_mass,
        [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_void_p,
        ],
        "CudaLangevinPistonIntegrator.getPistonMass()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_piston_friction,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getPistonFriction()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_piston_rng_seed,
        [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getPistonRngSeed()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_crystal_total_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getCrystalTotalEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_crystal_potential_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getCrystalPotentialEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_get_crystal_temperature,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.getCrystalTemperature()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_estimate_thermostat_mass,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.estimateThermostatMass()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_estimate_piston_mass,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator.estimatePistonMass()",
    )

    configure_status_function(
        lib().apo_cuda_langevin_piston_integrator_as_cuda_integrator,
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        "CudaLangevinPistonIntegrator base-integrator conversion",
    )

    _prototypes_initialized = True

    return


class CudaLangevinPistonIntegrator(CudaLeapFrogIntegrator):
    """
    @brief Provides pressure-controlled Langevin-piston dynamics.

    Select a supported `CrystalType` on the `CharmmContext`, attach that
    context, then configure piston masses and friction. The wrapper owns the
    concrete piston C handle and inherits common context, propagation, restart,
    subscriber, temperature, pressure, and closure operations from
    `CudaIntegrator` through `CudaLeapFrogIntegrator`. The piston computes the
    pressure in every step and at every run start that has none.

    A compatible context crystal change is allowed between completed propagation
    calls. Then call `initialize()` before using piston state, propagating, or
    reading/writing a restart, and configure the new phase's custom new-layout
    masses if needed. Friction and scalar settings are retained; the piston
    history and the averages are reset. Until reinitialization succeeds, piston
    state access raises `ApoCharmmError` with native status
    `APO_STATUS_NOT_INITIALIZED`; `getCrystalType()` still returns the context's
    current selection. Reinitialization preserves the completed-step counter
    and, for an unchanged type, the configured masses and friction, while
    rebuilding integration history and RNG state. Every initialization puts the
    heat bath at rest.

    Nose-Hoover coupling is off by default, and the piston masses are zero
    until `setPistonMass()` sets them, which keeps the box at its starting
    size.

    @anchor python_cuda_langevin_piston_integrator
    @see cuda_integrators
    """

    _destroy_function_name = "apo_cuda_langevin_piston_integrator_destroy"

    def __init__(self, time_step: float) -> None:
        """
        @brief Constructs a Python-owned Langevin-piston integrator.

        @param[in] time_step Value converted to C `double`, interpreted as a
        finite positive time step in picoseconds.
        @throws TypeError If conversion fails.
        @throws ApoCharmmError With native status `APO_STATUS_INVALID_ARGUMENT`,
        `APO_STATUS_CUDA_ERROR`, or `APO_STATUS_RUNTIME_ERROR`.
        @throws RuntimeError If a successful native call produces a `NULL`
        concrete or base-view handle.
        @post The crystal getter returns `CrystalType.UNSET` until a configured
        context is attached.
        """
        _initialize_prototypes()
        # The leapfrog constructor would create a leapfrog handle, and this
        # class creates its own.
        CudaIntegrator.__init__(self)

        handle: ctypes.c_void_p = ctypes.c_void_p()
        c_time_step: ctypes.c_double = ctypes.c_double(time_step)

        lib().apo_cuda_langevin_piston_integrator_create(
            ctypes.byref(handle), c_time_step
        )

        if handle.value is None:
            raise RuntimeError(
                "apo_cuda_langevin_piston_integrator_create returned success but produced a NULL handle"
            )

        self._handle = handle

        integrator_handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_cuda_langevin_piston_integrator_as_cuda_integrator(
            ctypes.byref(integrator_handle), self.handle
        )

        if integrator_handle.value is None:
            raise RuntimeError(
                "apo_cuda_langevin_piston_integrator_as_cuda_integrator returned success but produced a NULL handle"
            )

        self._integrator_handle = integrator_handle

        return

    def useNoseHooverThermostat(self, flag: bool = True) -> None:
        """
        @brief Enables or disables Nose-Hoover temperature coupling.

        @param[in] flag Value converted with `ctypes.c_bool`. A truthy value
        enables the coupling, which is off by default.
        @return `None`.
        @throws TypeError If C boolean conversion rejects the value.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or
        `APO_STATUS_INVALID_ARGUMENT` if the native handle is rejected.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool(flag)

        lib().apo_cuda_langevin_piston_integrator_use_nose_hoover_thermostat(
            self.handle, c_flag
        )

        return

    def setThermostatMass(self, mass: float) -> None:
        """
        @brief Sets the scalar Nose-Hoover coupling mass.

        @param[in] mass Value converted to C `double`, in kcal/mol times AKMA
        time squared; 100 by default. It must be finite and non-negative; zero
        turns the coupling off, also while Nose-Hoover coupling is enabled.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation or device update fails.
        """
        _initialize_prototypes()

        c_mass: ctypes.c_double = ctypes.c_double(mass)

        lib().apo_cuda_langevin_piston_integrator_set_thermostat_mass(
            self.handle, c_mass
        )

        return

    def setReferencePressureTensor(
        self, pressure_tensor: Sequence[Sequence[float]]
    ) -> None:
        """
        @brief Sets the row-major reference pressure tensor.

        The wrapper iterates the outer object, iterates each inner object,
        converts every value with `float()`, and flattens all values into a
        temporary contiguous C buffer. Native validation requires exactly nine
        total values but the wrapper does not independently require a 3-by-3
        nested shape.

        @param[in] pressure_tensor Iterable of iterables whose flattened values
        are ordered `xx`, `xy`, `xz`, `yx`, `yy`, `yz`, `zx`, `zy`, `zz` and
        interpreted in atmospheres.
        @return `None`.
        @throws TypeError If an input is not iterable or a value cannot be
        converted to `float`.
        @throws ValueError If `float()` rejects a value.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for a non-nine-element or non-finite
        tensor, `APO_STATUS_NOT_INITIALIZED` while a context crystal change
        requires reinitialization, `APO_STATUS_CUDA_ERROR` for transfer
        failure, or `APO_STATUS_RUNTIME_ERROR` for another native failure.
        """
        _initialize_prototypes()

        flattened_pressure_tensor: list[float] = []

        for pressure in pressure_tensor:
            flattened_pressure_tensor.extend(float(value) for value in pressure)

        c_buffer_type = ctypes.c_double * len(flattened_pressure_tensor)
        c_buffer = c_buffer_type(*flattened_pressure_tensor)
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(len(flattened_pressure_tensor))

        lib().apo_cuda_langevin_piston_integrator_set_reference_pressure_tensor(
            self.handle, c_buffer, c_buffer_len
        )

        return

    def useConstantSurfaceTension(self, flag: bool = True) -> None:
        """
        @brief Enables or disables the constant-surface-tension branch.

        With the branch on, the lateral reference pressures follow the normal
        one minus the target surface tension over the box height, the value of
        `setSurfaceTension()` times that of `setNumSurfaces()`.

        @param[in] flag Value converted with `ctypes.c_bool`.
        @return `None`.
        @throws TypeError If C boolean conversion rejects the value.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or
        `APO_STATUS_INVALID_ARGUMENT` if the native handle is rejected.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool(flag)

        lib().apo_cuda_langevin_piston_integrator_use_constant_surface_tension(
            self.handle, c_flag
        )

        return

    def setSurfaceTension(self, surface_tension: float) -> None:
        """
        @brief Sets the surface tension of one interface.

        @param[in] surface_tension Value converted to C `double`, in dyne per
        centimeter; zero by default. It must be finite.
        @return `None`.
        @throws TypeError If C scalar conversion fails.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for a non-finite value,
        `APO_STATUS_NOT_INITIALIZED` while a context crystal change requires
        reinitialization, or another documented native status.
        """
        _initialize_prototypes()

        c_surface_tension: ctypes.c_double = ctypes.c_double(surface_tension)

        lib().apo_cuda_langevin_piston_integrator_set_surface_tension(
            self.handle, c_surface_tension
        )

        return

    def setNumSurfaces(self, num_surfaces: int) -> None:
        """
        @brief Sets the number of interfaces in the cell.

        @param[in] num_surfaces Positive `int` that fits a signed 32-bit C
        `int`; two by default, the two leaflets of a membrane in a periodic
        cell. Booleans are rejected.
        @return `None`.
        @throws TypeError If `num_surfaces` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is not positive,
        `APO_STATUS_NOT_INITIALIZED` while a context crystal change requires
        reinitialization, or another documented native status.
        """
        _initialize_prototypes()

        c_num_surfaces: ctypes.c_int = ctypes.c_int(
            require_c_int(num_surfaces, "num_surfaces")
        )

        lib().apo_cuda_langevin_piston_integrator_set_num_surfaces(
            self.handle, c_num_surfaces
        )

        return

    def setPistonMass(self, masses: Sequence[float]) -> None:
        """
        @brief Sets crystal-sized Langevin-piston masses.

        The sequence is eagerly converted with `float()` and copied into a
        temporary contiguous C buffer.

        @param[in] masses One, two, or three finite non-negative values in
        atomic mass units whose length exactly matches the selected crystal
        degree-of-freedom count. Each value is a mass per Cartesian axis: the
        mass of a degree of freedom is three times its value for a cubic
        cell, twice the first value and once the second for a tetragonal
        cell, and its value for an orthorhombic cell. A zero value removes
        the pressure and random forces from its degree of freedom, whose
        displacement then shrinks by the friction factor every step or,
        without friction, keeps moving the box.
        @return `None`.
        @throws TypeError If `masses` is not iterable or a value cannot be
        converted to `float`.
        @throws ValueError If `float()` rejects a value.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment or while a context crystal change requires
        reinitialization, `APO_STATUS_INVALID_ARGUMENT` for length or value
        validation, `APO_STATUS_CUDA_ERROR` for device update failure, or
        `APO_STATUS_RUNTIME_ERROR` for another native failure.
        """
        _initialize_prototypes()

        mass_values: list[float] = [float(value) for value in masses]

        c_buffer_type = ctypes.c_double * len(mass_values)
        c_buffer = c_buffer_type(*mass_values)
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(len(mass_values))

        lib().apo_cuda_langevin_piston_integrator_set_piston_mass(
            self.handle, c_buffer, c_buffer_len
        )

        return

    def setPistonRngSeed(self, seed: int) -> None:
        """
        @brief Sets the piston RNG seed.

        @param[in] seed Python integer in `[0, 2**64 - 1]`.
        @return `None`.
        @throws TypeError If comparison or uint64 conversion rejects the value.
        @throws ValueError If the value is outside the uint64 range.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If selected-crystal RNG allocation or
        initialization fails.
        @post The recorded native sequence position is preserved.
        """
        _initialize_prototypes()

        seed_value: int = require_c_uint64(seed, "seed", allow_bool=True)
        c_seed: ctypes.c_uint64 = ctypes.c_uint64(seed_value)

        lib().apo_cuda_langevin_piston_integrator_set_piston_rng_seed(
            self.handle, c_seed
        )

        return

    def setPistonFriction(self, friction: float) -> None:
        """
        @brief Sets the Langevin-piston friction coefficient.

        @param[in] friction Value converted to C `double`, in inverse
        picoseconds. It must be finite and non-negative.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment or while a context crystal change requires
        reinitialization, `APO_STATUS_INVALID_ARGUMENT` for an invalid value,
        `APO_STATUS_CUDA_ERROR` for factor transfer failure, or
        `APO_STATUS_RUNTIME_ERROR` for another native failure.
        """
        _initialize_prototypes()

        c_friction: ctypes.c_double = ctypes.c_double(friction)

        lib().apo_cuda_langevin_piston_integrator_set_piston_friction(
            self.handle, c_friction
        )

        return

    def usingNoseHooverThermostat(self) -> bool:
        """
        @brief Reports whether Nose-Hoover temperature coupling is enabled.

        @return A new Python `bool`: `True` when the predictor-corrector
        updates include the heat bath.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool()

        lib().apo_cuda_langevin_piston_integrator_using_nose_hoover_thermostat(
            ctypes.byref(c_flag), self.handle
        )

        return bool(c_flag.value)

    def getThermostatMass(self) -> float:
        """
        @brief Returns the scalar Nose-Hoover coupling mass.

        @return A new Python `float` in kcal/mol times AKMA time squared.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation, transfer, or output fails.
        """
        _initialize_prototypes()

        c_mass: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_thermostat_mass(
            ctypes.byref(c_mass), self.handle
        )

        return float(c_mass.value)

    def getThermostatPosition(self) -> float:
        """
        @brief Returns the position of the Nose-Hoover extended variable.

        @return A new dimensionless Python `float`.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_position: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_thermostat_position(
            ctypes.byref(c_position), self.handle
        )

        return float(c_position.value)

    def getReferencePressureTensor(self) -> list[list[float]]:
        """
        @brief Returns the reference pressure tensor.

        @return A newly allocated 3-by-3 nested list of Python `float` values in
        row-major order and atmospheres. The result does not alias native
        storage.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation, transfer, or output fails.
        """
        _initialize_prototypes()

        c_buffer_type = ctypes.c_double * 9
        c_buffer = c_buffer_type()
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(9)

        lib().apo_cuda_langevin_piston_integrator_get_reference_pressure_tensor(
            c_buffer, c_buffer_len, self.handle
        )

        pressure_tensor: list[list[float]] = []
        for i in range(3):
            pressure_tensor.append(
                [
                    float(c_buffer[i * 3 + 0]),
                    float(c_buffer[i * 3 + 1]),
                    float(c_buffer[i * 3 + 2]),
                ]
            )

        return pressure_tensor

    def usingConstantSurfaceTension(self) -> bool:
        """
        @brief Reports whether the constant-surface-tension branch is enabled.

        @return A new Python `bool`: `True` when the lateral reference
        pressures follow the normal one.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool()

        lib().apo_cuda_langevin_piston_integrator_using_constant_surface_tension(
            ctypes.byref(c_flag), self.handle
        )

        return bool(c_flag.value)

    def getSurfaceTension(self) -> float:
        """
        @brief Returns the surface tension of one interface.

        @return A new Python `float` in dyne per centimeter.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_surface_tension: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_surface_tension(
            ctypes.byref(c_surface_tension), self.handle
        )

        return float(c_surface_tension.value)

    def getNumSurfaces(self) -> int:
        """
        @brief Returns the number of interfaces in the cell.

        @return A new positive Python `int`.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_num_surfaces: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_langevin_piston_integrator_get_num_surfaces(
            ctypes.byref(c_num_surfaces), self.handle
        )

        return int(c_num_surfaces.value)

    def getCrystalType(self) -> CrystalType:
        """
        @brief Returns the attached context's crystal type.

        @return The attached context's `CrystalType`, or `CrystalType.UNSET`
        before context attachment. This integrator has no separate selection;
        the current value is readable even while piston state is stale.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation or enum conversion fails.
        @throws ValueError If the returned C integer is not a Python
        `CrystalType` value.
        """
        _initialize_prototypes()

        c_crystal_type = ctypes.c_int()

        lib().apo_cuda_langevin_piston_integrator_get_crystal_type(
            ctypes.byref(c_crystal_type), self.handle
        )

        return CrystalType(c_crystal_type.value)

    def getPistonMass(self) -> list[float]:
        """
        @brief Returns the crystal-sized Langevin-piston masses.

        A context crystal change makes this state unavailable until
        `initialize()` succeeds (`APO_STATUS_NOT_INITIALIZED`).

        @return A newly allocated list containing zero, one, two, or three
        Python `float` masses per Cartesian axis, as set, in active
        crystal-degree-of-freedom order.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation, transfer, or output fails.
        """
        _initialize_prototypes()

        c_num_mass: ctypes.c_size_t = ctypes.c_size_t()

        c_buffer_type = ctypes.c_double * 3
        c_buffer = c_buffer_type()
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(3)

        lib().apo_cuda_langevin_piston_integrator_get_piston_mass(
            ctypes.byref(c_num_mass), c_buffer, c_buffer_len, self.handle
        )

        num_mass: int = int(c_num_mass.value)

        masses: list[float] = []
        for i in range(num_mass):
            masses.append(float(c_buffer[i]))

        return masses

    def getPistonFriction(self) -> float:
        """
        @brief Returns the Langevin-piston friction coefficient.

        @return A new Python `float` in inverse picoseconds.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a context crystal change requires reinitialization, or another
        documented native status.
        """
        _initialize_prototypes()

        c_friction: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_piston_friction(
            ctypes.byref(c_friction), self.handle
        )

        return float(c_friction.value)

    def getPistonRngSeed(self) -> int:
        """
        @brief Returns the Langevin-piston RNG seed.

        @return A new non-negative Python `int` in the uint64 range.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_seed = ctypes.c_uint64()

        lib().apo_cuda_langevin_piston_integrator_get_piston_rng_seed(
            ctypes.byref(c_seed), self.handle
        )

        return int(c_seed.value)

    def getCrystalTotalEnergy(self) -> float:
        """
        @brief Returns the conserved energy of the extended system.

        @return A new Python `float` in kcal/mol: the potential and corrected
        on-step kinetic energies of the atoms plus the potential and kinetic
        energies of the piston and the heat bath, with the high-frequency
        correction when the bath is off, at the coordinates that the latest
        correction started from. The correction at the start of a step
        computes it when the step before computed the energies and, with the
        bath off, the step before that too; zero before such a step.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_crystal_total_energy(
            ctypes.byref(c_energy), self.handle
        )

        return float(c_energy.value)

    def getCrystalPotentialEnergy(self) -> float:
        """
        @brief Returns the potential energy of the piston and the heat bath.

        @return A new Python `float` in kcal/mol: the reference pressure times
        the volume, minus the target surface tension times the area of the
        cell, plus `2 K_ref` times the bath position, at the latest step.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_crystal_potential_energy(
            ctypes.byref(c_energy), self.handle
        )

        return float(c_energy.value)

    def getCrystalTemperature(self) -> float:
        """
        @brief Returns the temperature of the piston.

        @return A new Python `float` in kelvin: twice the kinetic energy of the
        piston's on-step velocities over Boltzmann's constant times the piston
        degrees of freedom, at the latest step.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_temperature: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_get_crystal_temperature(
            ctypes.byref(c_temperature), self.handle
        )

        return float(c_temperature.value)

    def estimateThermostatMass(self) -> float:
        """
        @brief Estimates a commonly used Nose-Hoover coupling mass.

        @return A new Python `float`: `0.2` times the sum of the context atom
        masses. The coupling mass is unchanged.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment, `APO_STATUS_CUDA_ERROR` if the masses cannot
        be copied, or another documented native status.
        """
        _initialize_prototypes()

        c_mass = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_estimate_thermostat_mass(
            ctypes.byref(c_mass), self.handle
        )

        return float(c_mass.value)

    def estimatePistonMass(self) -> float:
        """
        @brief Estimates a commonly used Langevin-piston mass per Cartesian
        axis.

        @return A new Python `float`: `0.02` times the sum of the context atom
        masses. The piston masses are unchanged.
        @throws RuntimeError If the wrapper is closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment, `APO_STATUS_CUDA_ERROR` if the masses cannot
        be copied, or another documented native status.
        """
        _initialize_prototypes()

        c_mass = ctypes.c_double()

        lib().apo_cuda_langevin_piston_integrator_estimate_piston_mass(
            ctypes.byref(c_mass), self.handle
        )

        return float(c_mass.value)
