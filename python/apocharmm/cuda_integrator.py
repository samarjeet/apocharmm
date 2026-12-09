# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

import ctypes
import signal
import threading

from ._base import _ApoObject
from ._lib import encode_path, lib
from ._types import FilePath
from ._validation import require_c_int
from .error import configure_status_function

from .charmm_context import CharmmContext
from .subscriber import Subscriber

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_integrator_set_time_step,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaIntegrator.setTimeStep(time_step)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_charmm_context,
        [ctypes.c_void_p, ctypes.c_void_p],
        "CudaIntegrator.setCharmmContext(context)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_nonbonded_list_update_frequency,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaIntegrator.setNonbondedListUpdateFrequency(frequency)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_image_update_frequency,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaIntegrator.setImageUpdateFrequency(frequency)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_remove_center_of_mass_frequency,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaIntegrator.setRemoveCenterOfMassFrequency(frequency)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_pressure_frequency,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaIntegrator.setPressureFrequency(frequency)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_energy_change_tolerance,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaIntegrator.setEnergyChangeTolerance(tolerance)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_set_reference_temperature,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaIntegrator.setReferenceTemperature(temperature)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_use_legacy_temperature,
        [ctypes.c_void_p, ctypes.c_bool],
        "CudaIntegrator.useLegacyTemperature(flag)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_reset_averages,
        [ctypes.c_void_p],
        "CudaIntegrator.resetAverages()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_integrator_name,
        [ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p],
        "CudaIntegrator.getIntegratorName()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_nonbonded_list_update_frequency,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaIntegrator.getNonbondedListUpdateFrequency()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_image_update_frequency,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaIntegrator.getImageUpdateFrequency()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_remove_center_of_mass_frequency,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaIntegrator.getRemoveCenterOfMassFrequency()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_pressure_frequency,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaIntegrator.getPressureFrequency()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_energy_change_tolerance,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getEnergyChangeTolerance()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_reference_temperature,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getReferenceTemperature()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_using_legacy_temperature,
        [ctypes.POINTER(ctypes.c_bool), ctypes.c_void_p],
        "CudaIntegrator.usingLegacyTemperature()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_propagation_wall_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getPropagationWallTime()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_total_propagation_wall_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getTotalPropagationWallTime()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_num_degrees_of_freedom,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaIntegrator.getNumDegreesOfFreedom()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_average_temperature,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getAverageTemperature()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_instantaneous_temperature,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getInstantaneousTemperature()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getHighFrequencyCorrectedKineticEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_high_frequency_correction,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getHighFrequencyCorrection()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_high_frequency_corrected_total_energy,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getHighFrequencyCorrectedTotalEnergy()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_instantaneous_pressure_tensor,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_void_p],
        "CudaIntegrator.getInstantaneousPressureTensor()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_instantaneous_pressure_scalar,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getInstantaneousPressureScalar()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_average_pressure_tensor,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_void_p],
        "CudaIntegrator.getAveragePressureTensor()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_get_average_pressure_scalar,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaIntegrator.getAveragePressureScalar()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_initialize,
        [ctypes.c_void_p],
        "CudaIntegrator.initialize()",
    )

    configure_status_function(
        lib().apo_cuda_integrator_subscribe,
        [ctypes.c_void_p, ctypes.c_void_p],
        "CudaIntegrator.subscribe(subscriber)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_unsubscribe,
        [ctypes.c_void_p, ctypes.c_void_p],
        "CudaIntegrator.unsubscribe(subscriber)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_propagate,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaIntegrator.propagate(num_steps)",
    )

    configure_status_function(
        lib().apo_cuda_integrator_initialize_from_restart_file,
        [ctypes.c_void_p, ctypes.c_char_p],
        "CudaIntegrator.initializeFromRestartFile(path)",
    )

    _prototypes_initialized = True

    return


class CudaIntegrator(_ApoObject):
    """
    @brief Provides the common Python interface to native CUDA integrators.

    This base wrapper does not construct a native integrator itself. Concrete
    subclasses own a concrete C handle and install a borrowed base-integrator
    view in `_integrator_handle`.

    The wrapper retains the successfully attached `CharmmContext` and each
    successfully subscribed `Subscriber`. It provides no internal
    synchronization; serialize operations involving the same integrator,
    context, or subscribers.

    The temperature and pressure methods apply to every concrete integrator. A
    step computes the pressure only when the pressure frequency selects it or a
    subscriber that reports after it needs the pressure; the Langevin piston
    computes it in every step and at every run start that has none, and a run
    that such a subscriber starts also computes the pressure of its starting
    state. The pressure getters report the latest computed values and raise
    `ApoCharmmError` with native status `APO_STATUS_NOT_INITIALIZED` when no
    pressure exists.

    @anchor python_cuda_integrator
    @see cuda_integrators
    """

    def __init__(self) -> None:
        """
        @brief Constructs an empty Python base-integrator view.

        This constructor allocates no native object. Concrete subclasses call it
        before creating their owned handle and borrowed base view.

        @post `integrator_handle` raises `RuntimeError` until a concrete
        subclass installs a live view.
        """
        super().__init__()

        self._integrator_handle: ctypes.c_void_p = ctypes.c_void_p()
        self._context: CharmmContext | None = None
        self._subscribers: list[Subscriber] = []

        return

    @property
    def integrator_handle(self) -> ctypes.c_void_p:
        """
        @brief Returns the borrowed C base-integrator pointer.

        @return The live `ctypes.c_void_p` stored by this wrapper. It aliases an
        embedded view owned by the concrete C handle and must not be destroyed
        or retained past wrapper closure.
        @throws RuntimeError If no concrete view has been installed or the
        wrapper has been closed.
        """
        if self._integrator_handle is None or self._integrator_handle.value is None:
            raise RuntimeError("apoCHARMM integrator object has been destroyed")

        return self._integrator_handle

    def close(self) -> None:
        """
        @brief Closes the concrete handle and invalidates the base view.

        Closure is idempotent. The method destroys the owned concrete C handle,
        clears the borrowed base view, and releases retained Python context and
        subscriber references.

        @return `None`.
        @throws RuntimeError If a subclass has not configured a native destroy
        function.
        @post Later handle access raises `RuntimeError`.
        @warning The method does not implicitly unsubscribe native subscribers.
        Unsubscribe before closure to avoid retaining a native ownership cycle.
        """
        super().close()

        self._integrator_handle = ctypes.c_void_p()
        self._context = None
        self._subscribers = []

        return

    def setTimeStep(self, time_step: float) -> None:
        """
        @brief Sets the public integrator time step.

        `time_step` is converted with `ctypes.c_double` and passed by value.

        @param[in] time_step Finite positive time step in picoseconds.
        @return `None`.
        @throws TypeError If `time_step` cannot be converted to a C `double`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the converted value is non-finite or
        not positive, or `APO_STATUS_RUNTIME_ERROR` for an unexpected native
        failure.
        @warning The native setter does not reinitialize attached constraint or
        concrete-integrator derived state.
        """
        _initialize_prototypes()

        c_time_step: ctypes.c_double = ctypes.c_double(time_step)

        lib().apo_cuda_integrator_set_time_step(self.integrator_handle, c_time_step)

        return

    def setCharmmContext(self, context: CharmmContext) -> None:
        """
        @brief Attaches a context and initializes concrete native state.

        The argument must be a live `CharmmContext`. The wrapper retains the
        same Python object only after the native call succeeds.

        @param[in] context Context wrapper to attach.
        @return `None`.
        @throws TypeError If `context` is not a `CharmmContext`.
        @throws RuntimeError If this integrator or `context` has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for null or duplicate attachment,
        `APO_STATUS_NOT_INITIALIZED` for missing context or concrete
        prerequisites, `APO_STATUS_NOT_IMPLEMENTED` for direct base
        initialization, `APO_STATUS_CUDA_ERROR` for CUDA initialization
        failure, or `APO_STATUS_RUNTIME_ERROR` for another native failure.
        @post On success, `_context` retains `context`.
        """
        _initialize_prototypes()

        if not isinstance(context, CharmmContext):
            raise TypeError("CudaIntegrator.setCharmmContext expects a CharmmContext")

        lib().apo_cuda_integrator_set_charmm_context(
            self.integrator_handle, context.handle
        )

        self._context = context

        return

    def setNonbondedListUpdateFrequency(self, frequency: int) -> None:
        """
        @brief Sets the nonbonded neighbor-list update interval or heuristic.

        @param[in] frequency Nonzero `int` number of steps that fits a signed
        32-bit C `int`. A positive value rebuilds the list every `frequency`
        steps; a negative value tests every `-frequency` steps whether an atom
        has moved by more than half the buffer between the cutoff and `ctofnb`
        since the last rebuild, and rebuilds the list when one has. The default,
        `-1`, tests every step; the test needs a buffer of at least 1 angstrom.
        Booleans are rejected.
        @return `None`.
        @throws TypeError If `frequency` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is zero.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int(require_c_int(frequency, "frequency"))

        lib().apo_cuda_integrator_set_nonbonded_list_update_frequency(
            self.integrator_handle, c_frequency
        )

        return

    def setImageUpdateFrequency(self, frequency: int) -> None:
        """
        @brief Sets the interval of the image updates.

        An image update moves every molecule whose center has left the primary
        cell back into it and rebuilds the nonbonded list.

        @param[in] frequency Nonzero `int` number of steps that fits a signed
        32-bit C `int`. A positive value updates the images every `frequency`
        steps, 50 by default; a negative value updates them whenever the
        nonbonded-list heuristic asks for a rebuild. Booleans are rejected.
        @return `None`.
        @throws TypeError If `frequency` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is zero.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int(require_c_int(frequency, "frequency"))

        lib().apo_cuda_integrator_set_image_update_frequency(
            self.integrator_handle, c_frequency
        )

        return

    def setRemoveCenterOfMassFrequency(self, frequency: int) -> None:
        """
        @brief Sets the center-of-mass-removal interval.

        A leapfrog step whose completed-step count after it is a multiple of
        `frequency`, and a velocity Verlet step whose count before it is (the
        first step of a trajectory included), remove the net translation along
        x, y, and z, or along x only under P21, restart the running
        temperature averages, and reset a Nose-Hoover heat bath; a leapfrog
        start-up also removes the net translation from the velocities. No
        motion is removed while atoms are fixed, while a harmonic restraint
        holds atoms in place, or for Langevin dynamics.

        @param[in] frequency Non-negative `int` number of steps that fits a
        signed 32-bit C `int`; zero, the default, turns removal off. Every
        integrator except the Langevin thermostat needs a positive value to
        propagate. Booleans are rejected.
        @return `None`.
        @throws TypeError If `frequency` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is negative.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int(require_c_int(frequency, "frequency"))

        lib().apo_cuda_integrator_set_remove_center_of_mass_frequency(
            self.integrator_handle, c_frequency
        )

        return

    def setPressureFrequency(self, frequency: int) -> None:
        """
        @brief Sets the interval of the steps that always compute the pressure.

        A step computes the pressure when the completed-step count after it is
        a multiple of `frequency`, in addition to the steps whose reporting
        subscribers need it. The Langevin piston computes the pressure in every
        step regardless of this value.

        @param[in] frequency Non-negative `int` number of steps that fits a
        signed 32-bit C `int`. Zero, the default, computes the pressure only for
        subscribers that need it. Booleans are rejected.
        @return `None`.
        @throws TypeError If `frequency` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is negative.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int(require_c_int(frequency, "frequency"))

        lib().apo_cuda_integrator_set_pressure_frequency(
            self.integrator_handle, c_frequency
        )

        return

    def setEnergyChangeTolerance(self, tolerance: float) -> None:
        """
        @brief Sets the largest change of the total energy allowed in one step.

        While the tolerance is positive, every step computes the energies, and
        from the third step after a reset of the temperature averages,
        propagation fails when the high-frequency-corrected total energy changes
        by more than the tolerance and by more than a tenth of the corrected
        kinetic energy.

        @param[in] tolerance Value converted to C `double`, in kcal/mol. It must
        be finite and non-negative; zero, the default, turns the check off.
        @return `None`.
        @throws TypeError If C scalar conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for an invalid value.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double(tolerance)

        lib().apo_cuda_integrator_set_energy_change_tolerance(
            self.integrator_handle, c_tolerance
        )

        return

    def setReferenceTemperature(self, temperature: float) -> None:
        """
        @brief Sets the reference temperature.

        Integrators that derive coefficients from the temperature, such as the
        Langevin piston's random forces, update them.

        @param[in] temperature Value converted to C `double`, in kelvin. It must
        be finite and non-negative.
        @return `None`.
        @throws TypeError If C scalar conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for an invalid value,
        `APO_STATUS_NOT_INITIALIZED` while a piston awaits reinitialization
        after a crystal-type change, `APO_STATUS_CUDA_ERROR` if derived
        coefficients cannot be transferred, or `APO_STATUS_RUNTIME_ERROR` for
        another native failure.
        """
        _initialize_prototypes()

        c_temperature: ctypes.c_double = ctypes.c_double(temperature)

        lib().apo_cuda_integrator_set_reference_temperature(
            self.integrator_handle, c_temperature
        )

        return

    def useLegacyTemperature(self, flag: bool = True) -> None:
        """
        @brief Selects the estimator that the instantaneous and average
        temperatures report.

        @param[in] flag Value converted with `ctypes.c_bool`. A truthy value
        selects the on-step estimator; a falsy value selects the three-point
        estimator, the native default. A Nose-Hoover heat bath also uses the
        selected estimator.
        @return `None`.
        @throws TypeError If C boolean conversion rejects the value.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, or another documented native
        status.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool(flag)

        lib().apo_cuda_integrator_use_legacy_temperature(self.integrator_handle, c_flag)

        return

    def resetAverages(self) -> None:
        """
        @brief Resets the temperature and pressure running averages.

        @return `None`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, `APO_STATUS_CUDA_ERROR` if a
        device average cannot be reset, or another documented native status.
        @post Every average and both sample counts are zero.
        """
        _initialize_prototypes()

        lib().apo_cuda_integrator_reset_averages(self.integrator_handle)

        return

    def getIntegratorName(self) -> str:
        """
        @brief Returns the name of the native integrator's class.

        The timer report names the integrator's throughput line with it.

        @return A new Python `str`, for example
        `"CudaLangevinPistonIntegrator"`.
        @throws RuntimeError If the wrapper has been closed, or the native
        name is NULL.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_integrator_name: ctypes.c_char_p = ctypes.c_char_p()

        lib().apo_cuda_integrator_get_integrator_name(
            ctypes.byref(c_integrator_name), self.integrator_handle
        )

        if c_integrator_name.value is None:
            raise RuntimeError(
                "apo_cuda_integrator_get_integrator_name returned a NULL name"
            )

        return c_integrator_name.value.decode("utf-8")

    def getNonbondedListUpdateFrequency(self) -> int:
        """
        @brief Returns the nonbonded neighbor-list update interval.

        @return A new Python `int`: a positive number of steps between
        rebuilds, or a negative number of steps between heuristic tests.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_integrator_get_nonbonded_list_update_frequency(
            ctypes.byref(c_frequency), self.integrator_handle
        )

        return int(c_frequency.value)

    def getImageUpdateFrequency(self) -> int:
        """
        @brief Returns the interval of the image updates.

        @return A new Python `int`: a positive number of steps, or a negative
        value for updates that follow the nonbonded-list heuristic.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_integrator_get_image_update_frequency(
            ctypes.byref(c_frequency), self.integrator_handle
        )

        return int(c_frequency.value)

    def getRemoveCenterOfMassFrequency(self) -> int:
        """
        @brief Returns the center-of-mass-removal interval.

        @return A new non-negative Python `int` number of steps; zero when
        removal is off.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_frequency: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_integrator_get_remove_center_of_mass_frequency(
            ctypes.byref(c_frequency), self.integrator_handle
        )

        return int(c_frequency.value)

    def getPressureFrequency(self) -> int:
        """
        @brief Returns the interval of the steps that always compute the
        pressure.

        @return A new non-negative Python `int` number of steps; zero computes
        the pressure only for subscribers that need it.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_frequency = ctypes.c_int()

        lib().apo_cuda_integrator_get_pressure_frequency(
            ctypes.byref(c_frequency), self.integrator_handle
        )

        return int(c_frequency.value)

    def getEnergyChangeTolerance(self) -> float:
        """
        @brief Returns the energy-change tolerance.

        @return A new Python `float` in kcal/mol; zero when the check is off.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_energy_change_tolerance(
            ctypes.byref(c_tolerance), self.integrator_handle
        )

        return float(c_tolerance.value)

    def getReferenceTemperature(self) -> float:
        """
        @brief Returns the reference temperature.

        @return A new Python `float` in kelvin.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, or another documented native
        status.
        """
        _initialize_prototypes()

        c_temperature = ctypes.c_double()

        lib().apo_cuda_integrator_get_reference_temperature(
            ctypes.byref(c_temperature), self.integrator_handle
        )

        return float(c_temperature.value)

    def usingLegacyTemperature(self) -> bool:
        """
        @brief Reports which estimator the selected temperatures use.

        @return A new Python `bool`: `True` for the on-step estimator and
        `False` for the three-point estimator.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, or another documented native
        status.
        """
        _initialize_prototypes()

        c_flag: ctypes.c_bool = ctypes.c_bool()

        lib().apo_cuda_integrator_using_legacy_temperature(
            ctypes.byref(c_flag), self.integrator_handle
        )

        return bool(c_flag.value)

    def getPropagationWallTime(self) -> float:
        """
        @brief Returns the wall-clock time of the last completed propagation.

        @return A new Python `float`: the seconds that the last completed
        `propagate()` call took after its argument and readiness checks,
        or zero before the first completed call.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_wall_time: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_propagation_wall_time(
            ctypes.byref(c_wall_time), self.integrator_handle
        )

        return float(c_wall_time.value)

    def getTotalPropagationWallTime(self) -> float:
        """
        @brief Returns the wall-clock time of every completed propagation.

        @return A new Python `float`: the sum of
        `getPropagationWallTime()` over the completed calls, in seconds;
        a call that fails adds nothing.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_wall_time: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_total_propagation_wall_time(
            ctypes.byref(c_wall_time), self.integrator_handle
        )

        return float(c_wall_time.value)

    def getNumDegreesOfFreedom(self) -> int:
        """
        @brief Returns the integrator's degrees of freedom.

        @return A new Python `int`: the context's count minus the net
        translations that the integrator removes, at least one; zero before a
        context is attached. The count is updated at attachment,
        initialization, restart loading, and the start of every propagation.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_num_degrees_of_freedom: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_integrator_get_num_degrees_of_freedom(
            ctypes.byref(c_num_degrees_of_freedom), self.integrator_handle
        )

        return int(c_num_degrees_of_freedom.value)

    def getAverageTemperature(self) -> float:
        """
        @brief Returns the selected running-average temperature.

        @return A new Python `float` in kelvin: the average of the estimator
        that `useLegacyTemperature()` selects, or zero for an empty window.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_temperature = ctypes.c_double()

        lib().apo_cuda_integrator_get_average_temperature(
            ctypes.byref(c_temperature), self.integrator_handle
        )

        return float(c_temperature.value)

    def getInstantaneousTemperature(self) -> float:
        """
        @brief Returns the selected instantaneous temperature.

        @return A new Python `float` in kelvin, from the kinetic-energy
        estimator that `useLegacyTemperature()` selects.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        before context attachment or while a piston awaits reinitialization,
        `APO_STATUS_CUDA_ERROR` for transfer failure, or another documented
        native status.
        """
        _initialize_prototypes()

        c_temperature = ctypes.c_double()

        lib().apo_cuda_integrator_get_instantaneous_temperature(
            ctypes.byref(c_temperature), self.integrator_handle
        )

        return float(c_temperature.value)

    def getHighFrequencyCorrectedKineticEnergy(self) -> float:
        """
        @brief Returns the high-frequency-corrected kinetic energy.

        @return A new Python `float` in kcal/mol: the mean of the kinetic
        energies of the later half-step velocities of the latest step and of
        the step before it.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy(
            ctypes.byref(c_energy), self.integrator_handle
        )

        return float(c_energy.value)

    def getHighFrequencyCorrection(self) -> float:
        """
        @brief Returns the high-frequency correction of the total energy.

        @return A new Python `float` in kcal/mol: the correction of the latest
        step that computed the energies after a step that also computed them;
        zero before such a step.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_high_frequency_correction(
            ctypes.byref(c_energy), self.integrator_handle
        )

        return float(c_energy.value)

    def getHighFrequencyCorrectedTotalEnergy(self) -> float:
        """
        @brief Returns the high-frequency-corrected total energy.

        @return A new Python `float` in kcal/mol: the potential energy plus the
        on-step kinetic energy plus the high-frequency correction of the same
        step; zero before a step computed the correction.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        while a piston awaits reinitialization, `APO_STATUS_CUDA_ERROR` for
        transfer failure, or another documented native status.
        """
        _initialize_prototypes()

        c_energy: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_integrator_get_high_frequency_corrected_total_energy(
            ctypes.byref(c_energy), self.integrator_handle
        )

        return float(c_energy.value)

    def getInstantaneousPressureTensor(self) -> list[list[float]]:
        """
        @brief Returns the latest pressure tensor.

        @return A newly allocated 3-by-3 row-major nested list in atmospheres.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        if no pressure has been computed since the last initialization,
        restart load, or start from changed coordinates or velocities,
        `APO_STATUS_CUDA_ERROR` for transfer failure, or another documented
        native status.
        """
        _initialize_prototypes()

        c_buffer_type = ctypes.c_double * 9
        c_buffer = c_buffer_type()
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(9)

        lib().apo_cuda_integrator_get_instantaneous_pressure_tensor(
            c_buffer, c_buffer_len, self.integrator_handle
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

    def getInstantaneousPressureScalar(self) -> float:
        """
        @brief Returns the latest scalar pressure.

        @return A new Python `float` in atmospheres.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        if no pressure has been computed since the last initialization,
        restart load, or start from changed coordinates or velocities,
        `APO_STATUS_CUDA_ERROR` for transfer failure, or another documented
        native status.
        """
        _initialize_prototypes()

        c_pressure_scalar = ctypes.c_double()

        lib().apo_cuda_integrator_get_instantaneous_pressure_scalar(
            ctypes.byref(c_pressure_scalar), self.integrator_handle
        )

        return float(c_pressure_scalar.value)

    def getAveragePressureTensor(self) -> list[list[float]]:
        """
        @brief Returns the running-average pressure tensor.

        The averages cover only the steps that computed the pressure.

        @return A newly allocated 3-by-3 row-major nested list in atmospheres.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        if no pressure has been averaged since the last reset,
        `APO_STATUS_CUDA_ERROR` for transfer failure, or another documented
        native status.
        """
        _initialize_prototypes()

        c_buffer_type = ctypes.c_double * 9
        c_buffer = c_buffer_type()
        c_buffer_len: ctypes.c_size_t = ctypes.c_size_t(9)

        lib().apo_cuda_integrator_get_average_pressure_tensor(
            c_buffer, c_buffer_len, self.integrator_handle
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

    def getAveragePressureScalar(self) -> float:
        """
        @brief Returns the running-average scalar pressure.

        The average covers only the steps that computed the pressure.

        @return A new Python `float` in atmospheres.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        if no pressure has been averaged since the last reset,
        `APO_STATUS_CUDA_ERROR` for transfer failure, or another documented
        native status.
        """
        _initialize_prototypes()

        c_pressure_scalar = ctypes.c_double()

        lib().apo_cuda_integrator_get_average_pressure_scalar(
            ctypes.byref(c_pressure_scalar), self.integrator_handle
        )

        return float(c_pressure_scalar.value)

    def initialize(self) -> None:
        """
        @brief Reinitializes concrete state using the attached context.

        @return `None`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_NOT_INITIALIZED`
        when no context is attached or a concrete prerequisite such as the
        crystal type is absent, `APO_STATUS_INVALID_ARGUMENT` when the
        configured context fails concrete validation,
        `APO_STATUS_NOT_IMPLEMENTED` for the direct base hook or a context
        state that the concrete integrator does not support, such as fixed
        atoms with the Langevin piston,
        `APO_STATUS_CUDA_ERROR` for CUDA initialization failure, or
        `APO_STATUS_RUNTIME_ERROR` for another native failure.
        @note Call between completed propagation calls after changing the
        context's crystal type. Integration history and RNG state are rebuilt;
        the completed-step counter, friction, RNG seed/sequence, reference
        temperature/pressure, Nose-Hoover mass, and atomic velocities are
        retained, except that a leapfrog start-up first removes from the
        velocities the net motion that dynamics removes and, with holonomic
        constraints, the start-up constrains the coordinates and recomputes
        the velocities from the constrained start-up displacements. The latest
        pressure is dropped, and a Nose-Hoover heat bath starts at rest. When
        the piston layout changes, piston storage is rebuilt with zero masses,
        and the piston history and the averages are reset; set the new-layout
        masses afterward. Reinitializing an unchanged type preserves the
        selected masses and friction. Use `initializeFromRestartFile()` to
        resume an exact restart.
        @warning Initialization is not transactional. Serialize it with other
        operations on this integrator and its context.
        """
        _initialize_prototypes()

        lib().apo_cuda_integrator_initialize(self.integrator_handle)

        return

    def subscribe(self, subscriber: Subscriber) -> None:
        """
        @brief Subscribes one output wrapper.

        The native integrator retains the native subscriber and reads its
        reporting frequency whenever it checks its schedule. After native
        success, this wrapper appends the same Python subscriber to
        `_subscribers`.

        @param[in] subscriber Live concrete `Subscriber` wrapper.
        @return `None`.
        @throws TypeError If `subscriber` is not a `Subscriber`.
        @throws RuntimeError If either wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` for null or duplicate attachment,
        `APO_STATUS_NOT_INITIALIZED` if shared native ownership is unavailable,
        or `APO_STATUS_RUNTIME_ERROR` for allocation or another native failure.
        @throws MemoryError If the Python retention list cannot grow after
        native attachment.
        @warning A `MemoryError` after native success can leave native and
        Python retention state inconsistent.
        """
        _initialize_prototypes()

        if not isinstance(subscriber, Subscriber):
            raise TypeError("CudaIntegrator.subscribe expects a Subscriber")

        lib().apo_cuda_integrator_subscribe(
            self.integrator_handle, subscriber.subscriber_handle
        )

        self._subscribers.append(subscriber)

        return

    def unsubscribe(self, subscriber: Subscriber) -> None:
        """
        @brief Removes one subscriber from native and Python scheduling state.

        The native unsubscription runs first. On native success, the matching
        Python object is removed from `_subscribers`.

        @param[in] subscriber Live `Subscriber` wrapper identifying the native
        object to remove.
        @return `None`.
        @throws TypeError If `subscriber` is not a `Subscriber`.
        @throws RuntimeError If either wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the subscriber is not attached or a
        handle is rejected, or `APO_STATUS_RUNTIME_ERROR` for another native
        failure.
        @throws ValueError If native and Python retention state is inconsistent
        and the Python list does not contain `subscriber`.
        """
        _initialize_prototypes()

        if not isinstance(subscriber, Subscriber):
            raise TypeError("CudaIntegrator.unsubscribe expects a Subscriber")

        lib().apo_cuda_integrator_unsubscribe(
            self.integrator_handle, subscriber.subscriber_handle
        )

        self._subscribers.remove(subscriber)

        return

    def propagate(self, num_steps: int) -> None:
        """
        @brief Propagates dynamics and scheduled subscribers.

        `num_steps` must fit a signed 32-bit C `int`. Python booleans follow
        integer rules: `True` becomes one, while `False` reaches native
        validation as zero. On the main Python thread, the wrapper temporarily
        installs the default `SIGINT` handler during the native call and restores
        the previous handler in a `finally` block.

        @param[in] num_steps Positive dimensionless number of steps.
        @return `None`.
        @throws TypeError If comparison or conversion to `ctypes.c_int` rejects
        the supplied object.
        @throws ValueError If the value is outside the signed 32-bit C `int`
        range.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status `APO_STATUS_INVALID_ARGUMENT`,
        `APO_STATUS_NOT_INITIALIZED` (among others when the center-of-mass
        interval is zero for an integrator other than the Langevin
        thermostat or the nonbonded-list heuristic has a buffer below 1
        angstrom), `APO_STATUS_NOT_IMPLEMENTED`, `APO_STATUS_CUDA_ERROR`, or
        `APO_STATUS_RUNTIME_ERROR` (among others when the energy change
        exceeds the tolerance) according to the documented native failure.
        @warning Propagation is not transactional. The native completed-step
        counter advances after each successful concrete step. Earlier state and
        output remain after failure; the failing step may partly modify state.
        """
        _initialize_prototypes()

        if num_steps < -(2**31) or num_steps > 2**31 - 1:
            raise ValueError("num_steps must fit in int")

        c_num_steps: ctypes.c_int = ctypes.c_int(num_steps)

        restore_signal_handler: bool = (
            threading.current_thread() is threading.main_thread()
        )
        previous_sigint_handler = None

        if restore_signal_handler:
            previous_sigint_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, signal.SIG_DFL)

        try:
            lib().apo_cuda_integrator_propagate(self.integrator_handle, c_num_steps)
        finally:
            if restore_signal_handler:
                signal.signal(signal.SIGINT, previous_sigint_handler)

        return

    def initializeFromRestartFile(self, path: FilePath) -> None:
        """
        @brief Initializes concrete state from a restart file.

        `path` may be `str`, `bytes`, `os.PathLike[str]`, or
        `os.PathLike[bytes]`. It is encoded with `os.fsencode()`, passed as a
        temporary null-terminated byte string, and not retained.

        @param[in] path Restart-file path.
        @return `None`.
        @throws TypeError If `path` is not accepted by `os.fsencode()`.
        @throws ValueError If path encoding rejects an embedded null byte.
        @throws OSError If filesystem path conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT`, `APO_STATUS_NOT_INITIALIZED`,
        `APO_STATUS_NOT_IMPLEMENTED`, `APO_STATUS_CUDA_ERROR`, or
        `APO_STATUS_RUNTIME_ERROR` according to restart validation, parsing,
        transfer, or concrete support.
        @post On success, no pressure is held.
        @warning Restart loading is not transactional.
        """
        _initialize_prototypes()

        encoded_path: bytes = encode_path(path)
        c_path: ctypes.c_char_p = ctypes.c_char_p(encoded_path)

        lib().apo_cuda_integrator_initialize_from_restart_file(
            self.integrator_handle, c_path
        )

        return
