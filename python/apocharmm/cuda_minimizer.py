# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

import ctypes

from ._base import _ApoObject
from ._lib import encode_path, lib
from ._types import FilePath
from ._validation import require_c_int
from .error import configure_status_function

from .charmm_context import CharmmContext
from .enums import MinimizationExitReason

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_cuda_minimizer_set_charmm_context,
        [ctypes.c_void_p, ctypes.c_void_p],
        "CudaMinimizer.setCharmmContext(context)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_step_size,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaMinimizer.setStepSize(step_size)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_print_frequency,
        [ctypes.c_void_p, ctypes.c_int],
        "CudaMinimizer.setPrintFrequency(print_frequency)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_energy_tolerance,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaMinimizer.setEnergyTolerance(tolerance)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_gradient_tolerance,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaMinimizer.setGradientTolerance(tolerance)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_step_tolerance,
        [ctypes.c_void_p, ctypes.c_double],
        "CudaMinimizer.setStepTolerance(tolerance)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_set_output_file,
        [ctypes.c_void_p, ctypes.c_char_p],
        "CudaMinimizer.setOutputFile(path)",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_step_size,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getStepSize()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_print_frequency,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p],
        "CudaMinimizer.getPrintFrequency()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_energy_tolerance,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getEnergyTolerance()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_gradient_tolerance,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getGradientTolerance()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_step_tolerance,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getStepTolerance()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_minimization_wall_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getMinimizationWallTime()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_get_total_minimization_wall_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "CudaMinimizer.getTotalMinimizationWallTime()",
    )

    configure_status_function(
        lib().apo_cuda_minimizer_minimize,
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int],
        "CudaMinimizer.minimize(num_steps)",
    )

    _prototypes_initialized = True

    return


class CudaMinimizer(_ApoObject):
    """
    @brief Provides the common Python interface to native CUDA minimizers.

    This base wrapper does not construct a native minimizer itself. Concrete
    subclasses own a concrete C handle and install a borrowed base-minimizer
    view in `_minimizer_handle`.

    A minimizer moves the coordinates of its context downhill on the potential
    energy. Fixed atoms never move, and with holonomic constraints the
    coordinates are constrained without mass weighting before every
    evaluation and the force components along the constraints are removed
    after it. The defaults are a step size of 0.02 angstroms, a `MINI` table
    every 10 cycles, and tolerances of zero. The tables and messages go to
    standard output unless `setOutputFile()` names a file.

    The wrapper retains the successfully attached `CharmmContext`. It provides
    no internal synchronization; serialize operations involving the same
    minimizer or context.

    @anchor python_cuda_minimizer
    @see cuda_minimizers
    """

    def __init__(self) -> None:
        """
        @brief Constructs an empty Python base-minimizer view.

        This constructor allocates no native object. Concrete subclasses call it
        before creating their owned handle and borrowed base view.

        @post `minimizer_handle` raises `RuntimeError` until a concrete
        subclass installs a live view.
        """
        super().__init__()

        self._minimizer_handle: ctypes.c_void_p = ctypes.c_void_p()
        self._context: CharmmContext | None = None

        return

    @property
    def minimizer_handle(self) -> ctypes.c_void_p:
        """
        @brief Returns the borrowed C base-minimizer pointer.

        @return The live `ctypes.c_void_p` stored by this wrapper. It aliases an
        embedded view owned by the concrete C handle and must not be destroyed
        or retained past wrapper closure.
        @throws RuntimeError If no concrete view has been installed or the
        wrapper has been closed.
        """
        if self._minimizer_handle is None or self._minimizer_handle.value is None:
            raise RuntimeError("apoCHARMM minimizer object has been destroyed")

        return self._minimizer_handle

    def close(self) -> None:
        """
        @brief Closes the concrete handle and invalidates the base view.

        Closure is idempotent. The method destroys the owned concrete C handle,
        clears the borrowed base view, and releases the retained Python
        context.

        @return `None`.
        @throws RuntimeError If a subclass has not configured a native destroy
        function.
        @post Later handle access raises `RuntimeError`.
        """
        super().close()

        self._minimizer_handle = ctypes.c_void_p()
        self._context = None

        return

    def setCharmmContext(self, context: CharmmContext) -> None:
        """
        @brief Attaches the context to minimize.

        The wrapper retains the same Python object only after the native call
        succeeds.

        @param[in] context Context wrapper to attach.
        @return `None`.
        @throws TypeError If `context` is not a `CharmmContext`.
        @throws RuntimeError If this minimizer or `context` has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if a context is already attached.
        @post On success, `_context` retains `context`.
        """
        _initialize_prototypes()

        if not isinstance(context, CharmmContext):
            raise TypeError("CudaMinimizer.setCharmmContext expects a CharmmContext")

        lib().apo_cuda_minimizer_set_charmm_context(
            self.minimizer_handle, context.handle
        )

        self._context = context

        return

    def setStepSize(self, step_size: float) -> None:
        """
        @brief Sets the initial step size.

        @param[in] step_size Value converted to C `double`, in angstroms. It
        must be finite and positive.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is not finite or not
        positive.
        """
        _initialize_prototypes()

        c_step_size: ctypes.c_double = ctypes.c_double(step_size)

        lib().apo_cuda_minimizer_set_step_size(self.minimizer_handle, c_step_size)

        return

    def setPrintFrequency(self, print_frequency: int) -> None:
        """
        @brief Sets the number of cycles between `MINI` tables.

        Zero leaves out the `MINI` tables and the request and exit messages;
        the final table is always written. A frequency greater than the number
        of cycles of a minimization acts as zero for that minimization.

        @param[in] print_frequency Non-negative `int` that fits a signed 32-bit
        C `int`. Booleans are rejected.
        @return `None`.
        @throws TypeError If `print_frequency` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is negative.
        """
        _initialize_prototypes()

        c_print_frequency: ctypes.c_int = ctypes.c_int(
            require_c_int(print_frequency, "print_frequency")
        )

        lib().apo_cuda_minimizer_set_print_frequency(
            self.minimizer_handle, c_print_frequency
        )

        return

    def setEnergyTolerance(self, tolerance: float) -> None:
        """
        @brief Sets the energy tolerance.

        A minimization stops when the energy change of a cycle is within the
        tolerance; each method documents its exact test. With zero, steepest
        descent never stops on this test, and ABNR stops only when the energy
        is unchanged.

        @param[in] tolerance Value converted to C `double`, in kilocalories per
        mole. It must be finite and non-negative.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is not finite or is
        negative.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double(tolerance)

        lib().apo_cuda_minimizer_set_energy_tolerance(
            self.minimizer_handle, c_tolerance
        )

        return

    def setGradientTolerance(self, tolerance: float) -> None:
        """
        @brief Sets the gradient tolerance.

        A minimization stops when the RMS gradient is within the tolerance; each
        method documents its exact test. With zero, steepest descent never stops
        on this test, and ABNR stops only on a zero gradient.

        @param[in] tolerance Value converted to C `double`, in kilocalories per
        mole per angstrom. It must be finite and non-negative.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is not finite or is
        negative.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double(tolerance)

        lib().apo_cuda_minimizer_set_gradient_tolerance(
            self.minimizer_handle, c_tolerance
        )

        return

    def setStepTolerance(self, tolerance: float) -> None:
        """
        @brief Sets the step tolerance.

        A minimization stops when its step is within the tolerance: steepest
        descent tests its step size, and ABNR the length of its last step. With
        zero, the test never stops a minimization.

        @param[in] tolerance Value converted to C `double`, in angstroms. It
        must be finite and non-negative.
        @return `None`.
        @throws TypeError If conversion fails.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the value is not finite or is
        negative.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double(tolerance)

        lib().apo_cuda_minimizer_set_step_tolerance(self.minimizer_handle, c_tolerance)

        return

    def setOutputFile(self, path: FilePath | None) -> None:
        """
        @brief Selects where the energy tables and messages go.

        A path is converted with `os.fsencode()` through the package helper and
        copied by native code. The file is created or truncated now, and every
        later minimization appends to it until the next call. `None` selects
        standard output.

        @param[in] path Filesystem path of the output file, or `None`. A path
        must encode to a nonempty string.
        @return `None`.
        @throws TypeError If `path` is not accepted by `os.fsencode()`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if the path is empty, or
        `APO_STATUS_RUNTIME_ERROR` if the file cannot be opened for writing,
        in which case the output is standard output.
        """
        _initialize_prototypes()

        c_path: ctypes.c_char_p = ctypes.c_char_p(
            None if path is None else encode_path(path)
        )

        lib().apo_cuda_minimizer_set_output_file(self.minimizer_handle, c_path)

        return

    def getStepSize(self) -> float:
        """
        @brief Returns the initial step size.

        @return The step size in angstroms.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the C ABI getter fails.
        """
        _initialize_prototypes()

        c_step_size: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_step_size(
            ctypes.byref(c_step_size), self.minimizer_handle
        )

        return float(c_step_size.value)

    def getPrintFrequency(self) -> int:
        """
        @brief Returns the number of cycles between `MINI` tables.

        @return The print frequency; zero writes no `MINI` table.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the C ABI getter fails.
        """
        _initialize_prototypes()

        c_print_frequency: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_minimizer_get_print_frequency(
            ctypes.byref(c_print_frequency), self.minimizer_handle
        )

        return int(c_print_frequency.value)

    def getEnergyTolerance(self) -> float:
        """
        @brief Returns the energy tolerance.

        @return The tolerance in kilocalories per mole.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the C ABI getter fails.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_energy_tolerance(
            ctypes.byref(c_tolerance), self.minimizer_handle
        )

        return float(c_tolerance.value)

    def getGradientTolerance(self) -> float:
        """
        @brief Returns the gradient tolerance.

        @return The tolerance in kilocalories per mole per angstrom.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the C ABI getter fails.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_gradient_tolerance(
            ctypes.byref(c_tolerance), self.minimizer_handle
        )

        return float(c_tolerance.value)

    def getStepTolerance(self) -> float:
        """
        @brief Returns the step tolerance.

        @return The tolerance in angstroms.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If the C ABI getter fails.
        """
        _initialize_prototypes()

        c_tolerance: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_step_tolerance(
            ctypes.byref(c_tolerance), self.minimizer_handle
        )

        return float(c_tolerance.value)

    def getMinimizationWallTime(self) -> float:
        """
        @brief Returns the wall-clock time of the last completed minimization.

        @return A new Python `float`: the seconds that the last completed
        `minimize()` call took after its argument and readiness checks,
        or zero before the first completed call.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_wall_time: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_minimization_wall_time(
            ctypes.byref(c_wall_time), self.minimizer_handle
        )

        return float(c_wall_time.value)

    def getTotalMinimizationWallTime(self) -> float:
        """
        @brief Returns the wall-clock time of every completed minimization.

        @return A new Python `float`: the sum of
        `getMinimizationWallTime()` over the completed calls, in seconds;
        a call that fails adds nothing.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_wall_time: ctypes.c_double = ctypes.c_double()

        lib().apo_cuda_minimizer_get_total_minimization_wall_time(
            ctypes.byref(c_wall_time), self.minimizer_handle
        )

        return float(c_wall_time.value)

    def minimize(self, num_steps: int) -> MinimizationExitReason:
        """
        @brief Minimizes the energy of the attached context.

        The holonomic-constraint lists follow the context's constraint setting
        and fixed atoms at the time of the call.

        @param[in] num_steps Positive maximum number of cycles, as an `int` that
        fits a signed 32-bit C `int`. Booleans are rejected.
        @return Why the minimization stopped.
        @throws TypeError If `num_steps` is not an `int` or is a `bool`.
        @throws ValueError If the value does not fit a C `int`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError With native status
        `APO_STATUS_INVALID_ARGUMENT` if `num_steps` is not positive or every
        atom is fixed, `APO_STATUS_NOT_INITIALIZED` if no context is attached
        or its force manager is not initialized, `APO_STATUS_NOT_IMPLEMENTED`
        for a composite force manager, `APO_STATUS_CUDA_ERROR` for a CUDA
        failure, or
        `APO_STATUS_RUNTIME_ERROR` if SHAKE does not converge, ABNR cannot
        diagonalize its second-derivative matrix, or the output cannot be
        written.
        @warning A minimization is not transactional. After a failure, the
        context can hold the coordinates of a trial point.
        """
        _initialize_prototypes()

        c_num_steps: ctypes.c_int = ctypes.c_int(require_c_int(num_steps, "num_steps"))
        c_exit_reason: ctypes.c_int = ctypes.c_int()

        lib().apo_cuda_minimizer_minimize(
            ctypes.byref(c_exit_reason), self.minimizer_handle, c_num_steps
        )

        return MinimizationExitReason(c_exit_reason.value)
