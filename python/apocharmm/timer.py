# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

"""
@brief Provides the Python timer.

`Timer` owns a native timer that adds up the elapsed time and the processor
time of its start-stop intervals.

@anchor python_timer_module
@see timer
"""

import ctypes
import sys

from ._base import _ApoObject
from ._lib import lib
from .error import configure_status_function

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_timer_create,
        [ctypes.POINTER(ctypes.c_void_p)],
        "Timer construction",
    )

    lib().apo_timer_destroy.argtypes = [ctypes.c_void_p]
    lib().apo_timer_destroy.restype = None

    configure_status_function(
        lib().apo_timer_start,
        [ctypes.c_void_p],
        "Timer.start()",
    )

    configure_status_function(
        lib().apo_timer_stop,
        [ctypes.c_void_p],
        "Timer.stop()",
    )

    configure_status_function(
        lib().apo_timer_reset,
        [ctypes.c_void_p],
        "Timer.reset()",
    )

    configure_status_function(
        lib().apo_timer_is_running,
        [ctypes.POINTER(ctypes.c_bool), ctypes.c_void_p],
        "Timer.isRunning()",
    )

    configure_status_function(
        lib().apo_timer_get_elapsed_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "Timer.getElapsedTime()",
    )

    configure_status_function(
        lib().apo_timer_get_cpu_time,
        [ctypes.POINTER(ctypes.c_double), ctypes.c_void_p],
        "Timer.getCpuTime()",
    )

    configure_status_function(
        lib().apo_timer_print,
        [ctypes.c_void_p, ctypes.c_char_p],
        "Timer.print(label)",
    )

    _prototypes_initialized = True

    return


class Timer(_ApoObject):
    """
    @brief Measures elapsed time and processor time over start-stop intervals.

    A timer adds up the elapsed (wall-clock) time and the processor time of
    every interval between `start()` and `stop()`; while an interval runs, the
    getters include it. A `start()` while the timer runs keeps the first start
    time, and a `stop()` while it is stopped adds nothing. The processor time
    counts the whole process, so under the CUDA runtime's spin-wait it is close
    to the elapsed time of GPU work.

    The wrapper owns one C handle. `close()`, `destroy()`, and context-manager
    exit release it; they do not stop or print the timer. Calling a method after
    closure raises `RuntimeError`.

    The wrapper provides no internal synchronization. Do not use one timer from
    several threads at once.

    @anchor python_timer
    @see timer
    """

    _destroy_function_name = "apo_timer_destroy"

    def __init__(self) -> None:
        """
        @brief Constructs a stopped timer with no accumulated time.

        @throws ApoCharmmError With native status `APO_STATUS_RUNTIME_ERROR` if
        native allocation fails.
        @throws RuntimeError If `APOCHARMM_LIBRARY_PATH` is unset or empty, or
        native construction reports success but produces a NULL handle.
        @throws OSError If the configured apoCHARMM C ABI shared library cannot
        be loaded.
        """
        _initialize_prototypes()
        super().__init__()

        handle: ctypes.c_void_p = ctypes.c_void_p()

        lib().apo_timer_create(ctypes.byref(handle))

        if handle.value is None:
            raise RuntimeError(
                "apo_timer_create returned success but produced a NULL handle"
            )

        self._handle = handle

        return

    def start(self) -> None:
        """
        @brief Starts an interval; a call while the timer runs is ignored.

        @return `None`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation fails.
        """
        _initialize_prototypes()

        lib().apo_timer_start(self.handle)

        return

    def stop(self) -> None:
        """
        @brief Ends the running interval and adds it to the accumulated times.

        A call while the timer is stopped is ignored.

        @return `None`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation fails.
        """
        _initialize_prototypes()

        lib().apo_timer_stop(self.handle)

        return

    def reset(self) -> None:
        """
        @brief Stops the timer and zeroes the accumulated times.

        @return `None`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation fails.
        """
        _initialize_prototypes()

        lib().apo_timer_reset(self.handle)

        return

    def isRunning(self) -> bool:
        """
        @brief Reports whether an interval is running.

        @return `True` from `start()` until the next `stop()` or `reset()`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_running: ctypes.c_bool = ctypes.c_bool()

        lib().apo_timer_is_running(ctypes.byref(c_running), self.handle)

        return bool(c_running.value)

    def getElapsedTime(self) -> float:
        """
        @brief Returns the accumulated elapsed time.

        @return A new Python `float` in seconds: the wall-clock time of the
        completed intervals plus the running interval.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_elapsed_time: ctypes.c_double = ctypes.c_double()

        lib().apo_timer_get_elapsed_time(ctypes.byref(c_elapsed_time), self.handle)

        return float(c_elapsed_time.value)

    def getCpuTime(self) -> float:
        """
        @brief Returns the accumulated processor time.

        @return A new Python `float` in seconds: the processor time of the
        whole process over the completed intervals plus the running interval.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation or output fails.
        """
        _initialize_prototypes()

        c_cpu_time: ctypes.c_double = ctypes.c_double()

        lib().apo_timer_get_cpu_time(ctypes.byref(c_cpu_time), self.handle)

        return float(c_cpu_time.value)

    def print(self, label: str = "") -> None:
        """
        @brief Writes the accumulated times to standard output.

        The line reads
        ` TIMER> <label>: ELAPSED TIME= <duration>  CPU TIME= <duration>`, or
        ` TIMER> ELAPSED TIME= <duration>  CPU TIME= <duration>` for an empty
        label, with durations such as `2 MINUTES 5.30 SECONDS` or
        `850.25 MILLISECONDS`. The native library writes the line, so the
        method first flushes `sys.stdout` to keep it after the script's earlier
        output.

        @param[in] label Text that names the timed work; empty for none. It is
        encoded as UTF-8.
        @return `None`.
        @throws TypeError If `label` is not a `str`.
        @throws RuntimeError If the wrapper has been closed.
        @throws ApoCharmmError If native validation fails.
        """
        _initialize_prototypes()

        if not isinstance(label, str):
            raise TypeError("label must be a str")

        c_label: ctypes.c_char_p = ctypes.c_char_p(label.encode("utf-8"))

        # Python and the native library buffer standard output separately.
        sys.stdout.flush()

        lib().apo_timer_print(self.handle, c_label)

        return
