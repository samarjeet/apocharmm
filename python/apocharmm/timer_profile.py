# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

"""
@brief Provides the Python interface to the timer report.

`TimerProfile` turns the report at exit on or off and prints it on request.

@anchor python_timer_profile_module
@see timer
"""

import ctypes
import sys

from ._lib import lib
from .error import configure_status_function

_prototypes_initialized: bool = False


def _initialize_prototypes() -> None:
    global _prototypes_initialized

    if _prototypes_initialized:
        return

    configure_status_function(
        lib().apo_timer_profile_set_report_enabled,
        [ctypes.c_bool],
        "TimerProfile.setReportEnabled(enabled)",
    )

    configure_status_function(
        lib().apo_timer_profile_is_report_enabled,
        [ctypes.POINTER(ctypes.c_bool)],
        "TimerProfile.isReportEnabled()",
    )

    configure_status_function(
        lib().apo_timer_profile_print_report,
        [],
        "TimerProfile.printReport()",
    )

    _prototypes_initialized = True

    return


class TimerProfile:
    """
    @brief Controls the timer report that apoCHARMM prints at exit.

    The report holds the timer profile (set-up, dynamics, output, and
    minimization times), one throughput line per integrator that took steps,
    and the job accounting. The package turns the report on when it loads the
    native library, so every script prints it when it exits;
    `setReportEnabled(False)` turns it off. The native library prints the
    report after the interpreter has flushed the script's own output. A process
    that a signal ends prints no report.

    The class has only static methods.

    @anchor python_timer_profile
    @see timer
    """

    @staticmethod
    def setReportEnabled(enabled: bool) -> None:
        """
        @brief Turns the report at exit on or off.

        @param[in] enabled Whether the report prints at exit, converted with
        `ctypes.c_bool`.
        @return `None`.
        @throws ApoCharmmError With native status `APO_STATUS_RUNTIME_ERROR` if
        the exit handler cannot be registered.
        """
        _initialize_prototypes()

        lib().apo_timer_profile_set_report_enabled(ctypes.c_bool(enabled))

        return

    @staticmethod
    def isReportEnabled() -> bool:
        """
        @brief Reports whether the report prints at exit.

        @return `True` after the package loaded the library, until
        `setReportEnabled(False)`.
        @throws ApoCharmmError If the native call fails.
        """
        _initialize_prototypes()

        c_enabled: ctypes.c_bool = ctypes.c_bool()

        lib().apo_timer_profile_is_report_enabled(ctypes.byref(c_enabled))

        return bool(c_enabled.value)

    @staticmethod
    def printReport() -> None:
        """
        @brief Writes the report for the time so far to standard output.

        The report at exit stays as set. The native library writes the report,
        so the method first flushes `sys.stdout` to keep it after the script's
        earlier output.

        @return `None`.
        @throws ApoCharmmError If the native call fails.
        """
        _initialize_prototypes()

        # Python and the native library buffer standard output separately.
        sys.stdout.flush()

        lib().apo_timer_profile_print_report()

        return
