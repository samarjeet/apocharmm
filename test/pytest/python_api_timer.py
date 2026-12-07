# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

from __future__ import annotations

import sys

import apocharmm as apo

import apo_test_helpers as apo_test


def spin(timer: apo.Timer, seconds: float) -> None:
    # The busy wait gives the interval both elapsed and processor time.
    while timer.getElapsedTime() < seconds:
        pass

    return


def check_timer() -> None:
    print("Checking Timer...")

    timer = apo.Timer()

    apo_test.assert_equal("Timer.isRunning default", timer.isRunning(), False)
    apo_test.assert_equal("Timer.getElapsedTime default", timer.getElapsedTime(), 0.0)
    apo_test.assert_equal("Timer.getCpuTime default", timer.getCpuTime(), 0.0)

    timer.start()
    apo_test.assert_equal("Timer.isRunning after start", timer.isRunning(), True)
    spin(timer, 0.02)

    # A second start keeps the first start time.
    timer.start()
    spin(timer, 0.04)
    timer.stop()
    apo_test.assert_equal("Timer.isRunning after stop", timer.isRunning(), False)

    elapsed_time: float = timer.getElapsedTime()
    if elapsed_time < 0.04:
        raise AssertionError(f"Timer.getElapsedTime is too short: {elapsed_time}")
    if not timer.getCpuTime() > 0.0:
        raise AssertionError("Timer.getCpuTime is not positive after a busy wait")

    # A second stop adds nothing.
    timer.stop()
    apo_test.assert_equal(
        "Timer.getElapsedTime after a second stop",
        timer.getElapsedTime(),
        elapsed_time,
    )

    timer.print("Heating")
    timer.print()

    apo_test.expect_exception(
        "Timer.print rejects a non-str label",
        TypeError,
        lambda: timer.print(1),
    )

    timer.reset()
    apo_test.assert_equal("Timer.isRunning after reset", timer.isRunning(), False)
    apo_test.assert_equal(
        "Timer.getElapsedTime after reset", timer.getElapsedTime(), 0.0
    )
    apo_test.assert_equal("Timer.getCpuTime after reset", timer.getCpuTime(), 0.0)

    timer.close()

    apo_test.expect_exception(
        "closed Timer rejects use",
        RuntimeError,
        lambda: timer.start(),
    )

    # A with block closes the handle; it does not stop or print the timer.
    with apo.Timer() as scoped_timer:
        scoped_timer.start()

    apo_test.expect_exception(
        "Timer closed by a with block rejects use",
        RuntimeError,
        lambda: scoped_timer.getElapsedTime(),
    )

    return


def check_timer_profile() -> None:
    print("Checking TimerProfile...")

    # The package turns the report on when it loads the library.
    apo_test.assert_equal(
        "TimerProfile.isReportEnabled after loading",
        apo.TimerProfile.isReportEnabled(),
        True,
    )

    apo.TimerProfile.setReportEnabled(False)
    apo_test.assert_equal(
        "TimerProfile.isReportEnabled after turning it off",
        apo.TimerProfile.isReportEnabled(),
        False,
    )

    apo.TimerProfile.setReportEnabled(True)

    # An explicit report keeps the report at exit.
    apo.TimerProfile.printReport()
    apo_test.assert_equal(
        "TimerProfile.isReportEnabled after printReport",
        apo.TimerProfile.isReportEnabled(),
        True,
    )

    return


def main(argc: int, argv: list[str]) -> int:
    check_timer()
    check_timer_profile()

    print(
        "\033[32m"
        + "PASS: Timer and TimerProfile Python API tests completed."
        + "\033[0m"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(len(sys.argv), sys.argv))
