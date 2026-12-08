# Timer Internals {#timer_internals}

[TOC]

This page covers the native `Timer` and `TimerProfile` classes, the C ABI,
ownership, errors, and the implementation. The report and Python usage are
described on the [Timer and Timer Report](@ref timer) page.

## Native C++ Usage

A C++ program prints the report only when it turns it on:

```cpp
#include "Timer.h"
#include "TimerProfile.h"

int main() {
  TimerProfile::setReportEnabled(true);

  Timer timer;
  timer.start();
  // ... set up and propagate ...
  timer.stop();
  timer.print("Dynamics");

  return 0;
}
```

The test executables leave it off, so they print no report.

## Ownership and Lifetime

A native [Timer](@ref Timer) is a plain value with no resources.
[TimerProfile](@ref TimerProfile) has only static members; its profile is
created when the library is loaded, which starts the total time, and lives
until the program ends. Each copy of the library in a process can keep its own
profile; the test executables, for example, link apoCHARMMlib both directly and
through `libapocharmm_c.so`.

The first `setReportEnabled(true)` registers a `std::atexit()` handler, which
prints the report at exit while it is enabled. No static destructor prints.
`printReport()` does not change the setting, so while the report is enabled, a
report printed during the run is followed by the report at exit.

The C ABI handle `apo_timer` owns a shared native timer; release it with
`apo_timer_destroy()`. The Python `Timer` owns its handle: `close()`,
`destroy()`, and the end of a `with` block release it, without stopping or
printing the timer. `TimerProfile` has only static methods in every
language.

A timer is not thread-safe: use each timer from one thread at a time. The
profile may be updated and printed from any thread. Each thread nests its own
set-up calls, and a lock serializes the updates and the reading of the profile
for each report. Calls on different threads count independently, so concurrent
calls can add up to more than the elapsed time. The report at exit does not wait
for the lock, because a lock that is never released, such as one that `fork()`
copied while another thread held it, would hang the exit; if another thread
holds the lock at that moment, the report is left out.

## Data

`TimerProfile::addPropagation()` takes the simulated time in picoseconds, the
unit of the integrators' time step. The elapsed time comes from
`std::chrono::steady_clock` and the processor time from `std::clock()`, which
counts every thread of the process.

## Errors

### Native C++

`Timer::formatDuration()` throws [ApoCharmmError](@ref ApoCharmmError) with
`ApoCharmmErrorCode::InvalidArgument` for a non-finite or negative duration.
`TimerProfile::setReportEnabled(true)` throws `ApoCharmmErrorCode::Runtime` if
the exit handler cannot be registered. `TimerProfile::addTime()` throws
`ApoCharmmErrorCode::InvalidArgument` for a negative or NaN time or a row that
the profile does not list, and so does the
[TimerProfile::Scope](@ref TimerProfile::Scope) constructor for such a row.
`TimerProfile::addPropagation()` throws it for a null name, a step count that is
not positive, a negative or NaN time, or an unknown record. The profile is then
unchanged. An error while the report prints at exit is dropped, because an
exception must not leave an exit handler.

### C ABI

The timer functions return `APO_STATUS_INVALID_ARGUMENT` for a `NULL` handle, a
handle without a native timer, or a `NULL` output, and
`apo_timer_profile_is_report_enabled()` returns it for a `NULL` output.
`apo_timer_profile_set_report_enabled()` returns `APO_STATUS_RUNTIME_ERROR` when
the exit handler cannot be registered. After a nonzero status, call
[apo_last_error()](@ref apo_last_error) immediately on the same thread.
`apo_timer_print()` accepts a `NULL` label like an empty one.

### Python

`Timer.print()` raises `TypeError` for a label that is not a `str`, and every
method of a closed `Timer` raises `RuntimeError`. Nonzero C ABI statuses are
raised as [apocharmm.ApoCharmmError](@ref python_apocharmm_error_class).

## Developer Architecture

The native declarations are in `include/Timer.h` and
`include/TimerProfile.h`, and the implementations in `src/Timer.cpp` and
`src/TimerProfile.cpp`. The C ABI is declared in
`capi/include/apocharmm_c/Timer.h` and `capi/include/apocharmm_c/TimerProfile.h`,
implemented under `capi/src/apocharmm_c/`, and the timer handle is defined in
`capi/private_include/apocharmm_c/detail/TimerHandle.h`. The Python wrappers
are `python/apocharmm/timer.py` and `python/apocharmm/timer_profile.py`, and
`python/apocharmm/_lib.py` turns the report on right after it loads the
library.

One table in `src/TimerProfile.cpp`, `ROWS`, lists every
[TimerProfile::Row](@ref TimerProfile::Row) with its label and its group row, in
the order of the report: a group's rows come right before it, and a group names
itself as its group. The profile keeps one time per row, and one loop prints the
rows in the order of `ROWS`.

A set-up call reports itself with a local
[TimerProfile::Scope](@ref TimerProfile::Scope) at its top. The scope's
destructor adds the call's time unless an exception is leaving it. Each scope
links to the scope it is nested in on its thread, and when it ends, the outer
scope leaves its time out unless the outer row is its group row. Scopes belong
only in set-up calls, never in code that `propagate()` or `minimize()` runs.
`propagate()` measures the call and its subscriber callbacks
(`onPropagationStart()`, `update()`, and `onPropagationEnd()`) with two `Timer`
objects; when the call completes, it adds them to `Dynamics total` and `Output`
with `TimerProfile::addTime()` and its steps to the integrator's throughput
record with `TimerProfile::addPropagation()`, which finds the record by the
index the integrator stores. `minimize()` adds its time to `Minimization total`
with `TimerProfile::addTime()`. One lock guards the row times, the records, and
the setting.

To add a row, add it to `TimerProfile::Row` in `include/TimerProfile.h` and give
it a line in `ROWS`: its row, its label of at most 20 characters, and its group
row, placed before the group's own line. Then time a set-up call with a
`TimerProfile::Scope`, or measure the work with a `Timer` and add it with
`TimerProfile::addTime()` when the call completes, so that a failed call counts
nothing. `addTime()` does not pause an enclosing scope, so call it outside
set-up scopes; otherwise the time counts in two rows. A new group gets its own
line after its rows, names itself as its group, and ends with a dashed line in
the report. The table has two levels, groups and their rows, under `Total time`,
and a scope counts toward its group row only when it sits directly inside a
scope of that group.

The native tests are in `test/unittests/unittest-timer.cpp`, the C ABI tests
in `test/unittests/unittest-capiTimer.cpp`, and the Python tests in
`test/pytest/python_api_timer.py`; the integrator and minimizer tests check
the wall-time getters and the names. `examples/npt_langevin_piston.py` times its
heating and equilibration with `Timer`.

## Reference

### Native C++

- [Timer](@ref Timer)
- [TimerProfile](@ref TimerProfile)

### C ABI

- [apo_timer](@ref c_apo_timer)
- [apo_timer_profile_set_report_enabled](@ref apo_timer_profile_set_report_enabled)
- [apo_timer_profile_is_report_enabled](@ref apo_timer_profile_is_report_enabled)
- [apo_timer_profile_print_report](@ref apo_timer_profile_print_report)

### Related subsystems

- [ApoCharmmError Internals](@ref apocharmm_error_internals) documents native
  error categories, C ABI status mapping, and Python exception behavior.
