# Timer and Timer Report {#timer}

## Purpose

The timing subsystem measures where a run spends its time and prints a report
when the program ends. [Timer](@ref Timer) measures the elapsed (wall-clock)
time and the processor time of any stretch of a script.
[TimerProfile](@ref TimerProfile) collects the time of the set-up calls, the
dynamics, the subscriber output, and the minimizations, and prints the report
in three sections: the timer profile, one throughput line per integrator, and
the job accounting.

The profile and the job accounting have the layout of the timer profile and
the job-accounting block that CHARMM prints when it stops, so the two programs'
timings can be read side by side. The throughput lines and the `TIMER>` lines
of `Timer` are apoCHARMM's own.

## Quick Start

Every Python script that calls into apoCHARMM prints the report when it exits;
nothing has to be turned on. A `Timer` times parts of the script:

```{.py}
import apocharmm as apo

timer = apo.Timer()

timer.start()
integrator.propagate(50000)
timer.stop()
timer.print("Heating")
```

`print()` writes one line, for example:

```text
 TIMER> Heating: ELAPSED TIME= 2 MINUTES 5.30 SECONDS  CPU TIME= 2 MINUTES 4.95 SECONDS
```

When the script ends, the report follows all of its output:

```text
$$$$$$  New timer profile $$$$$
      Input files                     0.42 Other:            0.00
      Context setup                   3.18 Other:            0.00
      Integrator setup                0.95 Other:            0.00
      Minimizer setup                 0.00 Other:            0.00
   Setup                           4.55 Other:            0.00
 --------------------------------------------------------------
      Output                         12.40 Other:            0.00
   Dynamics total               1843.27 Other:         1830.87
 --------------------------------------------------------------
   Minimization total              6.71 Other:            0.00
 --------------------------------------------------------------
 Total time                   1856.02 Other:            1.49
 --------------------------------------------------------------
 CudaLangevinPistonIntegrator 1: 150000 steps, 0.300 ns simulated, 33.7 ns/day
 CudaLangevinPistonIntegrator 2: 210000 steps, 0.420 ns simulated, 33.7 ns/day
 Dynamics total: 360000 steps, 0.720 ns simulated, 33.7 ns/day
 --------------------------------------------------------------
                    $$$$$ JOB ACCOUNTING INFORMATION $$$$$
                     ELAPSED TIME: 30 MINUTES 56.02 SECONDS
                         CPU TIME: 30 MINUTES 55.87 SECONDS
```

`apo.TimerProfile.setReportEnabled(False)` turns the report off, and
`apo.TimerProfile.printReport()` prints it at any time.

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

## The Report

### Timer profile

The profile lists these rows, each with its time in seconds:

- `Total time`: from the moment the library was loaded to the report.
  - `Setup`: the sum of its four rows.
    - `Input files`: reading PSF, parameter, CHARMM coordinate, PDB, CHARMM
      velocity, and restart files. Only the reading counts: the PSF reader's
      later topology set-up does not.
    - `Context setup`: constructing contexts and force managers, initializing
      force managers, and the context calls that load state (`setPsf()`,
      `setPrm()`, `setForceManager()`, `setCoordinates()`,
      `setCoordinatesCharges()`, `setCharges()`, `setMasses()`,
      `setVelocities()`, `setVelocitiesInverseMasses()`,
      `assignVelocitiesAtTemperature()`, `setPeriodicBoundaryCondition()`,
      `setFixedAtoms()`), and the first neighbor list after a force manager is
      initialized. `setBoxDimensions()` itself is not timed, because the
      Langevin piston calls it in every step; the initialization it can
      trigger is.
    - `Integrator setup`: attaching a context to an integrator,
      `initialize()`, and restart loading.
    - `Minimizer setup`: attaching a context to a minimizer.
  - `Dynamics total`: the `propagate()` calls that completed, from the end of
    their argument checks to the end of their last subscriber callback.
    - `Output`: the subscriber callbacks of those calls, `onPropagationStart()`,
      `update()`, and `onPropagationEnd()`.
  - `Minimization total`: the `minimize()` calls that completed.

Each group's rows come before the group, and a dashed line ends each group. The
`Other:` column shows the part of a group's time that its rows do not cover, or
zero when its rows have no time; when the rows' time exceeds the group's own,
the group shows the rows' time and zero. A row without measured time, at most
0.1 microseconds, is left out, and so is a group without measured time; a row
with less than 0.005 seconds shows 0.00.

A call that fails partway counts nothing: a `propagate()` that throws adds
neither its time nor its output, and neither does a set-up call that throws.
Their time stays in `Total time`'s `Other:` column, together with the time spent
outside apoCHARMM's calls, such as the script's own work and the GPU start-up of
the first CUDA call. Calls that completed inside a failed call keep their time;
for example, a restart file that was read before restart loading failed still
counts as `Input files`.

The set-up rows nest exclusively. A set-up call inside a set-up call of
another row pauses the outer call, so reading a restart file during restart
loading counts as `Input files`, not `Integrator setup`. A set-up call inside
a call of the same row counts once.

### Throughput

One line follows for each integrator that took steps:

```text
 <name> <n>: N steps, X.XXX ns simulated, Y.Y ns/day
```

`<name>` is the integrator's `getIntegratorName()`, and `<n>` numbers the
integrators of a class in the order of their first completed `propagate()` call.
The steps and the simulated time add up the completed calls, the simulated time
with each call's time step, and the rate divides the simulated time by the
calls' wall time. A `Dynamics total:` line then gives the sums over every
integrator. The section is left out when no integrator took steps.

### Job accounting

The last section gives the elapsed time and the processor time since the
library was loaded. A duration lists every unit from the largest down to
seconds, with hours as the largest unit, and a duration under a second is
given in milliseconds:

```text
16 HOURS 40 MINUTES 0.00 SECONDS
1 HOUR 0 MINUTES 0.00 SECONDS
2 MINUTES 5.30 SECONDS
12.34 SECONDS
850.25 MILLISECONDS
```

One hour and one minute are singular. The units follow the value rounded to
the two printed decimals, so 59.999 seconds read `1 MINUTE 0.00 SECONDS`.

## Timer

A timer adds up the intervals between `start()` and `stop()`;
`getElapsedTime()` and `getCpuTime()` return the totals in seconds and include
a running interval. A `start()` while the timer runs keeps the first start
time, and a `stop()` while it is stopped adds nothing. `reset()` stops the
timer and zeroes both totals. `print(label)` writes

```text
 TIMER> <label>: ELAPSED TIME= <duration>  CPU TIME= <duration>
```

with the durations in the job accounting's format, or
` TIMER> ELAPSED TIME= ...` without a label.

The integrators and minimizers also report their own wall times:
`getPropagationWallTime()` and `getTotalPropagationWallTime()` give the last
and the summed completed `propagate()` calls, and `getMinimizationWallTime()`
and `getTotalMinimizationWallTime()` the same for `minimize()`, in seconds.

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

## Data and Units

Times are in seconds. The throughput lines give simulated times in nanoseconds
and rates in nanoseconds per day; `TimerProfile::addPropagation()` takes the
simulated time in picoseconds, the unit of the integrators' time step. The
elapsed time comes from `std::chrono::steady_clock` and the processor time from
`std::clock()`, which counts every thread of the process. While the host waits
for the GPU, the CUDA runtime usually spins, so the processor time of GPU work
is close to its elapsed time.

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

## Important Behavior and Limitations

Timing costs nothing measurable. The integrators read the clocks at the start
and end of each `propagate()` call and around each subscriber callback, after
the synchronization that ends the run start and every step; they add no
synchronization or CUDA event inside a step, and no step is timed on its own.
The minimizers read the clocks at the start and end of each `minimize()` call,
after the final neighbor-list rebuild's synchronization. Nothing prints before
the report.

Python and the native library buffer standard output separately.
`Timer.print()` and `TimerProfile.printReport()` flush Python's standard
output first, so their lines follow the script's earlier output even when the
output goes to a file; the report at exit follows all of the script's output.

The clock starts when the library is loaded. In Python that is the first call
into apoCHARMM, so importing the package alone starts nothing and prints no
report. A process that a signal ends, such as Ctrl-C during `propagate()`,
prints no report.

## Related Subsystems

- [CUDA Integrators](@ref cuda_integrators) report their completed calls,
  their wall times, and their names.
- [CUDA Minimizers](@ref cuda_minimizers) report their completed calls and
  their wall times.
- [Subscriber](@ref subscriber) callbacks make up the Output row.
- [CharmmContext](@ref charmm_context) and
  [ForceManager](@ref force_manager) set-up calls make up Context setup.
- [ApoCharmmError](@ref apocharmm_error) documents native error categories,
  C ABI status mapping, and Python exception behavior.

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
`propagate()` measures the call and its subscriber callbacks with two `Timer`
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
the wall-time getters and the names. `example/npt_langevin_piston.py` times its
heating and equilibration with `Timer`.

## API Reference

### Native C++

- [Timer](@ref Timer)
- [TimerProfile](@ref TimerProfile)

### C ABI

- [apo_timer](@ref c_apo_timer)
- [apo_timer_profile_set_report_enabled](@ref apo_timer_profile_set_report_enabled)
- [apo_timer_profile_is_report_enabled](@ref apo_timer_profile_is_report_enabled)
- [apo_timer_profile_print_report](@ref apo_timer_profile_print_report)

### Python

- [apocharmm.Timer](@ref python_timer)
- [apocharmm.TimerProfile](@ref python_timer_profile)
