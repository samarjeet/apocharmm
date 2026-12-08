# Timer and Timer Report {#timer}

[TOC]

## Purpose

The timing subsystem measures where a run spends its time and prints a report
when the program ends. `apocharmm.Timer` measures the elapsed (wall-clock)
time and the processor time of any stretch of a script.
`apocharmm.TimerProfile` collects the time of the set-up calls, the dynamics,
the subscriber output, and the minimizations, and prints the report in three
sections: the timer profile, one throughput line per integrator, and the job
accounting.

The profile and the job accounting have the layout of the timer profile and
the job-accounting block that CHARMM prints when it stops, so the two programs'
timings can be read side by side. The throughput lines and the `TIMER>` lines
of `Timer` are apoCHARMM's own.

## Restrictions

- The report times apoCHARMM's own calls. The script's own work appears only in
  the `Other:` column of `Total time`.
- A process that a signal ends, such as Ctrl-C during `propagate()`, prints no
  report.
- A timer is not thread-safe: use each timer from one thread at a time.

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
    - `Output`: the subscriber callbacks of those calls, at the start of each
      run, at every update, and at the end of each run.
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

## Data and Units

Times are in seconds. The throughput lines give simulated times in nanoseconds
and rates in nanoseconds per day. The processor time counts every thread of
the process. While the host waits for the GPU, the CUDA runtime usually spins,
so the processor time of GPU work is close to its elapsed time.

## Behavior and Limitations

Timing costs nothing measurable. The integrators read the clocks at the start
and end of each `propagate()` call and around each subscriber callback, after
the synchronization that ends the run start and every step; they add no
synchronization or CUDA event inside a step, and no step is timed on its own.
The minimizers read the clocks at the start and end of each `minimize()` call,
after the final neighbor-list rebuild's synchronization. Nothing prints before
the report.

`TimerProfile.printReport()` does not change the setting, so while the report
is enabled, a report printed during the run is followed by the report at exit.

Python and the native library buffer standard output separately.
`Timer.print()` and `TimerProfile.printReport()` flush Python's standard
output first, so their lines follow the script's earlier output even when the
output goes to a file; the report at exit follows all of the script's output.

The clock starts when the library is loaded. In Python that is the first call
into apoCHARMM, so importing the package alone starts nothing and prints no
report. A process that a signal ends, such as Ctrl-C during `propagate()`,
prints no report.

The Python `Timer` owns its handle: `close()`, `destroy()`, and the end of a
`with` block release it, without stopping or printing the timer.

## Related Examples

- [NPT Dynamics with the Langevin Piston](@ref example_npt_langevin_piston)
  times its heating and equilibration with `Timer` objects. Every example
  script ends with the timer report.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) report their completed calls,
  their wall times, and their names.
- [CUDA Minimizers](@ref cuda_minimizers) report their completed calls and
  their wall times.
- [Subscriber](@ref subscriber) callbacks make up the Output row.
- [CharmmContext](@ref charmm_context) and
  [ForceManager](@ref force_manager) set-up calls make up Context setup.

## Reference

- Python: [apocharmm.Timer](@ref python_timer) and
  [apocharmm.TimerProfile](@ref python_timer_profile).
- The native classes, the C ABI, ownership, errors, and how to add a row:
  [Timer Internals](@ref timer_internals).
