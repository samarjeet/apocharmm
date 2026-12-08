# Restarting a Run {#example_restart}

`examples/restart.py` runs Nose-Hoover dynamics of the water box, saves a
restart file, and then continues from that file with a new context and a new
integrator.

## Running the Script

```text
python3 examples/restart.py
```

## The Script

@include restart.py

## What to Look For

- `run0()` has the set-up of
  [NVT Dynamics with Nose-Hoover](@ref example_nvt_nose_hoover): 10,000 steps
  that write a frame to `tmp_nvt_nose_hoover_0.dcd` every 1000 steps and end by
  writing `tmp_nvt_nose_hoover_0.rst`.
- `run1()` builds a new context from the same input files and a new
  integrator. After attaching the context, it calls
  `initializeFromRestartFile()` to continue from the saved state, and runs
  another 10,000 steps into `tmp_nvt_nose_hoover_1.dcd` and
  `tmp_nvt_nose_hoover_1.rst`.
- The restart file holds the state of the heat bath but not its mass or the
  reference temperature, so `run1()` sets both again before loading the file.
- Each run prints the reference, average, and instantaneous temperatures.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) describes restart loading.
- [Subscriber](@ref subscriber) describes the restart file and what it holds.
