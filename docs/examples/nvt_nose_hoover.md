# NVT Dynamics with Nose-Hoover {#example_nvt_nose_hoover}

`examples/nvt_nose_hoover.py` runs 10,000 steps of constant-temperature dynamics
of the water box at 300 K with a Nose-Hoover thermostat, and writes a
trajectory and a restart file.

## Running the Script

```text
python3 examples/nvt_nose_hoover.py
```

## The Script

@include nvt_nose_hoover.py

## What to Look For

- The time step is 2 fs, with holonomic constraints on and the center-of-mass
  motion removed every 1000 steps.
- The thermostat mass is `estimateThermostatMass()`, 0.2 times the total mass
  of the system. The estimate reads the context's masses, so it comes after
  `setCharmmContext()`.
- `tmp_nvt_nose_hoover.dcd` gets a frame every 1000 steps, and
  `tmp_nvt_nose_hoover.rst` is written at step 10,000, the end of the run.
- After the run, the script prints the reference, average, and instantaneous
  temperatures.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) describes the integrators and the
  thermostat settings.
- [Subscriber](@ref subscriber) describes the DCD and restart files.
- [Restarting a Run](@ref example_restart) continues a run like this one from
  its restart file.
