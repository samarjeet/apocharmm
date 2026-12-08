# NVT Dynamics with a Langevin Thermostat {#example_nvt_langevin_thermostat}

`examples/nvt_langevin_thermostat.py` runs 10,000 steps of constant-temperature
dynamics of the water box at 300 K with a Langevin thermostat, and writes a
trajectory and a restart file.

## Running the Script

```text
python3 examples/nvt_langevin_thermostat.py
```

## The Script

@include nvt_langevin_thermostat.py

## What to Look For

- The time step is 2 fs, with holonomic constraints on.
- The thermostat friction is 1 ps^-1. The thermostat's random numbers come
  from the seed given to `setThermostatRngSeed()`, and the starting velocities
  from the context's seed, set with `setRandomSeed()`.
- `tmp_nvt_langevin_thermostat.dcd` gets a frame every 1000 steps, and
  `tmp_nvt_langevin_thermostat.rst` is written at step 10,000, the end of the
  run.
- After the run, the script prints the reference, average, and instantaneous
  temperatures.

## Related Pages

- [CUDA Integrators](@ref cuda_integrators) describes the integrators and the
  thermostat settings.
- [Subscriber](@ref subscriber) describes the DCD and restart files.
- [CharmmContext](@ref charmm_context) describes velocity assignment.
