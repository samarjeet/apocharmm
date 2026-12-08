# Getting Started {#getting_started}

[TOC]

This page takes you from a fresh checkout to a short simulation that writes a
trajectory and a restart file. Each step runs one of the example scripts; its
page under [Examples](@ref example_scripts) shows the whole script and explains
it.

## Install apoCHARMM

Build apoCHARMM and set up Python as described in the
[Installation section of the README](https://github.com/samarjeet/apocharmm#installation).
Its last step sets `APOCHARMM_LIBRARY_PATH` and `PYTHONPATH`, so that
`import apocharmm` finds the package and the library. Run the scripts from the
repository root, because they read `toppar/` and `test/data/` by relative path.
The scripts that write files name them `tmp_*` in the current directory.

## Check the Installation

```text
python3 examples/energy.py
```

[Energy Evaluation](@ref example_energy) reads a box of water from CHARMM files
and prints the potential energy of its starting coordinates as an `ENER` energy
table, followed by the timer report that every script prints at exit. When both
appear, the package, the library, and the GPU work together.

## Build a System

Every script starts the same way, as in this set-up condensed from
`examples/energy.py`:

```{.py}
import apocharmm as apo

prm = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/waterbox.psf")
crd = apo.CharmmCrd("test/data/waterbox.crd")

ctx = apo.CharmmContext(psf, prm)
ctx.setBoxDimensions([50.0, 50.0, 50.0])
ctx.setCoordinates(crd)
```

[CharmmParameters](@ref charmm_parameters) reads the force field,
[CharmmPsf](@ref charmm_psf) the topology, and [CharmmCrd](@ref coordinates)
the coordinates. The [CharmmContext](@ref charmm_context) holds the system: it
creates its own force manager and finishes setting it up once it has the box.
Lengths are in angstroms and energies in kilocalories per mole; the other units
are listed in [Units and Conventions](@ref units_and_conventions).

## Minimize

```text
python3 examples/minimization.py
```

[Minimization](@ref example_minimization) minimizes the water box by steepest
descent and then by the adopted basis Newton-Raphson method, with one water
held fixed, and writes the minimized coordinates to a CHARMM coordinate file.
[CUDA Minimizers](@ref cuda_minimizers) describes both methods.

## Run Dynamics and Write Output

```text
python3 examples/nvt_langevin_thermostat.py
```

[NVT Dynamics with a Langevin Thermostat](@ref example_nvt_langevin_thermostat)
assigns velocities at 300 K and runs 10,000 steps of 2 fs with a Langevin
thermostat. Two subscribers write the output: a `DcdSubscriber` adds a
trajectory frame every 1000 steps, and a `RestartSubscriber` writes a restart
file at the end of the run. [CUDA Integrators](@ref cuda_integrators) describes
the integrators, and [Subscriber](@ref subscriber) the output files. To watch
CHARMM's `DYNA` energy blocks as a run goes, run
[NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) or
[DYNA Energy Output](@ref example_dyna_subscriber).

## Continue from a Restart File

```text
python3 examples/restart.py
```

[Restarting a Run](@ref example_restart) runs Nose-Hoover dynamics, saves a
restart file, and continues from it with a new context and a new integrator,
which loads the file with `initializeFromRestartFile()` after the context is
attached.

## Next Steps

The remaining [Examples](@ref example_scripts) cover the other integrators,
constant-pressure dynamics, and restraints. The [User Guide](@ref user_guide)
explains each part of apoCHARMM on its own page, and the
[API Reference](@ref api_reference) indexes the Python classes and their
methods.
