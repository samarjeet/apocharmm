# Subscriber {#subscriber}

[TOC]

## Purpose

Subscribers write simulation output during dynamics propagation. A subscriber
attached to an integrator writes selected simulation state when the integrator
reaches the subscriber's reporting interval. The interval is a positive,
dimensionless number of propagated steps: 10 by default for the DCD and DYNA
writers. The restart writer also accepts zero, its default, and then writes
only when each propagation ends.

Use `apocharmm.DcdSubscriber` for coordinate trajectories,
`apocharmm.RestartSubscriber` for restart state, and `apocharmm.DynaSubscriber`
for CHARMM's `DYNA` energy blocks.

Subscribers are synchronous observers, not background tasks. An update runs on
the propagation caller's thread after the corresponding dynamics step and may
perform force evaluation, CUDA transfers, device-wide synchronization, and file
I/O before propagation continues.

## Restrictions

- Restart import and export require a context whose crystal type is
  `CrystalType.CUBIC`, `CrystalType.TETRAGONAL`, or `CrystalType.ORTHORHOMBIC`.
- A DCD file that already holds frames rejects a new run; open a new path.
- An unsubscribed subscriber cannot currently be subscribed again.
- DCD and restart writes are not atomic.

## Quick Start

The Python example below writes two DCD frames while propagating four steps. It
uses stable repository test data and unsubscribes before the context manager
closes the DCD handle.

```{.py}
import apocharmm as apo

prm = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/nacl_pair.psf")
crd = apo.CharmmCrd("test/data/nacl_pair.cor")

ctx = apo.CharmmContext(psf, prm)
ctx.setBoxDimensions([50.0, 50.0, 50.0])
ctx.setCoordinates(crd)
ctx.useHolonomicConstraints(False)
ctx.assignVelocitiesAtTemperature(300.0)

integrator = apo.CudaNoseHooverIntegrator(0.001)
integrator.setReferenceTemperature(300.0)
integrator.setThermostatMass(300.0)
integrator.useLegacyTemperature(False)
integrator.setRemoveCenterOfMassFrequency(1000)
integrator.setCharmmContext(ctx)

with apo.DcdSubscriber("trajectory.dcd", 2) as dcd:
    integrator.subscribe(dcd)
    integrator.propagate(4)
    integrator.unsubscribe(dcd)
```

## Construction and Required State

A file-writing subscriber validates its report frequency, checks that the
parent directory named in its path exists, and creates or truncates the output
file during construction. `DcdSubscriber` writes binary output, while
`RestartSubscriber` and `DynaSubscriber` write text.

Establish state in this order:

1. Construct and initialize the [CharmmContext](@ref charmm_context). For
   restart import or export, explicitly select its crystal type with
   `setCrystalType()`. Choose the same type in the receiving simulation; equal
   box lengths do not change the selection.
2. Construct the concrete integrator and attach the context.
3. Construct the subscriber with its final path and report frequency.
4. Subscribe it to the integrator.
5. Propagate dynamics.
6. Unsubscribe before closing either wrapper.

Attach the context to the integrator before subscribing. Subscribing while the
integrator has no context can succeed, and a later `setCharmmContext()` does
not update the already attached subscriber.

The integrator reads a subscriber's frequency whenever it checks its schedule,
so a change after subscription takes effect at the next step. A DCD subscriber
whose file already has a header, which records the interval, rejects the change
at its next run start or frame. Scheduling follows CHARMM's `MOD(ISTEP,NSAVC)`
rule with `ISTEP` counted from the run origin: the completed-step count at the
first `propagate()` call after subscription. Successive `propagate(num_steps)`
calls continue that run, so a subscriber with frequency 100 is called at steps
100, 200, and so on relative to its origin no matter how the steps are split
across calls. Importing a restart with `initializeFromRestartFile()` starts a
new run at the next propagation. A DCD file that already holds frames rejects
such a new run; write the new run through a new `DcdSubscriber` with its own
path, as CHARMM opens a new trajectory unit for a restarted run. The
restart writer is the exception: its periodic writes count the completed steps
from zero, whatever step the run started from, and it also replaces the file at
the end of every `propagate()` call that did not just write it.

`DcdSubscriber` requires a context with a positive atom count and exactly three
positive box lengths. `RestartSubscriber` additionally requires the subscriber
and integrator to use the same context and supports only
`CudaLeapFrogIntegrator`, the integrators derived from it
(`CudaLangevinThermostatIntegrator`, `CudaNoseHooverIntegrator`, and
`CudaLangevinPistonIntegrator`), and `CudaVelocityVerletIntegrator`. Restart
import and export require a context configured as `CrystalType.CUBIC`,
`CrystalType.TETRAGONAL`, or `CrystalType.ORTHORHOMBIC`, with box dimensions
consistent with that selection. The type comes exclusively from the context.
DCD output requires valid box dimensions but does not require a configured
crystal label.

Apart from the steps that its pressure frequency selects and the Langevin
piston's pressure in every step and at every run start that has none, an
integrator computes the pressure only in the steps that a subscriber needing it
reports, and the energies in those steps and in the one or two steps before
each, whose energies the reported corrections use. `DynaSubscriber` needs both,
while `DcdSubscriber` and `RestartSubscriber` need neither.

## Data and Units

The reporting interval and frame counters are dimensionless step counts.
Integrator constructor time steps use picoseconds. The DCD header converts that
value to AKMA time units.

`DcdSubscriber` writes:

- one six-`double` unit-cell record per frame, with X, Y, and Z box lengths in
  elements 0, 2, and 5;
- three Fortran-style coordinate records containing all X values, all Y values,
  and all Z values;
- one IEEE-like native `float` per coordinate component in atom order;
- coordinates and box lengths in angstroms;
- no charge, velocity, mass, force, or energy values.

DCD record markers and integer fields use signed 32-bit integers; coordinates
use IEEE binary32 and cell entries use IEEE binary64. Output uses native byte
order. The first saved step is the completed integration step, frame count is
the number successfully written, and planned duration is the latest announced
endpoint minus the run origin, including unsaved trailing steps, exactly as a
CHARMM run of that length records `NSTEP`.

`RestartSubscriber` writes a version-52 CHARMM formatted restart core and a
trailing apoCHARMM RNG extension. The header line carries the marker `APO` in
columns 32-34, past every field CHARMM's `READYN` reads, so CHARMM ignores the
marker and never reaches the extension, while apoCHARMM readers require the
extension whenever the marker is present. Quantities include:

| Section or value | Shape and order | Unit |
| --- | --- | --- |
| Box lengths | Three diagonal lengths in X, Y, Z order | Angstrom |
| `XOLD, YOLD, ZOLD` | One double-precision XYZ row per atom | Angstrom |
| `VX, VY, VZ` | One double-precision velocity row per atom | Angstrom per AKMA time unit |
| `X, Y, Z` | One XYZ row per atom: the displacement to the next coordinates (leapfrog) or the coordinates before the last step (velocity Verlet) | Angstrom |
| Average temperature | One scalar | Kelvin |
| Atom, step, and degree-of-freedom fields | Scalar integer fields | Dimensionless |
| Standard scalar seed | D22.15 real field | Dimensionless |
| Native RNG seed and state | Exact integer/state text in the extension | Dimensionless |

The header's `LDYNA` is 1 for the leapfrog integrators and -1 for velocity
Verlet, which writes CHARMM's velocity Verlet layout. The leapfrog integrators
load only leapfrog files; velocity Verlet loads its own files and the
coordinates and velocities of CHARMM files in either layout. Leapfrog files
that earlier versions of apoCHARMM wrote hold the displacement into the current
coordinates and the velocities of the step before them. They load like the
files written now, so the first step of the continued run moves the atoms by
the last displacement of the run that wrote the file, without the change that
the forces at the file's coordinates make, and the trajectory goes on from
there.

Restart Nose-Hoover and Langevin-piston velocity/force state retains the
integrators' native CHARMM-compatible AKMA units. Numeric fields use D22.15
precision. Unavailable diagnostic histories are reset explicitly. `NDEGF` is the
integrator's degrees of freedom, `JHSTRT` the number of steps in its running
temperature average, `AVETEM` that average, and `PNH` the position of its heat
bath. Loading a file, written by apoCHARMM or by CHARMM, continues the running
average over the file's window. Matching atom order, potential,
constraints, timestep, and thermostat/piston settings remain the caller's
responsibility. Native stochastic imports restore the RNG extension; CHARMM
imports start a fresh stream from the caller's configured apoCHARMM seed. A
CHARMM restart written with `JHSTRT=0` (for example at the end of an
equilibration run whose last step rescaled velocities) is resumed as CHARMM
resumes it, through the start that uses velocities and forces (`IGVOPT=2`): the
leapfrog integrators regenerate both displacements, and velocity Verlet
repeats its own start-up. CHARMM's `NDEGF` is not required to match the context,
because CHARMM itself recomputes it after reading a restart; files written by
apoCHARMM must still match.

## Behavior and Limitations

- Subscriber callbacks run synchronously and can substantially increase the
  wall time of the propagation step that triggers them.
- DCD writes are not atomic. For scheduled output, `NSTEP` is the announced
  endpoint minus the run origin fixed at the first propagation after
  subscription or restart import.
- Restart formatting and device transfers finish before update truncation,
  but construction truncates immediately and output is not atomic. Unavailable
  diagnostic histories reset; previous-energy initialization fields use the
  CHARMM sentinel. `NSAVC` is the frequency of the attached DCD subscribers when
  the file is written, or zero when none is attached. Different simultaneous DCD
  frequencies are rejected; `NSAVV` remains zero because velocity trajectories
  are not written.
- DYNA output has CHARMM's `PRINTE` layout. A block shows the values the
  integrator computed in the step just completed, at the coordinates that step
  ends with, except the `XTLE>` values described below, so block `N` shows
  step `N`: the leapfrog integrators move the atoms first and then evaluate the
  forces, and velocity Verlet evaluates them after it moves the atoms. The
  step-0 block of a run evaluates
  its energies at the starting coordinates and shows the pressure that the
  integrator computes for the starting state when the run starts. The kinetic
  energy and the temperature are those of the estimator the integrator reports.
  Fields that apoCHARMM does not compute print as zero. Every integrator fills
  `GRMS`, the high-frequency terms `HFCTote`, `HFCKe`, and `EHFCor`, the
  internal pressure, `VIRI`, and `VIRKe`. `GRMS` is the root mean square of the
  force components over the degrees of freedom, and for velocity Verlet over
  three components per free atom, as CHARMM's velocity Verlet computes it.
  `CudaNoseHooverIntegrator` and the Langevin piston also fill the
  extended-system energies of the `XTLE>` line, to which the piston adds its
  temperature; the correction at the start of the step computes these for the
  coordinates the step started from. Only the piston adds the surface tension
  and the crystal lines. DYNA output
  requires `CudaLeapFrogIntegrator`, an integrator derived from it, or
  `CudaVelocityVerletIntegrator`.
- A `DynaSubscriber` constructed with `path=None`, the default, writes its
  blocks to standard output.
- With fixed atoms, DCD output follows CHARMM's layout: the control record's
  ninth integer holds the number of fixed atoms, a record of the one-based free
  atom indices follows the atom count, the first frame has every atom, and
  later frames hold only the free atoms. A change of the fixed atoms after the
  header is rejected like the other header metadata.
- A propagation failure is not transactional: completed dynamics and written
  bytes remain.

## Related Examples

- [DYNA Energy Output](@ref example_dyna_subscriber) writes CHARMM's `DYNA`
  energy blocks during a constant-pressure Langevin-piston run and a restrained
  Langevin-thermostat run of the repository water box.
- [NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) and
  [NVE Dynamics with Velocity Verlet](@ref example_nve_velocity_verlet) write
  them to standard output during constant-energy runs of the same system.
- [NVT Dynamics with Nose-Hoover](@ref example_nvt_nose_hoover) writes a DCD
  trajectory and a restart file, and [Restarting a Run](@ref example_restart)
  continues a run from a restart file.

## Related Pages

- [CharmmContext](@ref charmm_context) supplies coordinates, velocities, box
  state, energies, and the force manager queried by subscribers.
- [ForceManager](@ref force_manager) supplies potential energies.
- [CUDA Integrators](@ref cuda_integrators) schedule the subscribers and read
  and write restart files.
- [CharmmCrd](@ref coordinates) describes the coordinate inputs used to
  initialize the context before propagation.

## Reference

- Python: [apocharmm.Subscriber](@ref python_subscriber),
  [apocharmm.DcdSubscriber](@ref python_dcd_subscriber),
  [apocharmm.RestartSubscriber](@ref python_restart_subscriber), and
  [apocharmm.DynaSubscriber](@ref python_dyna_subscriber).
- The native classes, the C ABI, ownership, errors, and the implementation:
  [Subscriber Internals](@ref subscriber_internals).
