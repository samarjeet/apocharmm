# CUDA Integrators {#cuda_integrators}

[TOC]

## Purpose

The CUDA integrators advance a [CharmmContext](@ref charmm_context) through
molecular-dynamics steps on a CUDA device. Their base class,
`apocharmm.CudaIntegrator`, provides the common context, time-step, restart,
subscriber, step-counter, neighbor-list, and center-of-mass handling, and the
temperature and pressure statistics.

The concrete integrators are:

- `apocharmm.CudaLeapFrogIntegrator` for constant-energy propagation with the
  leapfrog integrator. It owns the leapfrog step, the start-up from the
  context's velocities, the half-step displacements, the kinetic part of the
  pressure, and the leapfrog restart state, and the next three integrators
  derive from it.
- `apocharmm.CudaNoseHooverIntegrator` for deterministic constant-temperature
  propagation with a Nose-Hoover extended variable.
- `apocharmm.CudaLangevinThermostatIntegrator` for stochastic
  constant-temperature propagation with one Philox random-number state per
  atom.
- `apocharmm.CudaLangevinPistonIntegrator` for pressure-controlled propagation
  with cubic, tetragonal, or orthorhombic box degrees of freedom and optional
  Nose-Hoover temperature control.
- `apocharmm.CudaVelocityVerletIntegrator` for constant-energy propagation with
  the velocity Verlet integrator, which derives from `CudaIntegrator` directly
  and has its own section below.

## Restrictions

- The Langevin piston rejects fixed atoms.
- Treat the time step as immutable once a context is attached (see
  Construction and Required State).
- `propagate()` rejects a zero center-of-mass removal interval for every
  integrator except the Langevin thermostat, and a nonbonded buffer below 1
  angstrom when the list update is heuristic.
- The pressure and its averages cover only the steps that compute the
  pressure, while CHARMM computes and averages it in every step.
- The leapfrog integrators reject velocity Verlet restart files, and every
  integrator rejects a file that a different apoCHARMM integrator wrote (see
  Velocity Verlet).

## Quick Start

The following Python example propagates a small system with the stochastic
Langevin thermostat:

```{.py}
import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/nacl_pair.psf")
coordinates = apo.CharmmCrd("test/data/nacl_pair.cor")

context = apo.CharmmContext(psf, parameters)
context.setBoxDimensions([50.0, 50.0, 50.0])
context.setCoordinates(coordinates)
context.useHolonomicConstraints(False)
context.setRandomSeed(314159)
context.assignVelocitiesAtTemperature(300.0)

integrator = apo.CudaLangevinThermostatIntegrator(0.001)
integrator.setReferenceTemperature(300.0)
integrator.setThermostatFriction(1.0)
integrator.setThermostatRngSeed(987654321)
integrator.setCharmmContext(context)
integrator.propagate(100)

print(integrator.getAverageTemperature())
```

The time step is `0.001` ps, the target temperature is 300 K, and the
thermostat friction is 1 ps^-1. After successful propagation, the final line
prints the finite running-average temperature maintained by the integrator.

Repository-relative `test/data` paths are suitable for repository tests and
examples. Applications should supply their own topology, parameter, and
coordinate paths.

## Construction and Required State

Public time-step arguments use picoseconds and must be finite and greater than
zero.

Configure the time step and parameters that do not require attached state before
attaching the context. Set crystal-dependent piston masses and friction after
attachment. `setCharmmContext()` may be called only once, and attaching the
context initializes the integrator.

A context used for propagation must have an initialized
[ForceManager](@ref force_manager). The context must also contain the
coordinates, velocities and masses, atom count, degree-of-freedom count, box
state, and other force-manager inputs required by the selected force
configuration. `propagate()` rejects a non-positive number of steps and checks
context and force-manager readiness before changing the trajectory.

For `CudaLangevinPistonIntegrator`, call `CharmmContext.setCrystalType()`
before attaching that context. The context owns the crystal selection; the
piston integrator has no crystal setter or independent crystal value. The
supported layouts are:

- `CrystalType.CUBIC`: one isotropic box degree of freedom.
- `CrystalType.TETRAGONAL`: one shared X/Y degree of freedom and one Z degree
  of freedom.
- `CrystalType.ORTHORHOMBIC`: independent X, Y, and Z degrees of freedom.

Context attachment allocates the crystal-dependent piston arrays with zero
piston masses, which keep the box at its starting size. Set the Langevin-piston
masses and friction after attachment. A mass vector must contain exactly one,
two, or three values according to the context's layout. Each value is a mass
per Cartesian axis in atomic mass units, so a cubic degree of freedom moves with
three times its value and the tetragonal X/Y degree of freedom with twice its
value; `estimatePistonMass()` returns 0.02 times the total mass, a common
choice. Reinitializing the same crystal preserves these configured masses and
friction. Both initialization and each piston step validate that the context's
finite positive box matches its declared symmetry; equal edge lengths do not
relabel an explicitly orthorhombic context.

Change a context's crystal type only between completed propagation calls.
For example, after cubic equilibration, select `CrystalType.ORTHORHOMBIC` on
the same context, call `integrator.initialize()`, then supply the three-axis
piston masses before starting the next phase. Box dimensions must satisfy the
new type; equal lengths are valid orthorhombic dimensions. Calls involving one
context/integrator must be serialized, including subscriber callbacks.

A type change makes the attached piston's layout stale. Its state getters and
setters, restart loading, and propagation fail with
`APO_STATUS_NOT_INITIALIZED` until `initialize()` rebuilds the layout.
`getCrystalType()` continues to report the context's current type. An
initialization failure also blocks state access until initialization succeeds.

After a type change, call `initialize()` on the attached piston integrator,
then set the masses of the new one-, two-, or three-axis layout, which start at
zero; friction only needs setting again when the next phase needs a new
coefficient. The completed-step counter and the particle velocities survive the
transition (the start-up removes their net motion and, with holonomic
constraints, recomputes them from its constrained displacements), but this
begins a newly initialized phase, not an exact continuation of the previous
piston history, and restart import/export must wait until reinitialization has
completed.

A successful restart import also clears the run origin of every attached
subscriber, so the next `propagate()` begins a new CHARMM-style run at the
imported step.

Attaching a context initializes the concrete integrator automatically.
`initialize()` repeats concrete initialization and can overwrite derived
displacement, random-number, kinetic, or extended-variable state. Use
`initializeFromRestartFile()` after attaching the context when restoring a
saved trajectory.

Coordinates or velocities changed on the context after attachment, by a
setter, `assignVelocitiesAtTemperature()`, or a minimization, make the next
`propagate()` start the trajectory again from them, so repeated velocity
assignments heat or cool between calls. The integrator first removes, from the
new velocities, the net motion that it removes during dynamics. The leapfrog
integrators then rebuild only their start-up displacements, so the Nose-Hoover
heat bath, the piston, and the random-number state continue; velocity Verlet
repeats its start-up. The high-frequency terms and the temperature averages
start again and the latest pressure is forgotten, while the completed-step
counter continues and subscribers keep their run origins. `initialize()`, by
contrast, resets the Nose-Hoover heat bath and, for velocity Verlet, removes no
net motion.

`setTimeStep()` changes only the stored time step. It does not rebuild an
existing holonomic-constraint setup or recalculate every derived coefficient
and displacement history. Treat the time step as immutable after context
attachment.

## Data and Units

The Python quantities and their units are:

| Quantity | Python representation | Unit |
|---|---|---|
| Time step | `float` | picoseconds |
| Reference and measured temperature | `float` | kelvin |
| Thermostat and piston friction | `float` | inverse picoseconds |
| High-frequency-corrected and extended-system energies | `float` | kilocalories per mole |
| Energy-change tolerance | `float` | kilocalories per mole |
| Propagation wall times | `float` | seconds |
| Piston temperature | `float` | kelvin |
| Pressure tensor | Three rows of three values | atmospheres |
| Pressure scalar | `float` | atmospheres |
| Target surface tension | `float` | dyne per centimeter |
| Langevin-piston masses | One value per crystal degree of freedom | atomic mass units per Cartesian axis |
| Seeds and frequencies | `int` | dimensionless |

The Nose-Hoover coupling mass is in kilocalories per mole times AKMA time
squared. A zero mass acts as an infinite one: the heat bath keeps its velocity,
so a bath at rest, as every initialization leaves it, does not couple. No
unit is documented for the extended-variable position that
`getThermostatPosition()` returns.

Every step computes four kinetic energies after the holonomic constraints and
the on-step velocities, before the Nose-Hoover or piston correction of the new
displacement, which the next step makes:

- the three-point estimator, the mean of the kinetic energies of the two
  half-step velocities and the on-step velocity;
- the on-step estimator;
- the kinetic energies of the earlier and the later half-step velocities. For
  the leapfrog integrators these are the half-step displacements over the time
  step; for velocity Verlet they are the constrained velocity of the step's
  first half and the on-step velocity kicked by the next half step, without its
  components along the constraints.

`useLegacyTemperature(False)`, the default, selects the three-point estimator,
and `useLegacyTemperature(True)` selects the on-step estimator, for the
reported kinetic energy, the instantaneous and average temperatures, and the
Nose-Hoover heat bath. The three-point default is a deliberate difference from
CHARMM, which reports the on-step value. Temperatures use the integrator's
degrees of freedom, `getNumDegreesOfFreedom()`: the context's count minus the
net translations that the integrator removes (see the center-of-mass rules
below). The running averages cover every step since the last reset,
center-of-mass step, or start from changed coordinates or velocities.
`useLegacyTemperature()`, `usingLegacyTemperature()`, the temperature getters,
`getNumDegreesOfFreedom()`, and `resetAverages()` are available on every
integrator.

Every step also updates the high-frequency terms, which use the on-step kinetic
energy whichever estimator the temperatures report.
`getHighFrequencyCorrectedKineticEnergy()` is the mean of this step's later
half-step kinetic energy and that of the step before, which for the leapfrog
integrators equals this step's earlier half-step kinetic energy, and
`getHighFrequencyCorrection()` and `getHighFrequencyCorrectedTotalEnergy()` come
from the energies of the latest step that computed them and of the step before
it. A step computes the energies when a subscriber that reports after it needs
them, and so does the step before such a report, so every reported correction is
exact. With a positive `setEnergyChangeTolerance()`, every step computes the
energies, and from the third step after a reset of the temperature averages,
propagation fails with `APO_STATUS_RUNTIME_ERROR` when the corrected total
energy changes by more than the tolerance and by more than a tenth of the
corrected kinetic energy; the message gives the step and the energies.

`getIntegratorName()` returns the name of the integrator's class, for
example `CudaLangevinPistonIntegrator`. `getPropagationWallTime()` returns the
seconds of the last completed `propagate()` call and
`getTotalPropagationWallTime()` their sum; a call that fails adds nothing.
Every completed call also counts in the report that a program prints at exit,
under the integrator's name (see [Timer](@ref timer)).

Pressure tensors are row-major 3-by-3 arrays in this order:

```text
xx xy xz
yx yy yz
zx zy zz
```

The Python piston wrapper accepts an outer iterable of inner iterables and
flattens all values in iteration order. Exactly nine total values are required,
but the current wrapper does not independently require three rows of three
values. Tensor getters return newly allocated three-by-three Python lists.

The Langevin thermostat maintains one Philox state per atom. The Langevin
piston maintains one state per active crystal degree of freedom.

## Pressure

The pressure is computed on demand. A step computes it when the pressure
frequency set by `setPressureFrequency()` selects the step, that is, when the
completed-step count after the step is a multiple of a nonzero frequency, or
when a subscriber that reports after the step needs it. The default frequency of
zero computes the pressure only for subscribers. A DYNA report needs both the
energies and the pressure, while DCD and restart reports need neither, so they
add no energy or virial evaluation to the steps they follow.
`CudaLangevinPistonIntegrator` computes the pressure in every step, and at every
run start that has none, because its barostat uses it in the next step.

A step's pressure tensor is `P = (K + W) / V`, converted to atmospheres, where
`V` is the box volume. `K = (1/2) sum_i m_i (u_i u_i + u'_i u'_i) / dt^2` is the
mean of the kinetic tensors of the step's two half-step displacements `u` and
`u'`, as in CHARMM's leapfrog pressure (`PRSINT`), rather than the tensor of the
on-step velocities. `W` is the internal virial: the force virial plus the
virial of the holonomic-constraint forces, both taken at the coordinates that
the step reports. An atom's constraint force is its mass times the displacement
that the constraints added, divided by the step's force factor. The scalar
pressure is a third of the trace. Velocity Verlet builds `K` from the on-step
velocities, as its section below describes.

When a subscriber that needs the pressure starts a run, the integrator also
computes the pressure of the starting state, which no step has computed. A
leapfrog integrator computes it from the forces at the current coordinates and
two half-step displacements. Right after initialization, or after a start from
changed coordinates or velocities, these are the start-up displacements around
the current coordinates. For a continuing trajectory they are the displacement
into the current coordinates and the one to the next coordinates; a restart
load rebuilds the first from the velocities. The constraint virial comes from
the difference between the later displacement and the one that the forces
predict from the earlier one. Velocity Verlet's starting pressure is described
in its section below. This pressure does not enter the averages.

The pressure getters return the latest computed tensor and scalar, and fail
with `APO_STATUS_NOT_INITIALIZED` when no pressure has been computed since the
last initialization, restart load, or start from changed coordinates or
velocities. The running averages cover only the steps that computed the
pressure. This is a deviation from CHARMM, which computes the pressure, and
averages it, in every step. The average getters fail with
`APO_STATUS_NOT_INITIALIZED` while the averages are empty, and
`resetAverages()` empties the temperature and pressure averages but keeps the
latest pressure.

## Velocity Verlet

`apocharmm.CudaVelocityVerletIntegrator` propagates constant-energy dynamics
with the velocity Verlet integrator. A step from `x(n)`
kicks the velocities by half a step with the forces of `x(n)`, moves the atoms
with the half-step velocities, applies the holonomic constraints to the new
positions and recomputes the half-step velocities from the constrained
displacements, evaluates the forces at `x(n+1)`, kicks the velocities by the
second half step, and, with holonomic constraints, removes the components of
the on-step velocities `v(n+1)` along the constraints, the velocity stage of
RATTLE: each constrained group's velocities change along its bonds, in
proportion to the inverse masses, until no bond length changes. The coordinates
of later steps stay the same, up to the tolerance of the coordinate
constraints, because each step's constraints remove those components from its
displacement anyway. CHARMM's `DYNA VVER` leaves this stage out, so with
constraints its on-step velocities, temperatures, and restart velocities differ
from apoCHARMM's; CHARMM's `VV2` integrator applies it. Every quantity a step
reports, its DYNA block included, belongs to `x(n+1)` and `v(n+1)`.

Initialization follows CHARMM's velocity Verlet start, which is unusual. Without
holonomic constraints, it evaluates the forces at the starting coordinates and
kicks the context's velocities by half a step, as if they were the velocities
half a step before the coordinates, which do not move. With constraints, it
constrains the starting coordinates and takes one constrained step, which the
step counter does not count. A run start evaluates the forces again, because the
coordinates may have changed since the last step, and removes the velocity
components along the constraints, which changes only velocities that no step
produced, such as loaded ones.

The three-point temperature estimator is the mean of the kinetic energies of the
constrained half-step velocity `v(n+1/2)`, the on-step velocity `v(n+1)`, and
the next half-step velocity `v(n+3/2) = v(n+1) - (dt/2) g(n+1) / m`, where `g`
is the energy gradient, without its components along the constraints;
`useLegacyTemperature(True)` selects the on-step one. A run start rebuilds the
earlier half-step velocity the same way, with the half kick reversed, because
its velocities need not belong to the latest displacement. The high-frequency
terms use the leapfrog formulas, which keep each later half-step kinetic energy
for the step after it. The energy-change check compares the corrected total
energy as it does for the other integrators. CHARMM's velocity Verlet computes
no high-frequency correction and checks the uncorrected total energy.

A step that computes the pressure uses the kinetic tensor of the on-step
velocities, the force virial at `x(n+1)`, and, with holonomic constraints, the
virial at `x(n+1)` of the forces of the step's velocity constraints, each atom's
mass times the change they make to its on-step velocity, over half a step. Both
velocities are rebuilt from the step's displacement and the forces. CHARMM
leaves the constraint virial out of its velocity Verlet pressure; apoCHARMM
includes it, as its leapfrog integrators do. The pressure of the starting state
uses the context's velocities and the forces at the current coordinates, and
the constraint forces of the step that ended at those coordinates, even when the
velocities came from a file. A pressure frequency selects the same steps as for
the other integrators.

Restart files use CHARMM's velocity Verlet layout, with `LDYNA=-1`: the current
coordinates, the on-step velocities, and the coordinates before the last step.
Velocity Verlet loads the coordinates and the velocities of a file in either
layout, so it can continue from a CHARMM leapfrog file, whose on-step velocities
`v` and displacement to the next coordinates `u` give the displacement into the
current ones, `2 dt v - u` as for constant-energy leapfrog dynamics. A CHARMM
file with `JHSTRT=0` repeats the start-up from the loaded state. A file that
another apoCHARMM integrator wrote is rejected, and the leapfrog integrators
reject velocity Verlet files. Fixed atoms stay in place because their forces and
velocities are zero, and a center-of-mass step subtracts the mass-weighted mean
velocity.

## Langevin Piston

The piston masses are zero until `setPistonMass()` sets them, and Nose-Hoover
temperature coupling is off until `useNoseHooverThermostat(True)` turns it on.
The heat bath's coupling mass is 100 by default, and its state changes only while
the coupling is on. With `useConstantSurfaceTension(True)`, every step first sets
the `xx` and `yy` reference pressures to the `zz` reference pressure minus the
target surface tension over the box height, and the piston then keeps that
tension. The target is `setSurfaceTension()`, in dyne per centimeter and zero by
default, times `setNumSurfaces()`, two by default for the two leaflets of a
membrane.

Every piston step starts by correcting the displacement that the step before it
computed and by computing the energies of the extended system, with the volume
the step starts from; the correction moves the atoms and scales the box before
the step evaluates the forces. `getCrystalPotentialEnergy()` is the reference
pressure times the volume minus the target surface tension times the area of the
cell, plus `2 K_ref` times the heat-bath position; `getCrystalTemperature()` is
the temperature of the piston's kinetic energy; and `getCrystalTotalEnergy()` is
the conserved total, the potential energy and the corrected on-step kinetic
energy of the atoms at the coordinates the correction starts from, plus the
potential and kinetic energies of the piston and the bath. Without the heat
bath, the total also has a high-frequency correction, which uses the energies of
the two steps before the step, so the piston then also computes the energies two
steps before a report that needs them. `CudaNoseHooverIntegrator` reports the
heat-bath terms alone through the same getters, without the piston temperature.
A piston step that produces a non-finite or non-positive box fails with
`APO_STATUS_RUNTIME_ERROR` and reports the step, the new box, the box the step
started from, and the pressure.

## Behavior and Limitations

`propagate()` resets the context neighbor list before the loop, sets the
per-call neighbor-list counter to zero, stores the requested length, fixes the
run origin of any subscriber that does not have one yet, and announces the
starting step and requested length to each subscriber. The cumulative step
count advances only after a concrete step returns successfully. A failing step
can still have partly modified the state.

A leapfrog step first moves the atoms by the displacement that the step before
it, or the start-up, computed, then evaluates the forces at the new coordinates
and computes the next displacement. What a step reports, its DYNA block
included, belongs to the coordinates it ends with, except the extended-system
energies and the piston temperature, which the Nose-Hoover or piston correction
at the start of the step computes for the coordinates the step started from.

The schedule reads each subscriber's reporting interval whenever it checks, so a
`setReportFrequency()` after subscription takes effect at the next step. A
subscriber is updated when the number of steps completed since its run origin is
divisible by its interval, which is CHARMM's `MOD(ISTEP,NSAVC)` test; successive
`propagate()` calls continue the same run rather than restarting the count at
one. A DCD subscriber whose file already has a header, which records the
interval, rejects a changed interval at its next run start or frame.

The defaults, all of which can be changed, and the CHARMM keyword that each
corresponds to are:

| Setting | Default | CHARMM keyword |
|---|---|---|
| `setNonbondedListUpdateFrequency()` | -1, the heuristic tested every step | `INBFRQ` |
| `setImageUpdateFrequency()` | 50 steps | `IMGFRQ` |
| `setRemoveCenterOfMassFrequency()` | 0, no removal | `NTRFRQ` |
| `setEnergyChangeTolerance()` | 0, no check | `ECHECK` |
| `setReferenceTemperature()` | 298.15 K | `FINALT`, `TREF`, `TBATH`, `REFT` |
| `useLegacyTemperature()` | `False`, the three-point estimator | none; CHARMM reports the on-step value |
| Nose-Hoover `setThermostatMass()` | 100 | `QREF`, whose CHARMM default of 0 turns the coupling off |
| Piston `setThermostatMass()` | 100 | `TMASS` |
| `useNoseHooverThermostat()` | `False` | `HOOVER` |
| `setPistonMass()` | 0, a fixed box | `PMASS` |
| `setSurfaceTension()`, `setNumSurfaces()` | 0, 2 | `TENS`, `NSUR` |
| DCD and DYNA report frequency | 10 steps | `NSAVC`, `NPRINT` |
| Restart report frequency | 0, a write at the end of each `propagate()` call | `ISVFRQ` |

A negative nonbonded-list interval tests, every `-freq` steps, whether an atom
has moved by more than half the buffer between the cutoff and `ctofnb` since the
last rebuild. The test needs a buffer of at least 1 angstrom, and `propagate()`
rejects a smaller one. An image update always rebuilds the list.

A leapfrog step whose completed-step count after it is a multiple of the
center-of-mass interval removes the net translation along X, Y, and Z, or along
X only under P21, whose screw axis leaves the net motion along Y and Z free,
from the displacement into its coordinates before it computes the next one, and
every leapfrog start-up first removes it from the velocities. A velocity Verlet
step whose completed-step count before it is a multiple of the interval, the
first step of a trajectory included, removes it from the velocities. No motion
is removed while atoms are fixed, while a force holds the system in place, as a
`HarmonicRestraintForce` with a nonzero force constant does, or for Langevin
dynamics, and the degrees of freedom keep the motions that are not removed. A
removal restarts the running temperature averages and resets the Nose-Hoover
heat bath; CHARMM instead restarts its dynamics after each removal, a
deliberate difference. The
forces of particle-mesh Ewald do not sum exactly to zero, so `propagate()`
rejects a zero interval for every integrator except the Langevin thermostat.

Fixed atoms (see [CharmmContext](@ref charmm_context)) keep their positions.
Before every propagation, an integrator zeroes their velocities, the leapfrog
integrators also their displacements, and, when the context's fixed atoms
changed since it last saw them, rebuilds its holonomic-constraint lists. The
leapfrog position updates skip them, and velocity Verlet leaves them in place
because their force and velocity are zero; the Langevin thermostat still draws
their random numbers. No center-of-mass motion is removed while any atom is
fixed. The Langevin piston rejects fixed atoms.

Changing a Langevin thermostat seed reinitializes its per-atom random-number
states when a context is attached. Changing a piston seed reinitializes its
random-number states only after context attachment has established the piston
degree-of-freedom count.

## Related Examples

- [NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) runs constant-energy
  dynamics of the water box with the leapfrog integrator and prints CHARMM's
  `DYNA` energy blocks.
- [NVE Dynamics with Velocity Verlet](@ref example_nve_velocity_verlet) is the
  same run with the velocity Verlet integrator.
- [NVT Dynamics with Nose-Hoover](@ref example_nvt_nose_hoover) and
  [NVT Dynamics with a Langevin Thermostat](@ref example_nvt_langevin_thermostat)
  run constant-temperature dynamics and write a trajectory and a restart file.
- [NPT Dynamics with the Langevin Piston](@ref example_npt_langevin_piston)
  heats, equilibrates, and pressurizes the water box with the Langevin piston
  and Nose-Hoover temperature control.
- [Restarting a Run](@ref example_restart) saves a restart file and continues
  from it with a new context and a new integrator.

## Related Pages

- [CharmmContext](@ref charmm_context) owns the molecular state and coordinates
  force evaluation.
- [ForceManager](@ref force_manager) provides the force backend whose
  initialized state is required for propagation.
- [Subscriber](@ref subscriber) documents output scheduling, reporting
  intervals, and lifecycle behavior.
- [Timer](@ref timer) documents the timer report, its Dynamics and Output
  rows, and the throughput lines.

## Reference

- Python: [apocharmm.CudaIntegrator](@ref python_cuda_integrator),
  [apocharmm.CudaLeapFrogIntegrator](@ref python_cuda_leap_frog_integrator),
  [apocharmm.CudaNoseHooverIntegrator](@ref python_cuda_nose_hoover_integrator),
  [apocharmm.CudaLangevinThermostatIntegrator](@ref python_cuda_langevin_thermostat_integrator),
  [apocharmm.CudaLangevinPistonIntegrator](@ref python_cuda_langevin_piston_integrator),
  [apocharmm.CudaVelocityVerletIntegrator](@ref python_cuda_velocity_verlet_integrator),
  and [apocharmm.CrystalType](@ref python_crystal_type).
- The native classes, the C ABI, ownership, errors, and the implementation:
  [CUDA Integrators Internals](@ref cuda_integrators_internals).
