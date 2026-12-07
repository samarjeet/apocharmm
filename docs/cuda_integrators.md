# CUDA Integrators {#cuda_integrators}

## Purpose

The CUDA-integrator subsystem advances a [CharmmContext](@ref CharmmContext)
through molecular-dynamics steps on a CUDA device.
[CudaIntegrator](@ref CudaIntegrator) provides the common context, time-step,
restart, subscriber, step-counter, neighbor-list, center-of-mass, and
CUDA-stream lifecycle, and the temperature and pressure statistics. It is a
polymorphic base that delegates initialization and each dynamics step to a
concrete integrator.

The concrete integrators are:

- [CudaLeapFrogIntegrator](@ref CudaLeapFrogIntegrator) for constant-energy
  propagation with the leapfrog integrator. It owns the leapfrog step, the
  start-up from the context's velocities, the half-step displacements, the
  kinetic part of the pressure, and the leapfrog restart state, and the next
  three integrators derive from it.
- [CudaNoseHooverIntegrator](@ref CudaNoseHooverIntegrator) for deterministic
  constant-temperature propagation with a Nose-Hoover extended variable.
- [CudaLangevinThermostatIntegrator](@ref CudaLangevinThermostatIntegrator) for
  stochastic constant-temperature propagation with one Philox random-number
  state per atom.
- [CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator) for
  pressure-controlled propagation with cubic, tetragonal, or orthorhombic box
  degrees of freedom and optional Nose-Hoover temperature control.
- [CudaVelocityVerletIntegrator](@ref CudaVelocityVerletIntegrator) for
  constant-energy propagation with the velocity Verlet integrator, which derives
  from `CudaIntegrator` directly and has its own section below.

Nose-Hoover and the piston each use a
[CudaNoseHooverThermostat](@ref CudaNoseHooverThermostat) heat bath, and every
integrator computes its pressure with a
[CudaPressureCalculator](@ref CudaPressureCalculator). The piston keeps its box
degrees of freedom in a
[CudaLangevinPistonBarostat](@ref CudaLangevinPistonBarostat).

The native base class can be constructed directly, but its default
initialization, restart, and single-step hooks report
`ApoCharmmErrorCode::NotImplemented`. Normal user code constructs one of the
concrete classes.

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

The corresponding native workflow is:

```cpp
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaLangevinThermostatIntegrator.h"

#include <filesystem>
#include <memory>

int main() {
  const std::filesystem::path prmPath = "toppar/toppar_water_ions.str";
  const std::filesystem::path psfPath = "test/data/nacl_pair.psf";
  const std::filesystem::path crdPath = "test/data/nacl_pair.cor";

  auto parameters = std::make_shared<CharmmParameters>(prmPath);
  auto psf = std::make_shared<CharmmPSF>(psfPath);
  auto coordinates = std::make_shared<CharmmCrd>(crdPath);

  auto context = std::make_shared<CharmmContext>(psf, parameters);
  context->setBoxDimensions({50.0, 50.0, 50.0});
  context->setCoordinates(coordinates);
  context->useHolonomicConstraints(false);
  context->setRandomSeed(314159);
  context->assignVelocitiesAtTemperature(300.0);

  auto integrator =
      std::make_shared<CudaLangevinThermostatIntegrator>(0.001);
  integrator->setReferenceTemperature(300.0);
  integrator->setThermostatFriction(1.0);
  integrator->setThermostatRngSeed(987654321ULL);
  integrator->setCharmmContext(context);
  integrator->propagate(100);

  return 0;
}
```

Repository-relative `test/data` paths are suitable for repository tests and
examples. Applications should supply their own topology, parameter, and
coordinate paths.

## Construction and Required State

Public time-step arguments use picoseconds and must be finite and greater than
zero. The base implementation stores the value internally in AKMA time by
dividing by `0.0488882129`; [getTimeStep()](@ref CudaIntegrator::getTimeStep)
converts it back to picoseconds.

Configure the time step and parameters that do not require attached state before
attaching the context. Set crystal-dependent piston masses and friction after
attachment. [setCharmmContext()](@ref CudaIntegrator::setCharmmContext) may be
called only once. It retains the context, resizes the base per-atom work arrays,
constructs any configured holonomic-constraint helper, and immediately invokes
the concrete initialization hook. A failure clears the retained context and
constraint helper, but previously resized work storage can remain observable.

A context used for propagation must have a non-null, initialized
[ForceManager](@ref ForceManager). The context must also contain the
coordinates, velocity/inverse-mass state, atom count, degree-of-freedom count,
box state, and other force-manager inputs required by the selected force
configuration. [propagate()](@ref CudaIntegrator::propagate) rejects a
non-positive number of steps and checks context and force-manager readiness
before changing the trajectory.

For [CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator), call
[CharmmContext::setCrystalType()](@ref CharmmContext::setCrystalType) before
attaching that context. The context owns the crystal selection; the piston
integrator has no crystal setter or independent crystal value. The supported
layouts are:

- `CRYSTAL::CUBIC`: one isotropic box degree of freedom.
- `CRYSTAL::TETRAGONAL`: one shared X/Y degree of freedom and one Z degree of
  freedom.
- `CRYSTAL::ORTHORHOMBIC`: independent X, Y, and Z degrees of freedom.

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
For example, after cubic equilibration, select `CRYSTAL::ORTHORHOMBIC` on the
same context, call `integrator.initialize()`, then supply the three-axis piston
masses before starting the next phase. Reinitialization is available as
native `CudaIntegrator::initialize()`, C `apo_cuda_integrator_initialize()`, and
Python `CudaIntegrator.initialize()`. Box dimensions must satisfy the
new type; equal lengths are valid orthorhombic dimensions. Calls involving one
context/integrator must be serialized, including subscriber callbacks.

A type change makes the attached piston's derived layout stale. Piston state
getters/setters, inherited displacement-history access, restart loading, and
propagation reject the stale layout with `NotInitialized` before using it.
`getCrystalType()` continues to report the context's current type. Call
`initialize()` to rebuild the layout; do not reuse previously borrowed native
container aliases across the transition. An initialization failure also blocks
state access until initialization succeeds.

After a type change, call `initialize()` on the attached piston integrator,
then set the masses of the new one-, two-, or three-axis layout, which start at
zero; friction only needs setting again when the next phase needs a new
coefficient. The completed-step counter and the particle velocities
survive the transition (with holonomic constraints, the start-up recomputes the
velocities from its constrained displacements), but this begins a newly
initialized phase, not an exact continuation of the previous piston history,
and restart import/export must wait until reinitialization has completed. The
exact list of state that a layout change resets and retains is documented on
[initializeImpl()](@ref CudaLangevinPistonIntegrator::initializeImpl).

A successful restart import also clears the run origin of every attached
subscriber, so the next `propagate()` begins a new CHARMM-style run at the
imported step.

Attaching a context initializes the concrete integrator automatically.
[initialize()](@ref CudaIntegrator::initialize) repeats concrete
initialization and can overwrite derived displacement, random-number, kinetic,
or extended-variable state. Use
[initializeFromRestartFile()](@ref CudaIntegrator::initializeFromRestartFile)
after attaching the context when restoring a saved trajectory.

[setTimeStep()](@ref CudaIntegrator::setTimeStep) changes only the base
time-step scalar. It does not rebuild an existing holonomic-constraint helper or
recalculate every derived coefficient and displacement history. Treat the time
step as immutable after context attachment.

## Ownership and Lifetime

A native integrator retains its [CharmmContext](@ref CharmmContext) with a
`std::shared_ptr`. It also retains every subscribed
[Subscriber](@ref Subscriber) with a `std::shared_ptr`. Subscription installs
context and integrator backlinks in the subscriber, so the native graph can
contain a strong-reference cycle. Unsubscribe objects explicitly before
releasing the last external integrator and subscriber owners.

Each native integrator owns one CUDA stream handle through a shared pointer.
The concrete stochastic integrators additionally own raw CUDA allocations for
Philox random-number states. Their destructors are non-throwing and suppress
CUDA cleanup errors.

The C ABI concrete handle owns a shared native concrete integrator and embeds
an `apo_cuda_integrator` base view. Conversion functions ending in
`_as_cuda_integrator` return a borrowed pointer to that embedded view. The
borrowed view has no destroy function and becomes invalid when its concrete
handle is destroyed.

`apo_cuda_integrator_set_charmm_context()` borrows the C context handle for one
call but retains the shared native context on success. The source context handle
may then be destroyed without invalidating the integrator. Subscription
similarly retains the native subscriber, but the concrete C subscriber handle
must remain alive when its embedded base view will later be passed to
unsubscription.

Each Python concrete wrapper owns its concrete C handle and stores a borrowed
base-integrator view. The base wrapper retains the supplied Python context and
successfully subscribed Python subscriber wrappers. `close()` destroys the
concrete C handle, invalidates both handle properties, and clears those Python
references. It does not implicitly unsubscribe native subscribers; unsubscribe
before closure.

Native, C ABI, and Python objects provide no locking. Do not overlap mutation,
initialization, propagation, restart loading, subscription, unsubscription, or
destruction involving the same integrator or context from multiple host
threads.

## Data, Shapes, and AKMA Units

The public quantities whose units are established by the current
implementation are:

| Quantity | Public representation | Unit |
|---|---|---|
| Time step | Scalar | picoseconds |
| Internal time step | Native protected scalar | AKMA time |
| Reference and measured temperature | Scalar | kelvin |
| Thermostat and piston friction | Scalar | inverse picoseconds |
| Kinetic energies | Four-element native container | kilocalories per mole |
| High-frequency-corrected and extended-system energies | Scalar | kilocalories per mole |
| Energy-change tolerance | Scalar | kilocalories per mole |
| Propagation wall times | Scalar | seconds |
| Piston temperature | Scalar | kelvin |
| Pressure tensor | Nine row-major values | atmospheres |
| Pressure scalar | One value | atmospheres |
| Box and piston position state | Scalar arrays | angstroms |
| Piston on-step velocity | Scalar array | angstroms per AKMA time |
| Piston delta pressure | Scalar array | atmospheres per angstrom |
| Instantaneous and target surface tension | Scalar | dyne per centimeter |
| Langevin-piston masses | One value per crystal degree of freedom | atomic mass units per Cartesian axis |
| Seeds, sequence positions, frequencies, and iteration counts | Integer | dimensionless |

The Nose-Hoover coupling mass is in kilocalories per mole times AKMA time
squared. A zero mass acts as an infinite one: the heat bath keeps its velocity,
so a bath at rest, as every initialization leaves it, does not couple. The exact
dimensional convention for the extended-variable position, velocity, and
increment values is not stated by the current repository. Their setters and
getters therefore document only validation, shape, copying, and the native
numeric convention.

The displacement arrays of the leapfrog integrators and of velocity Verlet are
[CudaContainer](@ref CudaContainer) objects with one `double4` record per atom.
The `x`, `y`, and `z` components are angstrom-valued displacements. The
integrators do not assign public meaning to the `w` component. Native container
getters return borrowed const aliases after refreshing their host copies from
the device.

Every step computes four kinetic energies after the holonomic constraints and
the on-step velocities, before any Nose-Hoover or piston correction:

- Element 0 is the three-point estimator, the mean of the kinetic energies of
  the two half-step velocities and the on-step velocity.
- Element 1 is the on-step estimator.
- Elements 2 and 3 are the kinetic energies of the earlier and the later
  half-step velocities. For the leapfrog integrators these are the half-step
  displacements over the time step; for velocity Verlet they are the constrained
  velocity of the step's first half and the on-step velocity kicked by the next
  half step, without its components along the constraints.

`useLegacyTemperature(false)`, the default, selects element 0, and
`useLegacyTemperature(true)` selects element 1, for the reported kinetic energy,
the instantaneous and average temperatures, and the Nose-Hoover heat bath. The
three-point default is a deliberate difference from CHARMM, which reports the
on-step value. Temperatures use the integrator's degrees of freedom,
`getNumDegreesOfFreedom()`: the context's count minus the net translations that
the integrator removes (see the center-of-mass rules below). The running
averages cover every step since the last reset or center-of-mass step.
`useLegacyTemperature()`, `usingLegacyTemperature()`, the temperature getters,
`getNumDegreesOfFreedom()`, and `resetAverages()` are base-class operations in
the native, C ABI, and Python APIs.

Every step also updates the high-frequency terms, which use the on-step kinetic
energy whichever estimator the temperatures report.
`getHighFrequencyCorrectedKineticEnergy()` is the mean of element 3 and element
3 of the step before, which for the leapfrog integrators equals element 2, and
`getHighFrequencyCorrection()` and `getHighFrequencyCorrectedTotalEnergy()` come
from the energies of the latest step that computed them and of the step before
it. A step computes the energies when a subscriber that reports after it needs
them, and so does the step before such a report, so every reported correction is
exact. With a positive `setEnergyChangeTolerance()`, every step computes the
energies, and from the third step after a reset of the temperature averages,
propagation fails with `ApoCharmmErrorCode::Runtime` when the corrected total
energy changes by more than the tolerance and by more than a tenth of the
corrected kinetic energy; the message gives the step and the energies.

`getIntegratorName()` returns the name of the integrator's class, for
example `CudaLangevinPistonIntegrator`, in the native, C ABI, and Python
APIs. `getPropagationWallTime()` returns the seconds of the last completed
`propagate()` call and `getTotalPropagationWallTime()` their sum; a call that
fails adds nothing. Every completed call also counts in the report that a
program prints at exit, under the integrator's name (see
[Timer](@ref timer)).

Pressure tensors are flat, row-major 3-by-3 arrays in this order:

```text
xx xy xz
yx yy yz
zx zy zz
```

The Python piston wrapper accepts an outer iterable of inner iterables and
flattens all values in iteration order. Native validation requires exactly nine
total values but the current wrapper does not independently require three rows
of three values. Tensor getters return newly allocated three-by-three Python
lists.

The Langevin thermostat maintains one Philox state per atom. The Langevin
piston maintains one state per active crystal degree of freedom. Native
serialized RNG-state strings are opaque implementation representations; callers
may save and restore them through the native API but should not parse or modify
their contents.

## Pressure

The pressure is computed on demand. A step computes it when the pressure
frequency set by `setPressureFrequency()` selects the step, that is, when the
completed-step count before the step is a multiple of a nonzero frequency, or
when a subscriber that reports after the step needs it. The default frequency of
zero computes the pressure only for subscribers. A subscriber declares its needs
through [needsEnergies()](@ref Subscriber::needsEnergies) and
[needsPressure()](@ref Subscriber::needsPressure): a DYNA report needs both,
while DCD and restart reports need neither, so they add no energy or virial
evaluation to the steps they follow.
[CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator) computes the
pressure in every step because its barostat uses it.

A step's pressure tensor is `P = (K + W) / V`, converted to atmospheres, where
`V` is the box volume. `K = (1/2) sum_i m_i (u_i u_i + u'_i u'_i) / dt^2` is the
mean of the kinetic tensors of the step's two half-step displacements `u` and
`u'`, as in CHARMM's leapfrog pressure (`PRSINT`), rather than the tensor of the
on-step velocities. `W` is the internal virial: the force virial plus the
virial of the holonomic-constraint forces, both taken at the positions the step
starts from. An atom's constraint force is its mass times the displacement that
the constraints added, divided by the step's force factor. The scalar pressure
is a third of the trace. Velocity Verlet builds `K` from the on-step velocities
and takes both virials at the positions its step moves to, as its section below
describes.

When a subscriber that needs the pressure starts a run, the integrator also
computes the pressure of the starting state, which no step has computed. A
leapfrog integrator computes it from the forces at the current coordinates and
two half-step displacements. Right after initialization these are the start-up
displacements around the current coordinates. For a continuing trajectory they
are the displacement into the current coordinates and the one before it, rebuilt
from the velocities. The constraint virial comes from the difference between the
later displacement and the one that the forces predict from the earlier one.
Velocity Verlet's starting pressure is described in its section below. This
pressure does not enter the averages.

The pressure getters return the latest computed tensor and scalar, and fail
with `NotInitialized` when no pressure has been computed since the last
initialization or restart load. The running averages cover only the steps that
computed the pressure. This is a deviation from CHARMM, which computes the
pressure, and averages it, in every step. The average getters fail with
`NotInitialized` while the averages are empty, and `resetAverages()` empties the
temperature and pressure averages but keeps the latest pressure.

## Velocity Verlet

[CudaVelocityVerletIntegrator](@ref CudaVelocityVerletIntegrator) propagates
constant-energy dynamics with the velocity Verlet integrator. A step from `x(n)`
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
produced, such as loaded or assigned ones.

The three-point temperature estimator is the mean of the kinetic energies of the
constrained half-step velocity `v(n+1/2)`, the on-step velocity `v(n+1)`, and
the next half-step velocity `v(n+3/2) = v(n+1) - (dt/2) g(n+1) / m`, where `g`
is the energy gradient, without its components along the constraints;
`useLegacyTemperature(true)` selects the on-step one. A run start rebuilds the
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
velocities came from a file or an assignment. A pressure frequency selects the
same steps as for the other integrators, so velocity Verlet samples the states
one step later.

Restart files use CHARMM's velocity Verlet layout, with `LDYNA=-1`: the current
coordinates, the on-step velocities, and the coordinates before the last step.
Velocity Verlet loads the coordinates and the velocities of a file in either
layout, so it can continue from a leapfrog file, whose velocities belong to the
step before its coordinates. A CHARMM file with `JHSTRT=0` repeats the start-up
from the loaded state. A file that another apoCHARMM integrator wrote is
rejected, and the leapfrog integrators reject velocity Verlet files. Fixed atoms
stay in place because their forces and velocities are zero, and a center-of-mass
step subtracts the mass-weighted mean velocity.

## Langevin Piston

The piston masses are zero until `setPistonMass()` sets them, and Nose-Hoover
temperature coupling is off until `useNoseHooverThermostat(true)` turns it on.
The heat bath's coupling mass is 100 by default, and its state changes only while
the coupling is on. With `useConstantSurfaceTension(true)`, every step first sets
the `xx` and `yy` reference pressures to the `zz` reference pressure minus the
target surface tension over the box height, and the piston then keeps that
tension. The target is `setSurfaceTension()`, in dyne per centimeter and zero by
default, times `setNumSurfaces()`, two by default for the two leaflets of a
membrane.

After its correction, every step computes the energies of the extended system.
`getCrystalPotentialEnergy()` is the reference pressure times the volume minus
the target surface tension times the area of the cell, plus `2 K_ref` times the
heat-bath position; `getCrystalTemperature()` is the temperature of the
piston's kinetic energy; and `getCrystalTotalEnergy()` is the conserved total,
the potential and corrected on-step kinetic energies of the atoms plus the
potential and kinetic energies of the piston and the bath. Without the heat
bath, the total also has a high-frequency correction.
[CudaNoseHooverIntegrator](@ref CudaNoseHooverIntegrator) reports the heat-bath
terms alone through the same getters, without the piston temperature. A piston
step that produces a non-finite or non-positive box fails with
`ApoCharmmErrorCode::Runtime` and reports the step, the new box, the box the step
started from, and the pressure.

## Errors

### Native C++

Verified validation and lifecycle failures use
[ApoCharmmError](@ref ApoCharmmError):

- `ApoCharmmErrorCode::InvalidArgument` reports invalid scalar ranges, null or
  duplicate attachments, invalid array lengths, unsupported crystal values,
  incompatible restart state, and invalid propagation counts.
- `ApoCharmmErrorCode::NotInitialized` reports missing context, force-manager,
  crystal, RNG, or other required state.
- `ApoCharmmErrorCode::NotImplemented` reports direct use of unimplemented base
  hooks and unsupported subscriber operations.
- `ApoCharmmErrorCode::Runtime` reports restart-file open, format, parse, and
  state-shape failures, an energy change beyond the energy-change tolerance, an
  invalid piston box, and other explicitly categorized runtime failures.
- `ApoCharmmErrorCode::Cuda` reports checked CUDA allocation, copy, stream,
  synchronization, and kernel-launch failures.

Host allocation and string construction can additionally propagate standard
exceptions such as `std::bad_alloc`, `std::length_error`, or
`std::system_error`. Subscriber implementations retain a small number of
legacy `std::invalid_argument` and `std::runtime_error` paths.

Initialization, restart loading, propagation, and multi-subscriber operations
are not transactional. State changes, completed steps, updated counters, and
written output from before a failure remain observable.

### C ABI

Every status-returning integrator function clears the calling thread's previous
diagnostic at entry. Native `ApoCharmmErrorCode` values map to their
corresponding `apo_status`; `std::invalid_argument` maps to
`APO_STATUS_INVALID_ARGUMENT`; other C++ exceptions map to
`APO_STATUS_RUNTIME_ERROR`.

After a nonzero status, call [apo_last_error()](@ref apo_last_error) immediately
on the same thread. The returned diagnostic pointer is borrowed and remains
valid only until the next diagnostic-changing C ABI call on that thread or
thread exit.

Owned-handle output slots are set to `NULL` before later construction or
validation. Scalar and fixed-buffer getters write their output only after
handle, pointer, shape, and transfer operations succeed unless the individual
function documents a different count-output rule. Destroy functions accept
`NULL`, do not throw, and preserve an existing diagnostic when destruction
succeeds.

### Python

Python wrapper checks raise `TypeError` for rejected object types or native
scalar conversions and `ValueError` for explicit integer-range checks. Access
through a closed wrapper raises `RuntimeError`. File-path encoding can raise
`TypeError`, `ValueError`, or `OSError` according to `os.fsencode()`.

Every nonzero C ABI status is raised as [apocharmm.ApoCharmmError](
@ref python_apocharmm_error_class) with the native status and diagnostic.
Python array inputs are copied into temporary C buffers. Tensor, mass, and
scalar outputs are returned as new Python values and do not alias native
storage.

## Important Behavior and Limitations

[propagate()](@ref CudaIntegrator::propagate) resets the context neighbor list
before the loop, sets the per-call neighbor-list counter to zero, stores the
requested length, fixes the run origin of any subscriber that does not have one
yet, and announces the starting step and requested length to each subscriber.
The cumulative step count advances only after a concrete step returns
successfully. A failing step can still have partly modified the state.

[getCurrentPropagatedStep()](@ref CudaIntegrator::getCurrentPropagatedStep)
derives its compatibility value from the cumulative count modulo `INT_MAX + 1`;
it does not maintain a separate clock. Internal center-of-mass and pressure
schedules use the full count and do not restart at that wrap boundary. Concrete
steps run only inside `propagate()`.

The schedule reads each subscriber's reporting interval whenever it checks, so a
`setReportFrequency()` after subscription takes effect at the next step. A
subscriber is updated when the number of steps completed since its run origin is
divisible by its interval, which is CHARMM's `MOD(ISTEP,NSAVC)` test; successive
`propagate()` calls continue the same run rather than restarting the count at
one. A DCD subscriber whose file already has a header, which records the
interval, rejects a changed interval at its next run start or frame.

The defaults, all of which the three APIs can change, and the CHARMM keyword that
each corresponds to are:

| Setting | Default | CHARMM keyword |
|---|---|---|
| `setNonbondedListUpdateFrequency()` | -1, the heuristic tested every step | `INBFRQ` |
| `setImageUpdateFrequency()` | 50 steps | `IMGFRQ` |
| `setRemoveCenterOfMassFrequency()` | 0, no removal | `NTRFRQ` |
| `setEnergyChangeTolerance()` | 0, no check | `ECHECK` |
| `setReferenceTemperature()` | 298.15 K | `FINALT`, `TREF`, `TBATH`, `REFT` |
| `useLegacyTemperature()` | `false`, the three-point estimator | none; CHARMM reports the on-step value |
| Nose-Hoover `setThermostatMass()` | 100 | `QREF`, whose CHARMM default of 0 turns the coupling off |
| Piston `setThermostatMass()` | 100 | `TMASS` |
| `useNoseHooverThermostat()` | `false` | `HOOVER` |
| `setPistonMass()` | 0, a fixed box | `PMASS` |
| `setSurfaceTension()`, `setNumSurfaces()` | 0, 2 | `TENS`, `NSUR` |
| DCD and DYNA report frequency | 10 steps | `NSAVC`, `NPRINT` |
| Restart report frequency | 0, a write at the end of each `propagate()` call | `ISVFRQ` |

A negative nonbonded-list interval tests, every `-freq` steps, whether an atom
has moved by more than half the buffer between the cutoff and `ctofnb` since the
last rebuild. The test needs a buffer of at least 1 angstrom, and `propagate()`
rejects a smaller one. An image update always rebuilds the list.

A step whose completed-step count before it is a multiple of the center-of-mass
interval, the first step of a trajectory included, removes the net translation
along X, Y, and Z, or along X only under P21, whose screw axis leaves the net
motion along Y and Z free. It removes none while atoms are fixed, while a force
holds the system in place (`ForceManager::anchorsSystem()`, true for a
`HarmonicRestraintForce` with a nonzero force constant), or for Langevin
dynamics, and the degrees of freedom keep the motions that are not removed. A
removal subtracts the mass-weighted mean of the latest displacements, or of the
velocities for velocity Verlet, restarts the running temperature averages, and
resets the Nose-Hoover heat bath; CHARMM instead restarts its dynamics after
each removal, a deliberate difference. The forces of particle-mesh Ewald do not
sum exactly to zero, so `propagate()` rejects a zero interval for every
integrator except the Langevin thermostat. These operations can synchronize the
integrator stream and transfer velocity or displacement storage between device
and host.

Concrete initialization and each complete concrete step synchronize the private
integrator stream at their documented completion boundary. Intermediate work is
issued asynchronously on that stream. Context force calculations and explicit
[CudaContainer](@ref CudaContainer) transfers can introduce additional stream
or device-wide synchronization.

Fixed atoms (see [CharmmContext](@ref charmm_context)) keep their positions.
Before every propagation, an integrator zeroes their velocities, the leapfrog
integrators also their displacements, and, when the context's fixed atoms
changed since it last saw them, rebuilds its holonomic-constraint lists. The
leapfrog position updates skip them, and velocity Verlet leaves them in place
because their force and velocity are zero; the Langevin thermostat still draws
their random numbers. No center-of-mass motion is removed while any atom is
fixed. The Langevin piston rejects fixed atoms.

The Langevin thermostat advances its recorded RNG sequence position by four per
propagated step because each per-atom Philox call consumes a `curand_normal4`
group. The Langevin piston advances its position once per predictor-corrector
iteration, so one propagated step advances it by the configured maximum
predictor-corrector iteration count.

Changing a Langevin thermostat seed or sequence position reinitializes its
per-atom RNG states when a context is attached. Changing a piston seed or
sequence position reinitializes its RNG states only after context attachment
has established the piston degree-of-freedom count.

Native container getters return const aliases, so state changes go through the
validating setters.

Implicit native copies can share stream handles or duplicate raw RNG pointers.
Treat the native integrator classes as non-copyable until copy and move
semantics are made explicit.

## Related Subsystems

- [CharmmContext](@ref charmm_context) owns the molecular state and coordinates
  force evaluation.
- [ForceManager](@ref force_manager) provides the force backend whose
  initialized state is required for propagation.
- [Subscriber](@ref subscriber) documents output scheduling, reporting
  intervals, backlinks, and lifecycle behavior.
- [CudaContainer](@ref cuda_container) documents the host/device mirror
  containers returned by native integrator state accessors.
- [Timer](@ref timer) documents the timer report, its Dynamics and Output
  rows, and the throughput lines.
- [ApoCharmmError](@ref apocharmm_error) documents native error categories,
  source locations, C ABI status mapping, and Python exception behavior.

## Developer Architecture

The public native declarations are in:

```text
include/CudaIntegrator.h
include/CudaLeapFrogIntegrator.h
include/CudaNoseHooverIntegrator.h
include/CudaLangevinThermostatIntegrator.h
include/CudaLangevinPistonIntegrator.h
include/CudaVelocityVerletIntegrator.h
include/CudaLangevinPistonBarostat.h
include/CudaNoseHooverThermostat.h
include/CudaPressureCalculator.h
```

Their implementations and CUDA kernels are in the correspondingly named files
under `src/`. The public C ABI is declared under
`capi/include/apocharmm_c/`, implemented under `capi/src/apocharmm_c/`, and
backed by private handle structs under
`capi/private_include/apocharmm_c/detail/`. Python wrappers under
`python/apocharmm/` use `ctypes` and those C ABI entry points.

The native lifecycle is:

1. Construct the context and concrete integrator.
2. Configure the time step and parameters that do not require piston storage.
3. For a piston, select the crystal type on the context.
4. Call `setCharmmContext()`; the base and concrete initialization allocate the
   required state.
5. For a piston, set any custom piston masses and friction.
6. Propagate or restore a restart after validating its context compatibility.

A concrete extension derives from [CudaIntegrator](@ref CudaIntegrator) and
implements `initializeImpl()`, `initializeFromRestartFileImpl()`, and
`propagateOneStepImpl()`. The base final methods enforce the common lifecycle
and readiness boundary. An extension that keeps one record per atom sizes it in
an override of `resizeAtomArrays()`, which attachment and initialization call
before the concrete hook. An integrator overrides `computeRunStartState()` to
compute the state a run starts from: the starting kinetic energies and
high-frequency terms, and the energies and the pressure when a starting
subscriber needs them. One that needs the pressure in every step overrides
`isPressureDueAfterStep()`. The Langevin thermostat replaces only the leapfrog
position update and its factors; Nose-Hoover and the piston replace the step and
reuse the leapfrog helpers. Velocity Verlet derives from the base directly and
implements its own start-up, step, restart, and starting state.

The base owns the subscriber list, `m_Subscribers`, in callback order, and
`getSubscribers()` returns a const alias. The schedule reads each subscriber's
`getReportFrequency()` whenever it checks.

Every leapfrog step derives the four kinetic energies from the previous
half-step displacement, the on-step velocity, and the next half-step
displacement, and every velocity Verlet step from the constrained half-step
velocity, the on-step velocity, and the next half-step velocity without its
components along the constraints. Nose-Hoover and the piston update the
Nose-Hoover extended variable of their heat bath in a predictor-corrector loop.
The piston path additionally hands the step's pressure to its
[CudaLangevinPistonBarostat](@ref CudaLangevinPistonBarostat), which turns it
into the pressure difference that drives the box degrees of freedom. In every
pass of the loop the barostat moves them and recomputes that difference, and
the integrator scales the coordinates with the barostat's crystal factors; the
box dimensions follow the last of the configured passes.

The stochastic thermostat updates positions with Philox normal variates,
applies holonomic constraints when enabled, derives velocities from corrected
displacements, and computes the kinetic energies. The start-up adds one draw
of the random forces to the forces it builds the displacements from. The
barostat of the
stochastic piston uses one Philox state per crystal degree of freedom and applies
random forcing inside the predictor-corrector loop.

Host/device flow is explicit. Kernels consume context and integrator device
arrays. Native container getters refresh the host copies that the C ABI getters
read. Restart readers parse host strings and arrays, then transfer restored
state to the device.

The native `ApoCharmmError` boundary is inside the C++ implementation. The C ABI
guard translates all escaping C++ failures into `apo_status` and thread-local
diagnostics. The Python shared-library wrapper installs a status error checker,
so nonzero statuses become `ApoCharmmError` before wrapper methods continue to
their post-call ownership updates.

Performance-sensitive operations include context attachment, holonomic setup,
RNG allocation and initialization, force calculation, neighbor-list rebuilding,
full per-atom device copies, pressure reductions, predictor-corrector loops,
subscriber transfers, and stream synchronization. Repeated parameter changes
that trigger reinitialization should not be placed in a propagation loop.

The focused native regression files are:

```text
test/unittests/unittest-cudaIntegrator.cpp
test/unittests/unittest-cudaLeapFrogIntegrator.cpp
test/unittests/unittest-cudaNoseHooverIntegrator.cpp
test/unittests/unittest-cudaLangevinThermostatIntegrator.cpp
test/unittests/unittest-cudaLangevinPistonIntegrator.cpp
test/unittests/unittest-cudaVelocityVerletIntegrator.cpp
```

Direct C ABI coverage exists in:

```text
test/unittests/unittest-capiCudaIntegrator.cpp
test/unittests/unittest-capiCudaLeapFrogIntegrator.cpp
test/unittests/unittest-capiCudaNoseHooverIntegrator.cpp
test/unittests/unittest-capiCudaLangevinThermostatIntegrator.cpp
test/unittests/unittest-capiCudaLangevinPistonIntegrator.cpp
test/unittests/unittest-capiCudaVelocityVerletIntegrator.cpp
```

Python API coverage is in the six `python_api_cuda_*integrator.py` files
under `test/pytest/`. End-to-end examples are:

```text
example/nve_leap_frog.py
example/nve_velocity_verlet.py
example/nvt_nose_hoover.py
example/nvt_langevin_thermostat.py
example/npt_langevin_piston.py
```

## API Reference

### Native C++

- [CudaIntegrator](@ref CudaIntegrator)
- [CudaNoseHooverIntegrator](@ref CudaNoseHooverIntegrator)
- [CudaLangevinThermostatIntegrator](@ref CudaLangevinThermostatIntegrator)
- [CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator)
- [CudaLeapFrogIntegrator](@ref CudaLeapFrogIntegrator)
- [CudaVelocityVerletIntegrator](@ref CudaVelocityVerletIntegrator)
- [CudaLangevinPistonBarostat](@ref CudaLangevinPistonBarostat)
- [CudaNoseHooverThermostat](@ref CudaNoseHooverThermostat)
- [CudaPressureCalculator](@ref CudaPressureCalculator)
- [CRYSTAL](@ref CRYSTAL)

### C ABI

- [apo_cuda_integrator](@ref c_apo_cuda_integrator)
- [apo_cuda_leap_frog_integrator](@ref c_apo_cuda_leap_frog_integrator)
- [apo_cuda_nose_hoover_integrator](@ref c_apo_cuda_nose_hoover_integrator)
- [apo_cuda_langevin_thermostat_integrator](@ref c_apo_cuda_langevin_thermostat_integrator)
- [apo_cuda_langevin_piston_integrator](@ref c_apo_cuda_langevin_piston_integrator)
- [apo_cuda_velocity_verlet_integrator](@ref c_apo_cuda_velocity_verlet_integrator)
- [apo_crystal_type](@ref apo_crystal_type)

### Python

- [apocharmm.CudaIntegrator](@ref python_cuda_integrator)
- [apocharmm.CudaLeapFrogIntegrator](@ref python_cuda_leap_frog_integrator)
- [apocharmm.CudaNoseHooverIntegrator](@ref python_cuda_nose_hoover_integrator)
- [apocharmm.CudaLangevinThermostatIntegrator](@ref python_cuda_langevin_thermostat_integrator)
- [apocharmm.CudaLangevinPistonIntegrator](@ref python_cuda_langevin_piston_integrator)
- [apocharmm.CudaVelocityVerletIntegrator](@ref python_cuda_velocity_verlet_integrator)
- [apocharmm.CrystalType](@ref python_crystal_type)
