# CUDA Integrators Internals {#cuda_integrators_internals}

[TOC]

This page covers the native integrator classes, the C ABI handles, ownership,
errors, and the implementation. The integrators, their settings and output, and
Python usage are described on the [CUDA Integrators](@ref cuda_integrators)
page.

## Class Structure

[CudaIntegrator](@ref CudaIntegrator) provides the common context, time-step,
restart, subscriber, step-counter, neighbor-list, center-of-mass, and
CUDA-stream lifecycle, and the temperature and pressure statistics. It is a
polymorphic base that delegates initialization and each dynamics step to a
concrete integrator.

The concrete native classes are
[CudaLeapFrogIntegrator](@ref CudaLeapFrogIntegrator), from which
[CudaNoseHooverIntegrator](@ref CudaNoseHooverIntegrator),
[CudaLangevinThermostatIntegrator](@ref CudaLangevinThermostatIntegrator), and
[CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator) derive, and
[CudaVelocityVerletIntegrator](@ref CudaVelocityVerletIntegrator), which
derives from `CudaIntegrator` directly.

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

## Native C++ Usage

The native equivalent of the Python Quick Start is:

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

## Construction and Required State

The native entry points are
[setCharmmContext()](@ref CudaIntegrator::setCharmmContext),
[initialize()](@ref CudaIntegrator::initialize),
[initializeFromRestartFile()](@ref CudaIntegrator::initializeFromRestartFile),
[propagate()](@ref CudaIntegrator::propagate),
[setTimeStep()](@ref CudaIntegrator::setTimeStep), and
[getTimeStep()](@ref CudaIntegrator::getTimeStep).

The base implementation stores the time step internally in AKMA time by
dividing by `0.0488882129`; [getTimeStep()](@ref CudaIntegrator::getTimeStep)
converts it back to picoseconds.

[setCharmmContext()](@ref CudaIntegrator::setCharmmContext) may be called only
once. It retains the context, resizes the base per-atom work arrays,
constructs any configured holonomic-constraint helper, and immediately invokes
the concrete initialization hook. A failure clears the retained context and
constraint helper, but previously resized work storage can remain observable.

A context used for propagation must have a non-null, initialized
[ForceManager](@ref ForceManager), and
[propagate()](@ref CudaIntegrator::propagate) checks context and force-manager
readiness before changing the trajectory.

For [CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator), call
[CharmmContext::setCrystalType()](@ref CharmmContext::setCrystalType) before
attaching that context. The native layouts are `CRYSTAL::CUBIC`,
`CRYSTAL::TETRAGONAL`, and `CRYSTAL::ORTHORHOMBIC`. Reinitialization is
available as native `CudaIntegrator::initialize()`, C
`apo_cuda_integrator_initialize()`, and Python `CudaIntegrator.initialize()`.

A type change makes the attached piston's derived layout stale. Piston state
getters/setters, inherited displacement-history access, restart loading, and
propagation reject the stale layout with `NotInitialized` before using it.
`getCrystalType()` continues to report the context's current type. Call
`initialize()` to rebuild the layout; do not reuse previously borrowed native
container aliases across the transition. An initialization failure also blocks
state access until initialization succeeds.

The exact list of state that a layout change resets and retains is documented
on [initializeImpl()](@ref CudaLangevinPistonIntegrator::initializeImpl).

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

## Data

Besides the quantities listed on the [CUDA Integrators](@ref cuda_integrators)
page, the native API exposes:

| Quantity | Public representation | Unit |
|---|---|---|
| Internal time step | Native protected scalar | AKMA time |
| Kinetic energies | Four-element native container | kilocalories per mole |
| Box and piston position state | Scalar arrays | angstroms |
| Piston on-step velocity | Scalar array | angstroms per AKMA time |
| Piston delta pressure | Scalar array | atmospheres per angstrom |
| Instantaneous surface tension | Scalar | dyne per centimeter |
| Sequence positions and iteration counts | Integer | dimensionless |

The exact dimensional convention for the extended-variable position, velocity,
and increment values is not stated by the current repository. Their setters and
getters therefore document only validation, shape, copying, and the native
numeric convention.

The displacement arrays of the leapfrog integrators and of velocity Verlet are
[CudaContainer](@ref CudaContainer) objects with one `double4` record per atom.
The `x`, `y`, and `z` components are angstrom-valued displacements. The
integrators do not assign public meaning to the `w` component. Native container
getters return borrowed const aliases after refreshing their host copies from
the device.

In the native kinetic-energy container, element 0 is the three-point estimator,
element 1 the on-step estimator, and elements 2 and 3 the kinetic energies of
the earlier and the later half-step velocities. `useLegacyTemperature(false)`
selects element 0 and `useLegacyTemperature(true)` element 1.
`getHighFrequencyCorrectedKineticEnergy()` is the mean of element 3 and element
3 of the step before, which for the leapfrog integrators equals element 2.

`useLegacyTemperature()`, `usingLegacyTemperature()`, the temperature getters,
`getNumDegreesOfFreedom()`, and `resetAverages()` are base-class operations in
the native, C ABI, and Python APIs, as are `getIntegratorName()` and the
propagation wall-time getters.

Native validation of a pressure tensor requires exactly nine total values.

Native serialized RNG-state strings are opaque implementation representations;
callers may save and restore them through the native API but should not parse
or modify their contents.

A subscriber declares whether a step must compute the energies and the pressure
through [needsEnergies()](@ref Subscriber::needsEnergies) and
[needsPressure()](@ref Subscriber::needsPressure).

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

[getCurrentPropagatedStep()](@ref CudaIntegrator::getCurrentPropagatedStep)
derives its compatibility value from the cumulative count modulo `INT_MAX + 1`;
it does not maintain a separate clock. Internal center-of-mass and pressure
schedules use the full count and do not restart at that wrap boundary. Concrete
steps run only inside `propagate()`.

Center-of-mass removal is skipped while `ForceManager::anchorsSystem()` is true,
as it is for a `HarmonicRestraintForce` with a nonzero force constant. These
operations can synchronize the integrator stream and transfer velocity or
displacement storage between device and host.

Concrete initialization and each complete concrete step synchronize the private
integrator stream at their documented completion boundary. Intermediate work is
issued asynchronously on that stream. Context force calculations and explicit
[CudaContainer](@ref CudaContainer) transfers can introduce additional stream
or device-wide synchronization.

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
subscriber needs them; the piston also computes the pressure when none is
known, because its first correction needs it. One that needs the pressure in
every step overrides `isPressureDueAfterStep()`, and one whose reports need
the energies of more steps overrides `areEnergiesDueAfterStep()`, as the piston
without its heat bath does. The Langevin thermostat replaces only the leapfrog
position update and its factors; Nose-Hoover and the piston replace the step and
reuse the leapfrog helpers. Velocity Verlet derives from the base directly and
implements its own start-up, step, restart, and starting state.

A leapfrog step starts with `applyCoordsDelta()`, which saves the coordinates
in `m_CoordsRef` and moves the atoms by `m_CoordsDelta`, the displacement that
the step before it or the start-up computed. Nose-Hoover and the piston then
correct that displacement, and the coordinates with it, in their
predictor-corrector loop, and the piston scales the box. `prepareStep()` copies
the displacement into `m_CoordsDeltaOld`, updates the single-precision
coordinates, updates the images and the neighbor list when they are due,
applies a center-of-mass step when the completed-step count after the step
selects it, and saves the coordinates in `m_CoordsRef`. The step evaluates the
forces there, computes the new `m_CoordsDelta`, constrains it, and computes the
on-step velocities, kinetic energies, and pressure of those coordinates.
`finishStep()` puts the coordinates back to `m_CoordsRef`, so the reports, the
DCD frames, and the restart files describe the coordinates the forces were
evaluated at, and the new displacement waits for the next step. Restart files
therefore hold `m_CoordsDelta`, and a load rebuilds `m_CoordsDeltaOld` from the
velocities.

The base records the context's
`CharmmContext::getCoordinatesVelocitiesRevision()` at attachment,
initialization, and restart loading. A different value at the start of
`propagate()` means that a setter, a velocity assignment, or a minimization
changed the coordinates or velocities. Before `computeRunStartState()`,
`propagate()` then removes from the context's velocities the net motion that
the integrator removes during dynamics, resets the high-frequency terms and the
temperature averages, forgets the latest pressure, calls
`computeStartUpState()`, and records the new value. The base
`computeStartUpState()` runs `initializeImpl()`, which is all of velocity
Verlet's start-up. `CudaLeapFrogIntegrator` overrides it to run only its own
`initializeImpl()`, whose virtual hooks still add the Langevin thermostat's
start-up random forces and use its friction factors. The Nose-Hoover heat bath,
the piston, and the random-number states of the derived integrators therefore
continue. Because the reset clears the kinetic-energy history, the piston's
`computeRunStartState()` then starts its extended-system energy history again,
as at the start of a trajectory.

The base owns the subscriber list, `m_Subscribers`, in callback order, and
`getSubscribers()` returns a const alias. The schedule reads each subscriber's
`getReportFrequency()` whenever it checks.

Every leapfrog step derives the four kinetic energies from the previous
half-step displacement, the on-step velocity, and the next half-step
displacement, and every velocity Verlet step from the constrained half-step
velocity, the on-step velocity, and the next half-step velocity without its
components along the constraints. Nose-Hoover and the piston update the
Nose-Hoover extended variable of their heat bath in a predictor-corrector loop
at the start of the step. The piston path additionally hands the pressure of
the step before to its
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
examples/nve_leap_frog.py
examples/nve_velocity_verlet.py
examples/nvt_nose_hoover.py
examples/nvt_langevin_thermostat.py
examples/npt_langevin_piston.py
```

## Reference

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

### Related subsystems

- [Subscriber Internals](@ref subscriber_internals) documents the subscriber
  backlinks and their lifecycle.
- [CudaContainer](@ref cuda_container) documents the host/device mirror
  containers returned by native integrator state accessors.
- [ApoCharmmError Internals](@ref apocharmm_error_internals) documents native
  error categories, source locations, C ABI status mapping, and Python
  exception behavior.
