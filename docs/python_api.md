# Python API {#python_api}

This page indexes the Python interfaces for the subsystems currently included in
the apoCHARMM documentation build.

Public objects are available from the top-level package:

```{.py}
import apocharmm as apo
```

Select a Python object below to open its class and method reference. Select the
corresponding subsystem page for cross-language behavior, ownership, lifetime,
units, errors, limitations, and implementation details.

## Errors and Enumerations

- [apocharmm.ApoCharmmError](@ref python_apocharmm_error_class) reports nonzero
  native status results as an owned Python exception. See the
  [ApoCharmmError subsystem](@ref apocharmm_error).
- [apocharmm.DistanceRestraintCondition](@ref python_distance_restraint_condition)
  selects no gate, exact `D >= 0` activation, or exact `D <= 0` activation for
  one distance-restraint term. See the
  [DistanceRestraintForce subsystem](@ref distance_restraint_force).
- [apocharmm.GeometricRestraintActivation](@ref python_geometric_restraint_activation)
  selects `SYMMETRIC`, `INSIDE`, or `OUTSIDE` activation for one geometric
  restraint term, and
  [apocharmm.GeometricRestraintSelectionMode](@ref python_geometric_restraint_selection_mode)
  selects independent atom evaluations or one mass-weighted center. See the
  [GeometricRestraintForce subsystem](@ref geometric_restraint_force).
- [apocharmm.MinimizationExitReason](@ref python_minimization_exit_reason)
  reports why a minimization stopped. See the
  [CUDA Minimizers subsystem](@ref cuda_minimizers).
- [apocharmm.PeriodicBoundaryCondition](@ref python_periodic_boundary_condition)
  selects the periodic boundary model used by contexts and force managers. See
  the [CharmmContext subsystem](@ref charmm_context) and
  [ForceManager subsystem](@ref force_manager).
- [apocharmm.CrystalType](@ref python_crystal_type) selects the supported
  crystal symmetry, owned by the context, and the Langevin-piston
  degree-of-freedom layout derived from it. See the
  [CharmmContext subsystem](@ref charmm_context) and the
  [CUDA Integrators subsystem](@ref cuda_integrators).
- [apocharmm.VdwType](@ref python_vdw_type) selects the native van der Waals
  model. See the [ForceManager subsystem](@ref force_manager).

The top-level package also exports the following status constants:

```text
APO_STATUS_OK
APO_STATUS_INVALID_ARGUMENT
APO_STATUS_RUNTIME_ERROR
APO_STATUS_CUDA_ERROR
APO_STATUS_NOT_INITIALIZED
APO_STATUS_NOT_IMPLEMENTED
```

Their meanings and Python exception mapping are documented in the
[ApoCharmmError subsystem](@ref apocharmm_error).

## Molecular Input and Topology

- [apocharmm.CharmmPsf](@ref python_charmm_psf) reads and owns molecular
  topology. See the [CharmmPSF subsystem](@ref charmm_psf).
- [apocharmm.CharmmParameters](@ref python_charmm_parameters) reads and owns
  CHARMM force-field parameters. See the
  [CharmmParameters subsystem](@ref charmm_parameters).
- [apocharmm.CharmmCrd](@ref python_charmm_crd) reads CHARMM coordinate files.
  See the [Coordinates subsystem](@ref coordinates).

## Simulation State and Force Configuration

- [apocharmm.CharmmContext](@ref python_charmm_context) owns mutable molecular
  state and coordinates force evaluation. `setFixedAtoms()` fixes atoms (CHARMM
  `CONS FIX`), and `writeCoordinates()` writes a CHARMM extended
  coordinate card. See the [CharmmContext subsystem](@ref charmm_context).
- [apocharmm.DistanceRestraintForce](@ref python_distance_restraint_force)
  configures CHARMM RESDistance/RESD terms made from one or more weighted
  `AtomReference` endpoint pairs. Raw integer endpoint pairs are not accepted.
  See the [DistanceRestraintForce subsystem](@ref distance_restraint_force).
- [apocharmm.ForceManager](@ref python_force_manager) configures and owns native
  force backends and reports the aggregate potential energy, physical forces,
  and virial after an evaluation. See the
  [ForceManager subsystem](@ref force_manager).
- [apocharmm.GeometricRestraintForce](@ref python_geometric_restraint_force)
  configures CHARMM MMFP GEO harmonic plane, cylinder, and sphere terms, each
  for one `AtomSelection` or `AtomReference`, and can be subscribed to
  `ForceManager`. Raw atom indices are not accepted. See the
  [GeometricRestraintForce subsystem](@ref geometric_restraint_force).
- [apocharmm.HarmonicCenterOfMassRestraintForce](@ref python_harmonic_center_of_mass_restraint_force)
  configures CHARMM `CONS HMCM` restraints on the raw geometric or
  mass-weighted center of a selection. See the
  [HarmonicCenterOfMassRestraintForce subsystem](@ref harmonic_center_of_mass_restraint_force).
- [apocharmm.HarmonicRestraintForce](@ref python_harmonic_restraint_force)
  configures CHARMM `CONS HARM ABSOLUTE` restraints, including the exponent
  and scale factors. See the
  [HarmonicRestraintForce subsystem](@ref harmonic_restraint_force).

All four restraint wrappers are constructed the same way, from the `CharmmPsf`
of the system they restrain, for example `apo.HarmonicRestraintForce(psf)`.
The PSF is borrowed only for the call: each restraint copies the atom count,
`HarmonicCenterOfMassRestraintForce` and `GeometricRestraintForce` also copy
the masses, and none retains the PSF.
  
## CUDA Integrators

- [apocharmm.CudaIntegrator](@ref python_cuda_integrator) provides the shared
  lifecycle, context, subscriber, restart, and propagation interface, and the
  frequencies, degrees of freedom, temperatures, energies, and pressures of
  every integrator.
- [apocharmm.CudaLeapFrogIntegrator](@ref python_cuda_leap_frog_integrator)
  provides constant-energy leapfrog dynamics (NVE); the next three integrators
  derive from it.
- [apocharmm.CudaNoseHooverIntegrator](@ref python_cuda_nose_hoover_integrator)
  provides deterministic Nose-Hoover temperature control (NVT).
- [apocharmm.CudaLangevinThermostatIntegrator](@ref python_cuda_langevin_thermostat_integrator)
  provides stochastic Langevin temperature control (NVT).
- [apocharmm.CudaLangevinPistonIntegrator](@ref python_cuda_langevin_piston_integrator)
  provides pressure control with optional Nose-Hoover temperature control
  (NPH/NPT).
- [apocharmm.CudaVelocityVerletIntegrator](@ref python_cuda_velocity_verlet_integrator)
  provides constant-energy velocity Verlet dynamics (NVE).
  
See the [CUDA Integrators subsystem](@ref cuda_integrators) for construction,
call order, state, ownership, units, restart behavior, and cross-language
errors.

## CUDA Minimizers

- [apocharmm.CudaMinimizer](@ref python_cuda_minimizer) provides the shared
  context, settings, output, and minimization interface.
- [apocharmm.CudaSteepestDescentMinimizer](@ref python_cuda_steepest_descent_minimizer)
  minimizes by steepest descent (CHARMM `MINI SD`).
- [apocharmm.CudaABNRMinimizer](@ref python_cuda_abnr_minimizer) minimizes by
  the adopted basis Newton-Raphson method (CHARMM `MINI ABNR`).

See the [CUDA Minimizers subsystem](@ref cuda_minimizers) for the energy
evaluation, constraints, fixed atoms, output, and cross-language errors.

## Atom Selection

- [apocharmm.AtomReference](@ref python_atom_reference) owns one validated,
  topology-aware, zero-based atom identity. Native PSF object identity defines
  topology identity, and equality also requires an equal atom index.
- [apocharmm.AtomSelection](@ref python_atom_selection) owns a set-valued bitset
  result containing zero or more atom indices.
- [apocharmm.AtomSelector](@ref python_atom_selector) evaluates CHARMM-style
  expressions. `select()` returns `AtomSelection`; `selectAtom()` requires
  exactly one match and returns `AtomReference`.

See the [Atom Selection and Atom References subsystem](@ref atom_selection) for
construction, expression syntax, pointer-identity topology semantics, shared
native PSF ownership, equality, lifetime, exact-one errors, and cross-language
behavior.

## Output Subscribers

- [apocharmm.Subscriber](@ref python_subscriber) provides the common operations
  inherited by concrete subscriber wrappers.
- [apocharmm.DcdSubscriber](@ref python_dcd_subscriber) writes coordinate
  trajectories in DCD format.
- [apocharmm.RestartSubscriber](@ref python_restart_subscriber) writes
  CHARMM-style restart state.
- [apocharmm.DynaSubscriber](@ref python_dyna_subscriber) writes CHARMM's
  `DYNA` energy blocks to a file or, without a path, to standard output.

See the [Subscriber subsystem](@ref subscriber) for scheduling, lifetime,
synchronization, and file-format behavior.

## Timing

- [apocharmm.Timer](@ref python_timer) measures the elapsed time and the
  processor time of parts of a script and prints them as `TIMER>` lines.
- [apocharmm.TimerProfile](@ref python_timer_profile) turns the report that
  every script prints at exit on or off and prints it on request.

See the [Timer subsystem](@ref timer) for the timer profile, the throughput
lines, and the job accounting of the report.

## Documentation Scope

This index includes only Python wrappers whose subsystem pages and wrapper
sources are part of the curated documentation build. Additional public Python
objects will be added when their corresponding subsystem documentation is
included.
